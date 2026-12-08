#include "apps/gui/viewer/uv_view.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <unordered_map>
#include <utility>

#include <QCoreApplication>
#include <QFontMetrics>
#include <QMouseEvent>
#include <QPaintEvent>
#include <QPainter>
#include <QPen>
#include <QPolygonF>
#include <QStringList>
#include <QSize>

#include <Eigen/Geometry>

#include "model/mesh/mesh.hpp"

namespace alphashape::gui {

namespace {

constexpr double kDegenerateUvArea = 1e-12;

bool valid_vertex_face(const Eigen::Vector3i& face, std::size_t vertex_count) {
    for (int k = 0; k < 3; ++k) {
        if (face[k] < 0 || static_cast<std::size_t>(face[k]) >= vertex_count) {
            return false;
        }
    }
    return true;
}

bool valid_uv_face(const Eigen::Vector3i& face, std::size_t pool) {
    for (int k = 0; k < 3; ++k) {
        if (face[k] < 0 || static_cast<std::size_t>(face[k]) >= pool) {
            return false;
        }
    }
    return true;
}

std::uint64_t edge_key(std::int32_t page, int a, int b) {
    const auto lo = static_cast<std::uint64_t>(std::min(a, b));
    const auto hi = static_cast<std::uint64_t>(std::max(a, b));
    // 20 bits of page, 22 bits per index is plenty for a preview; collisions only merge two
    // edges of the same chart boundary decision, never crash.
    return ((static_cast<std::uint64_t>(page) & 0xFFFFFU) << 44U) | ((lo & 0x3FFFFFU) << 22U) |
           (hi & 0x3FFFFFU);
}

}  // namespace

UvLayout extract_uv_layout(const Mesh& mesh, int texture_size) {
    UvLayout layout;
    layout.texture_size = std::max(texture_size, 1);
    const bool has_uv = !mesh.uvs.empty() && mesh.uv_faces.size() == mesh.faces.size() &&
                        !mesh.faces.empty();
    if (!has_uv) {
        layout.stats.degenerate_faces = mesh.faces.size();
        return layout;
    }
    const bool paged = mesh.uv_page.size() == mesh.faces.size();

    struct EdgeUse {
        int count = 0;
        std::size_t face = 0;
        int corner = 0;
    };
    std::unordered_map<std::uint64_t, EdgeUse> edges;
    edges.reserve(mesh.faces.size() * 2U);

    bool geometry_ok = true;
    float density_min = 0.0F;
    float density_max = 0.0F;
    bool have_density = false;
    const double side = static_cast<double>(layout.texture_size);

    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        const Eigen::Vector3i& uvi = mesh.uv_faces[f];
        if (!valid_uv_face(uvi, mesh.uvs.size())) {
            continue;
        }
        const std::int32_t page = paged ? std::max(mesh.uv_page[f], std::int32_t{0}) : 0;
        UvTriangle triangle;
        triangle.page = page;
        for (int k = 0; k < 3; ++k) {
            triangle.uv[static_cast<std::size_t>(k)] = mesh.uvs[static_cast<std::size_t>(uvi[k])];
        }
        const Eigen::Vector3i& fv = mesh.faces[f];
        if (valid_vertex_face(fv, mesh.vertices.size())) {
            const Eigen::Vector2d a = triangle.uv[0].cast<double>();
            const Eigen::Vector2d b = triangle.uv[1].cast<double>();
            const Eigen::Vector2d c = triangle.uv[2].cast<double>();
            const double uv_area =
                0.5 * std::fabs((b.x() - a.x()) * (c.y() - a.y()) - (c.x() - a.x()) * (b.y() - a.y()));
            const Eigen::Vector3d& p0 = mesh.vertices[static_cast<std::size_t>(fv[0])];
            const Eigen::Vector3d& p1 = mesh.vertices[static_cast<std::size_t>(fv[1])];
            const Eigen::Vector3d& p2 = mesh.vertices[static_cast<std::size_t>(fv[2])];
            const double world = 0.5 * (p1 - p0).cross(p2 - p0).norm();
            if (uv_area >= kDegenerateUvArea && world > 0.0) {
                triangle.density = static_cast<float>(std::sqrt(uv_area * side * side / world));
                if (std::isfinite(triangle.density) && triangle.density > 0.0F) {
                    if (!have_density) {
                        density_min = triangle.density;
                        density_max = triangle.density;
                        have_density = true;
                    } else {
                        density_min = std::min(density_min, triangle.density);
                        density_max = std::max(density_max, triangle.density);
                    }
                } else {
                    triangle.density = 0.0F;
                }
            }
        } else {
            geometry_ok = false;
        }
        const std::size_t index = layout.triangles.size();
        layout.triangles.push_back(triangle);
        for (int k = 0; k < 3; ++k) {
            EdgeUse& use = edges[edge_key(page, uvi[k], uvi[(k + 1) % 3])];
            ++use.count;
            use.face = index;
            use.corner = k;
        }
    }
    layout.density_min = density_min;
    layout.density_max = density_max;
    for (const auto& entry : edges) {
        if (entry.second.count != 1) {
            continue;
        }
        const UvTriangle& triangle = layout.triangles[entry.second.face];
        UvEdge edge;
        edge.page = triangle.page;
        edge.uv[0] = triangle.uv[static_cast<std::size_t>(entry.second.corner)];
        edge.uv[1] = triangle.uv[static_cast<std::size_t>((entry.second.corner + 1) % 3)];
        layout.boundary.push_back(edge);
    }
    // unordered_map order is unspecified: sort so the drawing is deterministic.
    std::sort(layout.boundary.begin(), layout.boundary.end(), [](const UvEdge& l, const UvEdge& r) {
        if (l.page != r.page) {
            return l.page < r.page;
        }
        for (int k = 0; k < 2; ++k) {
            const auto i = static_cast<std::size_t>(k);
            if (l.uv[i].x() != r.uv[i].x()) {
                return l.uv[i].x() < r.uv[i].x();
            }
            if (l.uv[i].y() != r.uv[i].y()) {
                return l.uv[i].y() < r.uv[i].y();
            }
        }
        return false;
    });

    if (geometry_ok) {
        try {
            layout.stats = texturing::compute_uv_stats(mesh, layout.texture_size);
        } catch (const std::exception&) {
            layout.stats = {};
        }
    }
    layout.page_count = std::max(static_cast<int>(layout.stats.pages.size()), 0);
    for (const UvTriangle& triangle : layout.triangles) {
        layout.page_count = std::max(layout.page_count, triangle.page + 1);
    }
    return layout;
}

QColor uv_density_colour(float density, float density_min, float density_max) {
    double t = 0.5;
    if (density_min > 0.0F && density_max > density_min && density > 0.0F) {
        t = (std::log(static_cast<double>(density)) - std::log(static_cast<double>(density_min))) /
            (std::log(static_cast<double>(density_max)) - std::log(static_cast<double>(density_min)));
        t = std::clamp(t, 0.0, 1.0);
    }
    // blue (240) -> green (120) -> red (0) through yellow, in HSV hue.
    const double hue = 240.0 * (1.0 - t);
    return QColor::fromHsvF(static_cast<float>(hue / 360.0), 0.85F, 0.95F);
}

UvPaintStats paint_uv_page(QPainter& painter, const QRectF& square, const UvLayout& layout,
                           int page, const UvOverlayOptions& options) {
    UvPaintStats drawn;
    painter.save();
    painter.fillRect(square, options.background);
    painter.setClipRect(square);

    const double width = square.width();
    const double height = square.height();
    const auto map = [&](const Eigen::Vector2f& uv) {
        return QPointF(square.left() + static_cast<double>(uv.x()) * width,
                       square.top() + static_cast<double>(uv.y()) * height);
    };

    // Fill: a stride sample bounded by max_filled_triangles, drawn without an outline so the
    // interior edges stay invisible and only chart boundaries read as outlines.
    std::size_t on_page = 0;
    for (const UvTriangle& triangle : layout.triangles) {
        if (triangle.page == page) {
            ++on_page;
        }
    }
    const std::size_t stride =
        options.max_filled_triangles > 0 && on_page > options.max_filled_triangles
            ? (on_page + options.max_filled_triangles - 1U) / options.max_filled_triangles
            : 1U;
    painter.setPen(Qt::NoPen);
    std::size_t seen = 0;
    for (const UvTriangle& triangle : layout.triangles) {
        if (triangle.page != page) {
            continue;
        }
        if (seen++ % stride != 0U) {
            continue;
        }
        QColor colour = options.chart;
        if (options.heat_map && triangle.density > 0.0F) {
            colour = uv_density_colour(triangle.density, layout.density_min, layout.density_max);
        }
        colour.setAlpha(options.heat_map ? 235 : 150);
        painter.setBrush(colour);
        QPolygonF polygon;
        polygon << map(triangle.uv[0]) << map(triangle.uv[1]) << map(triangle.uv[2]);
        painter.drawPolygon(polygon);
        ++drawn.triangles_filled;
    }

    painter.setBrush(Qt::NoBrush);
    painter.setPen(QPen(options.outline, 1.0));
    for (const UvEdge& edge : layout.boundary) {
        if (edge.page != page) {
            continue;
        }
        painter.drawLine(map(edge.uv[0]), map(edge.uv[1]));
        ++drawn.edges_drawn;
    }

    painter.setClipping(false);
    painter.setPen(QPen(options.frame, 1.0));
    painter.drawRect(square.adjusted(0.5, 0.5, -0.5, -0.5));
    painter.restore();
    return drawn;
}

QImage render_uv_page(const UvLayout& layout, int page, int side, const UvOverlayOptions& options,
                      UvPaintStats* stats) {
    side = std::max(side, 1);
    QImage image(side, side, QImage::Format_ARGB32_Premultiplied);
    image.fill(Qt::transparent);
    QPainter painter(&image);
    // No antialiasing: the pixel counts the tests compare must not depend on the platform's
    // rasteriser details beyond coverage.
    painter.setRenderHint(QPainter::Antialiasing, false);
    const UvPaintStats drawn =
        paint_uv_page(painter, QRectF(0.0, 0.0, side, side), layout, page, options);
    painter.end();
    if (stats != nullptr) {
        *stats = drawn;
    }
    return image;
}

QString uv_readout(const UvLayout& layout, int page) {
    if (layout.empty() && layout.stats.pages.empty()) {
        return QCoreApplication::translate("UvView", "No UV layout");
    }
    QStringList lines;
    const int pages = std::max(layout.page_count, 1);
    page = std::clamp(page, 0, pages - 1);
    lines << QCoreApplication::translate("UvView", "Page %1 of %2").arg(page + 1).arg(pages);
    if (static_cast<std::size_t>(page) < layout.stats.pages.size()) {
        const texturing::PageUvStats& stats = layout.stats.pages[static_cast<std::size_t>(page)];
        lines << QCoreApplication::translate("UvView", "%1 faces, fill %2%")
                     .arg(static_cast<qulonglong>(stats.face_count))
                     .arg(stats.fill_ratio * 100.0, 0, 'f', 1);
        lines << QCoreApplication::translate("UvView", "Overlap %1%")
                     .arg(stats.overlap_ratio * 100.0, 0, 'f', 2);
        lines << QCoreApplication::translate("UvView", "Density %1 / %2 / %3 texels per unit")
                     .arg(stats.density_min, 0, 'g', 4)
                     .arg(stats.density_median, 0, 'g', 4)
                     .arg(stats.density_max, 0, 'g', 4);
        if (stats.has_overlap) {
            lines << QCoreApplication::translate("UvView", "Warning: charts overlap");
        }
    }
    if (layout.stats.degenerate_faces > 0) {
        lines << QCoreApplication::translate("UvView", "Warning: %1 degenerate faces")
                     .arg(static_cast<qulonglong>(layout.stats.degenerate_faces));
    }
    return lines.join(QLatin1Char('\n'));
}

// --- UvView -----------------------------------------------------------------------------------

UvView::UvView(QWidget* parent) : QWidget(parent) {
    setObjectName(QStringLiteral("viewport.uv_view"));
    setAttribute(Qt::WA_NoSystemBackground);
    setToolTip(tr("UV layout of the model: chart outlines coloured by texel density. "
                  "Click to switch page."));
    update_size();
}

void UvView::set_layout(std::shared_ptr<const UvLayout> layout) {
    layout_ = std::move(layout);
    const int pages = layout_ != nullptr ? std::max(layout_->page_count, 1) : 1;
    page_ = std::clamp(page_, 0, pages - 1);
    update_size();
    update();
}

void UvView::set_page(int page) {
    const int pages = layout_ != nullptr ? std::max(layout_->page_count, 1) : 1;
    page = std::clamp(page, 0, pages - 1);
    if (page == page_) {
        return;
    }
    page_ = page;
    update();
    Q_EMIT page_changed(page_);
}

void UvView::set_heat_map(bool on) {
    if (options_.heat_map == on) {
        return;
    }
    options_.heat_map = on;
    update();
}

QString UvView::readout() const {
    return layout_ != nullptr ? uv_readout(*layout_, page_) : QString();
}

QImage UvView::render_chart(int side) const {
    static const UvLayout kEmpty;
    return render_uv_page(layout_ != nullptr ? *layout_ : kEmpty, page_, side, options_);
}

void UvView::update_size() {
    const QFontMetrics metrics(font());
    const int lines = std::max(static_cast<int>(readout().count(QLatin1Char('\n'))) + 1, 1);
    setFixedSize(kChartSide, kChartSide + 8 + lines * metrics.lineSpacing());
}

void UvView::paintEvent(QPaintEvent*) {
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing, false);
    const QRectF square(0.0, 0.0, kChartSide, kChartSide);
    static const UvLayout kEmpty;
    paint_uv_page(painter, square, layout_ != nullptr ? *layout_ : kEmpty, page_, options_);
    painter.fillRect(QRect(0, kChartSide, width(), height() - kChartSide), options_.background);
    painter.setPen(QColor(200, 210, 215));
    painter.drawText(QRect(4, kChartSide + 4, width() - 8, height() - kChartSide - 4),
                     Qt::AlignLeft | Qt::AlignTop, readout());
}

void UvView::mousePressEvent(QMouseEvent* event) {
    if (event->button() == Qt::LeftButton && layout_ != nullptr && layout_->page_count > 1) {
        set_page((page_ + 1) % layout_->page_count);
        event->accept();
        return;
    }
    QWidget::mousePressEvent(event);
}

}  // namespace alphashape::gui
