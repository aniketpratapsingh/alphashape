// MeasureDem -- see measure_dem.hpp.

#include "apps/gui/measure_dem.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <QColor>
#include <QEvent>
#include <QGraphicsPathItem>
#include <QGraphicsScene>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPainterPath>
#include <QPen>

#include "apps/gui/app.hpp"
#include "apps/gui/views2d/ortho_view.hpp"
#include "common/algorithm/elevation/dem_queries.hpp"
#include "common/commands/command.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/shapes.hpp"

namespace alphashape::gui {

namespace {

QPen measure_pen() {
    QPen pen(QColor(0, 200, 255));
    pen.setCosmetic(true);
    pen.setWidthF(1.5);
    pen.setStyle(Qt::DashLine);
    return pen;
}

/// The best-fit plane z = a*x + b*y + c through the DEM's valid cells inside
/// `polygon` (least squares). Empty when fewer than three cells are counted.
std::optional<elevation::BasePlane> best_fit_plane(const Elevation& dem,
                                                   const elevation::DemPolygon& polygon) {
    const RasterGrid& grid = dem.raster.grid;
    double sx = 0.0;
    double sy = 0.0;
    double sz = 0.0;
    double sxx = 0.0;
    double sxy = 0.0;
    double syy = 0.0;
    double sxz = 0.0;
    double syz = 0.0;
    std::size_t count = 0;
    for (int row = 0; row < grid.height; ++row) {
        for (int col = 0; col < grid.width; ++col) {
            if (!elevation::dem_cell_valid(dem, col, row)) {
                continue;
            }
            const Eigen::Vector2d centre = grid.pixel_center(col, row);
            if (!elevation::point_in_polygon(polygon, centre.x(), centre.y())) {
                continue;
            }
            const double x = centre.x();
            const double y = centre.y();
            const double z = static_cast<double>(dem.raster.at(col, row));
            sx += x;
            sy += y;
            sz += z;
            sxx += x * x;
            sxy += x * y;
            syy += y * y;
            sxz += x * z;
            syz += y * z;
            ++count;
        }
    }
    if (count < 3) {
        return std::nullopt;
    }
    const double n = static_cast<double>(count);
    // Solve the 3x3 normal equations by Cramer's rule.
    const double m[3][3] = {{sxx, sxy, sx}, {sxy, syy, sy}, {sx, sy, n}};
    const double det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                       m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                       m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if (std::abs(det) < 1e-12) {
        return std::nullopt;
    }
    const double rhs[3] = {sxz, syz, sz};
    const auto solve = [&](int column) {
        double a[3][3];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                a[r][c] = c == column ? rhs[r] : m[r][c];
            }
        }
        return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
                a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
                a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])) /
               det;
    };
    elevation::BasePlane plane;
    plane.a = solve(0);
    plane.b = solve(1);
    plane.c = solve(2);
    return plane;
}

}  // namespace

MeasureDem::MeasureDem(GuiApp& app, OrthoView& view, QObject* parent)
    : QObject(parent), app_(app), view_(view) {
    overlay_ = new QGraphicsPathItem();
    overlay_->setZValue(21.0);
    overlay_->setPen(measure_pen());
    overlay_->setBrush(Qt::NoBrush);
    overlay_->setVisible(false);
    if (view_.scene() != nullptr) {
        view_.scene()->addItem(overlay_);
    }
    error_handler_ = [this](const QString& title, const QString& message) {
        report(title, message);
    };
    view_.installEventFilter(this);
}

MeasureDem::~MeasureDem() = default;

void MeasureDem::set_tool(MeasureTool tool) {
    if (tool_ != tool) {
        cancel();
    }
    tool_ = tool;
}

bool MeasureDem::add_vertex(const QPointF& cell) {
    if (tool_ == MeasureTool::None) {
        return false;
    }
    pending_.push_back(cell);
    rebuild_overlay();
    Q_EMIT pending_changed();
    return true;
}

void MeasureDem::cancel() {
    if (pending_.empty()) {
        return;
    }
    pending_.clear();
    rebuild_overlay();
    Q_EMIT pending_changed();
}

bool MeasureDem::finish() {
    if (tool_ == MeasureTool::None) {
        return false;
    }
    const std::vector<QPointF> gesture = pending_;
    pending_.clear();
    rebuild_overlay();
    Q_EMIT pending_changed();
    if (tool_ == MeasureTool::Profile) {
        return measure_profile(gesture);
    }
    return measure_volume(gesture);
}

std::int32_t MeasureDem::active_dem_id() const {
    return app_.read_document([](const Document& document) {
        const Chunk* chunk = document.active_chunk();
        if (chunk == nullptr || chunk->elevations().empty()) {
            return std::int32_t{-1};
        }
        return chunk->active_elevation_id();
    });
}

std::optional<Eigen::Vector2d> MeasureDem::cell_to_plane(const QPointF& cell) const {
    const Orthomosaic& ortho = view_.orthomosaic();
    if (ortho.raster.empty()) {
        return std::nullopt;
    }
    const RasterGrid& grid = ortho.raster.grid;
    const double x = grid.origin_x + cell.x() * grid.pixel_size_x;
    const double y = grid.origin_y - cell.y() * grid.pixel_size_y;
    return Eigen::Vector2d(x, y);
}

bool MeasureDem::measure_profile(const std::vector<QPointF>& polyline) {
    if (polyline.size() < 2) {
        return false;
    }
    if (app_.jobs().busy()) {
        return false;
    }
    std::vector<Eigen::Vector2d> plane;
    plane.reserve(polyline.size());
    for (const QPointF& cell : polyline) {
        const std::optional<Eigen::Vector2d> point = cell_to_plane(cell);
        if (!point) {
            error_handler_(tr("Profile"), tr("The orthomosaic has no grid to map the line."));
            return false;
        }
        plane.push_back(*point);
    }
    // Sample inside the read lock so the DEM is never copied out of the document.
    struct Outcome {
        bool ok = false;
        bool no_dem = false;
        std::string error;
        ProfileResult result;
    };
    const Outcome outcome = app_.read_document([&plane](const Document& document) {
        Outcome out;
        const Chunk* chunk = document.active_chunk();
        if (chunk == nullptr || chunk->elevations().empty() || chunk->elevation().raster.empty()) {
            out.no_dem = true;
            return out;
        }
        const Elevation& dem = chunk->elevation();
        // The step is the DEM's own cell size, so a sample lands on every cell the line crosses.
        const double step = std::max(dem.raster.grid.pixel_size_x, 1e-9);
        std::vector<elevation::ProfileSample> samples;
        try {
            samples = elevation::profile(dem, plane, step);
        } catch (const std::exception& error) {
            out.error = error.what();
            return out;
        }
        double min_h = std::numeric_limits<double>::infinity();
        double max_h = -min_h;
        out.result.samples.reserve(samples.size());
        for (const elevation::ProfileSample& sample : samples) {
            ProfilePoint point;
            point.distance = sample.distance;
            point.height = sample.height;
            point.valid = sample.valid;
            out.result.samples.push_back(point);
            if (sample.valid) {
                min_h = std::min(min_h, sample.height);
                max_h = std::max(max_h, sample.height);
            }
        }
        out.result.length = samples.empty() ? 0.0 : samples.back().distance;
        if (max_h >= min_h) {
            out.result.min_height = min_h;
            out.result.max_height = max_h;
            out.result.has_range = true;
        }
        out.ok = true;
        return out;
    });
    if (outcome.no_dem) {
        error_handler_(tr("Profile"), tr("This chunk has no elevation model."));
        return false;
    }
    if (!outcome.ok) {
        error_handler_(tr("Profile"), QString::fromUtf8(outcome.error.c_str()));
        return false;
    }
    profile_ = outcome.result;
    last_plane_ = std::move(plane);
    last_was_volume_ = false;
    Q_EMIT measured();
    return true;
}

bool MeasureDem::measure_volume(const std::vector<QPointF>& polygon) {
    if (polygon.size() < 3) {
        return false;
    }
    if (app_.jobs().busy()) {
        return false;
    }
    elevation::DemPolygon ring;
    ring.reserve(polygon.size());
    for (const QPointF& cell : polygon) {
        const std::optional<Eigen::Vector2d> point = cell_to_plane(cell);
        if (!point) {
            error_handler_(tr("Volume"), tr("The orthomosaic has no grid to map the polygon."));
            return false;
        }
        ring.push_back(*point);
    }
    const VolumeBase base_kind = volume_base_;
    const double base_height = base_height_;
    // Integrate inside the read lock so the DEM is never copied out of the document.
    struct Outcome {
        bool ok = false;
        bool no_dem = false;
        bool no_plane = false;
        std::string error;
        VolumeMeasurement result;
    };
    const Outcome outcome = app_.read_document([&ring, base_kind, base_height](const Document& document) {
        Outcome out;
        const Chunk* chunk = document.active_chunk();
        if (chunk == nullptr || chunk->elevations().empty() || chunk->elevation().raster.empty()) {
            out.no_dem = true;
            return out;
        }
        const Elevation& dem = chunk->elevation();
        elevation::BaseFn base;
        if (base_kind == VolumeBase::BestFit) {
            const std::optional<elevation::BasePlane> plane = best_fit_plane(dem, ring);
            if (!plane) {
                out.no_plane = true;
                return out;
            }
            base = elevation::base_from_plane(*plane);
        } else {
            base = [base_height](double, double) -> std::optional<double> { return base_height; };
        }
        elevation::VolumeResult volume;
        try {
            volume = elevation::volume(dem, ring, base);
        } catch (const std::exception& error) {
            out.error = error.what();
            return out;
        }
        out.result.fill = volume.above;
        out.result.cut = volume.below;
        out.result.net = volume.net;
        out.result.area = volume.area;
        out.result.cells = volume.cells;
        out.ok = true;
        return out;
    });
    if (outcome.no_dem) {
        error_handler_(tr("Volume"), tr("This chunk has no elevation model."));
        return false;
    }
    if (outcome.no_plane) {
        error_handler_(tr("Volume"),
                       tr("The polygon has too few valid cells for a best-fit plane."));
        return false;
    }
    if (!outcome.ok) {
        error_handler_(tr("Volume"), QString::fromUtf8(outcome.error.c_str()));
        return false;
    }
    volume_ = outcome.result;
    last_plane_ = std::move(ring);
    last_was_volume_ = true;
    Q_EMIT measured();
    return true;
}

bool MeasureDem::save_as_shape() {
    if (last_plane_.size() < 2) {
        return false;
    }
    if (app_.jobs().busy()) {
        return false;
    }
    const std::int32_t chunk_id = app_.read_document([](const Document& document) {
        const Chunk* chunk = document.active_chunk();
        return chunk != nullptr ? chunk->id() : std::int32_t{-1};
    });
    if (chunk_id < 0) {
        return false;
    }
    Shape shape;
    shape.layer = "Measurements";
    if (last_was_volume_) {
        shape.type = ShapeType::Polygon;
        shape.label = "Volume";
        shape.attributes["area"] = std::to_string(volume_.area);
        shape.attributes["cut"] = std::to_string(volume_.cut);
        shape.attributes["fill"] = std::to_string(volume_.fill);
        shape.attributes["net"] = std::to_string(volume_.net);
    } else {
        shape.type = ShapeType::Polyline;
        shape.label = "Profile";
        shape.attributes["length"] = std::to_string(profile_.length);
        shape.attributes["min"] = std::to_string(profile_.min_height);
        shape.attributes["max"] = std::to_string(profile_.max_height);
    }
    for (const Eigen::Vector2d& point : last_plane_) {
        shape.vertices.emplace_back(point.x(), point.y(), 0.0);
    }
    try {
        app_.execute(make_add_shape_command(chunk_id, std::move(shape)));
    } catch (const std::exception& error) {
        error_handler_(tr("Save as shape"), QString::fromUtf8(error.what()));
        return false;
    }
    return true;
}

bool MeasureDem::eventFilter(QObject* watched, QEvent* event) {
    if (watched != &view_ || tool_ == MeasureTool::None) {
        return QObject::eventFilter(watched, event);
    }
    if (event->type() == QEvent::MouseButtonPress) {
        auto* mouse = static_cast<QMouseEvent*>(event);
        if (mouse->button() != Qt::LeftButton || (mouse->modifiers() & Qt::AltModifier)) {
            return false;
        }
        add_vertex(view_.mapToScene(mouse->pos()));
        return true;
    }
    if (event->type() == QEvent::MouseButtonDblClick) {
        finish();
        return true;
    }
    return QObject::eventFilter(watched, event);
}

void MeasureDem::rebuild_overlay() {
    if (overlay_ == nullptr) {
        return;
    }
    if (pending_.empty()) {
        overlay_->setPath(QPainterPath());
        overlay_->setVisible(false);
        return;
    }
    QPainterPath path;
    path.moveTo(pending_.front());
    for (std::size_t i = 1; i < pending_.size(); ++i) {
        path.lineTo(pending_[i]);
    }
    overlay_->setPath(path);
    overlay_->setVisible(true);
}

void MeasureDem::report(const QString& title, const QString& message) {
    QMessageBox::warning(&view_, title, message);
}

}  // namespace alphashape::gui
