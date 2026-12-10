// SeamEditor -- see seam_editor.hpp.

#include "apps/gui/views2d/seam_editor.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <utility>

#include <Eigen/Core>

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
#include "common/commands/command.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/params.hpp"
#include "common/tasks/registry.hpp"

namespace alphashape::gui {

namespace {

/// The pen of a seam polyline.
QPen seam_pen(bool selected) {
    QPen pen(selected ? QColor(255, 196, 0) : QColor(0, 200, 255));
    pen.setCosmetic(true);
    pen.setWidthF(selected ? 2.0 : 1.5);
    return pen;
}

/// The pen of a vertex handle.
QPen vertex_pen() {
    QPen pen(QColor(255, 255, 255));
    pen.setCosmetic(true);
    pen.setWidthF(1.0);
    return pen;
}

}  // namespace

SeamEditor::SeamEditor(GuiApp& app, OrthoView& view, QObject* parent)
    : QObject(parent), app_(app), view_(view) {
    overlay_ = new QGraphicsPathItem();
    overlay_->setZValue(10.0);
    overlay_->setPen(seam_pen(false));
    overlay_->setBrush(Qt::NoBrush);
    if (view_.scene() != nullptr) {
        view_.scene()->addItem(overlay_);
    }
    error_handler_ = [this](const QString& title, const QString& message) {
        report(title, message);
    };
    view_.installEventFilter(this);
    connect(&view_, &OrthoView::view_changed, this, [this]() { rebuild_overlay(); });
    connect(&view_, &OrthoView::tile_ready, this, [this]() { rebuild_overlay(); });
    refresh();
}

SeamEditor::~SeamEditor() = default;

Chunk* SeamEditor::active_chunk() {
    return app_.document().active_chunk();
}

const Chunk* SeamEditor::active_chunk() const {
    return app_.document().active_chunk();
}

void SeamEditor::refresh() {
    polylines_.clear();
    if (app_.jobs().busy()) {
        rebuild_overlay();
        return;
    }
    const Chunk* chunk = active_chunk();
    if (chunk == nullptr) {
        rebuild_overlay();
        Q_EMIT seams_changed();
        return;
    }
    for (const Shape& shape : chunk->shapes().features) {
        if (shape.layer != kLayer) {
            continue;
        }
        if (shape.type != ShapeType::Polyline && shape.type != ShapeType::Polygon) {
            continue;
        }
        SeamPolyline polyline;
        polyline.shape_id = shape.id;
        polyline.closed = shape.closed || shape.type == ShapeType::Polygon;
        polyline.cells = cells_of(shape);
        if (polyline.cells.size() >= 2) {
            polylines_.push_back(std::move(polyline));
        }
    }
    if (selected_ >= 0) {
        const bool still_there = std::any_of(
            polylines_.begin(), polylines_.end(),
            [this](const SeamPolyline& p) { return p.shape_id == selected_; });
        if (!still_there) {
            selected_ = -1;
        }
    }
    rebuild_overlay();
    Q_EMIT seams_changed();
}

std::vector<QPointF> SeamEditor::cells_of(const Shape& shape) const {
    std::vector<QPointF> cells;
    cells.reserve(shape.vertices.size());
    for (const Eigen::Vector3d& vertex : shape.vertices) {
        cells.push_back(local_to_cell(vertex));
    }
    return cells;
}

QPointF SeamEditor::local_to_cell(const Eigen::Vector3d& local) const {
    const Orthomosaic& ortho = view_.orthomosaic();
    if (ortho.raster.empty()) {
        return QPointF(local.x(), -local.y());
    }
    const RasterGrid& grid = ortho.raster.grid;
    const double col = (local.x() - grid.origin_x) / grid.pixel_size_x;
    const double row = (grid.origin_y - local.y()) / grid.pixel_size_y;
    return QPointF(col, row);
}

Eigen::Vector3d SeamEditor::cell_to_local(const QPointF& cell, double z) const {
    const Orthomosaic& ortho = view_.orthomosaic();
    if (ortho.raster.empty()) {
        return Eigen::Vector3d(cell.x(), -cell.y(), z);
    }
    const RasterGrid& grid = ortho.raster.grid;
    const double x = grid.origin_x + cell.x() * grid.pixel_size_x;
    const double y = grid.origin_y - cell.y() * grid.pixel_size_y;
    return Eigen::Vector3d(x, y, z);
}

std::optional<QPointF> SeamEditor::vertex_cell(std::int32_t shape_id, int index) const {
    for (const SeamPolyline& polyline : polylines_) {
        if (polyline.shape_id != shape_id) {
            continue;
        }
        if (index < 0 || index >= static_cast<int>(polyline.cells.size())) {
            return std::nullopt;
        }
        return polyline.cells[static_cast<std::size_t>(index)];
    }
    return std::nullopt;
}

std::vector<QPointF> SeamEditor::shape_cells(std::int32_t shape_id) const {
    for (const SeamPolyline& polyline : polylines_) {
        if (polyline.shape_id == shape_id) {
            return polyline.cells;
        }
    }
    return {};
}

bool SeamEditor::move_vertex(std::int32_t shape_id, int index, const QPointF& cell) {
    if (app_.jobs().busy()) {
        return false;
    }
    Chunk* chunk = active_chunk();
    if (chunk == nullptr) {
        return false;
    }
    Shape* shape = nullptr;
    for (Shape& candidate : chunk->shapes().features) {
        if (candidate.id == shape_id) {
            shape = &candidate;
            break;
        }
    }
    if (shape == nullptr || index < 0 || index >= static_cast<int>(shape->vertices.size())) {
        return false;
    }
    const Eigen::Vector3d before = shape->vertices[static_cast<std::size_t>(index)];
    const Eigen::Vector3d after = cell_to_local(cell, before.z());
    if ((after - before).squaredNorm() < 1e-12) {
        return false;
    }
    const std::int32_t chunk_id = chunk->id();
    const std::int32_t vertex_index = index;
    const Eigen::Vector3d target = after;
    try {
        app_.execute(make_move_shape_vertex_command(chunk_id, shape_id, vertex_index, target));
    } catch (const std::exception& error) {
        error_handler_(tr("Move seam vertex"), QString::fromUtf8(error.what()));
        return false;
    }
    refresh();
    return true;
}

std::int32_t SeamEditor::shape_at(const QPointF& cell, double tolerance_cells) const {
    const std::pair<std::int32_t, int> vertex = vertex_at(cell, tolerance_cells);
    if (vertex.first >= 0) {
        return vertex.first;
    }
    // A body hit: the nearest segment within tolerance.
    double best = tolerance_cells;
    std::int32_t best_shape = -1;
    for (const SeamPolyline& polyline : polylines_) {
        const std::size_t n = polyline.cells.size();
        const std::size_t segments = polyline.closed ? n : (n > 0 ? n - 1 : 0);
        for (std::size_t i = 0; i < segments; ++i) {
            const QPointF& a = polyline.cells[i];
            const QPointF& b = polyline.cells[(i + 1) % n];
            const QPointF ab = b - a;
            const double length2 = ab.x() * ab.x() + ab.y() * ab.y();
            double t = 0.0;
            if (length2 > 0.0) {
                t = ((cell.x() - a.x()) * ab.x() + (cell.y() - a.y()) * ab.y()) / length2;
                t = std::clamp(t, 0.0, 1.0);
            }
            const QPointF closest = a + t * ab;
            const double distance = std::hypot(cell.x() - closest.x(), cell.y() - closest.y());
            if (distance < best) {
                best = distance;
                best_shape = polyline.shape_id;
            }
        }
    }
    return best_shape;
}

std::pair<std::int32_t, int> SeamEditor::vertex_at(const QPointF& cell,
                                                   double tolerance_cells) const {
    double best = tolerance_cells;
    std::pair<std::int32_t, int> hit{-1, -1};
    for (const SeamPolyline& polyline : polylines_) {
        for (int i = 0; i < static_cast<int>(polyline.cells.size()); ++i) {
            const QPointF& vertex = polyline.cells[static_cast<std::size_t>(i)];
            const double distance =
                std::hypot(cell.x() - vertex.x(), cell.y() - vertex.y());
            if (distance < best) {
                best = distance;
                hit = {polyline.shape_id, i};
            }
        }
    }
    return hit;
}

void SeamEditor::set_selected_shape(std::int32_t shape_id) {
    selected_ = shape_id;
    rebuild_overlay();
}

bool SeamEditor::update_orthomosaic() {
    if (app_.jobs().busy()) {
        return false;
    }
    const Chunk* chunk = active_chunk();
    if (chunk == nullptr) {
        return false;
    }
    try {
        Params params = make_params(builtin_registry().require("UpdateOrthomosaic"));
        params.set("seamlines_layer", ParamValue{std::string(kLayer)});
        app_.jobs().submit("UpdateOrthomosaic", std::move(params), chunk->id());
    } catch (const std::exception& error) {
        error_handler_(tr("Update orthomosaic"), QString::fromUtf8(error.what()));
        return false;
    }
    return true;
}

void SeamEditor::set_error_handler(ErrorHandler handler) {
    error_handler_ = std::move(handler);
}

void SeamEditor::rebuild_overlay() {
    if (overlay_ == nullptr) {
        return;
    }
    QPainterPath path;
    for (const SeamPolyline& polyline : polylines_) {
        if (polyline.cells.empty()) {
            continue;
        }
        path.moveTo(polyline.cells.front());
        for (std::size_t i = 1; i < polyline.cells.size(); ++i) {
            path.lineTo(polyline.cells[i]);
        }
        if (polyline.closed) {
            path.closeSubpath();
        }
    }
    overlay_->setPath(path);
    overlay_->setPen(seam_pen(selected_ >= 0));
    // The vertex handles are drawn as small squares in the same path item's pen; a separate
    // item per vertex would be thousands of items on a large layer, so the handles are drawn
    // by the view's foreground instead. Here the path alone is enough for hit testing.
    overlay_->setVisible(!polylines_.empty());
}

bool SeamEditor::eventFilter(QObject* watched, QEvent* event) {
    if (watched != &view_) {
        return QObject::eventFilter(watched, event);
    }
    if (event->type() == QEvent::MouseButtonPress) {
        auto* mouse = static_cast<QMouseEvent*>(event);
        if (mouse->button() != Qt::LeftButton || (mouse->modifiers() & Qt::AltModifier)) {
            return false;
        }
        const QPointF cell = view_.mapToScene(mouse->pos());
        const std::pair<std::int32_t, int> vertex = vertex_at(cell);
        if (vertex.first >= 0) {
            drag_shape_ = vertex.first;
            drag_vertex_ = vertex.second;
            drag_start_cell_ = cell;
            drag_current_cell_ = cell;
            selected_ = vertex.first;
            rebuild_overlay();
            return true;
        }
        const std::int32_t shape = shape_at(cell);
        if (shape >= 0) {
            selected_ = shape;
            rebuild_overlay();
            return true;
        }
        return false;
    }
    if (event->type() == QEvent::MouseMove && drag_shape_ >= 0) {
        auto* mouse = static_cast<QMouseEvent*>(event);
        drag_current_cell_ = view_.mapToScene(mouse->pos());
        return true;
    }
    if (event->type() == QEvent::MouseButtonRelease && drag_shape_ >= 0) {
        auto* mouse = static_cast<QMouseEvent*>(event);
        if (mouse->button() != Qt::LeftButton) {
            return false;
        }
        const std::int32_t shape = drag_shape_;
        const int vertex = drag_vertex_;
        const QPointF cell = view_.mapToScene(mouse->pos());
        drag_shape_ = -1;
        drag_vertex_ = -1;
        move_vertex(shape, vertex, cell);
        return true;
    }
    return QObject::eventFilter(watched, event);
}

void SeamEditor::report(const QString& title, const QString& message) {
    QMessageBox::warning(&view_, title, message);
}

}  // namespace alphashape::gui
