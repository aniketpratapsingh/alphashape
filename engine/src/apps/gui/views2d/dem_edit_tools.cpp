// DemEditTools -- see dem_edit_tools.hpp.

#include "apps/gui/views2d/dem_edit_tools.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <utility>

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
#include "common/algorithm/elevation/dem_edit.hpp"
#include "common/commands/command.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"

namespace alphashape::gui {

namespace {

QPen rubber_pen() {
    QPen pen(QColor(255, 120, 0));
    pen.setCosmetic(true);
    pen.setWidthF(1.5);
    pen.setStyle(Qt::DashLine);
    return pen;
}

}  // namespace

DemEditTools::DemEditTools(GuiApp& app, OrthoView& view, QObject* parent)
    : QObject(parent), app_(app), view_(view) {
    overlay_ = new QGraphicsPathItem();
    overlay_->setZValue(20.0);
    overlay_->setPen(rubber_pen());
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

DemEditTools::~DemEditTools() = default;

void DemEditTools::set_tool(DemTool tool) {
    if (tool_ != tool) {
        cancel_polygon();
    }
    tool_ = tool;
}

bool DemEditTools::add_vertex(const QPointF& cell) {
    if (tool_ == DemTool::None) {
        return false;
    }
    pending_.push_back(cell);
    rebuild_overlay();
    Q_EMIT polygon_changed();
    return true;
}

void DemEditTools::cancel_polygon() {
    if (pending_.empty()) {
        return;
    }
    pending_.clear();
    rebuild_overlay();
    Q_EMIT polygon_changed();
}

bool DemEditTools::close_polygon() {
    if (pending_.size() < 3) {
        return false;
    }
    const std::vector<QPointF> polygon = pending_;
    pending_.clear();
    rebuild_overlay();
    Q_EMIT polygon_changed();
    return apply_polygon(polygon);
}

std::int32_t DemEditTools::active_dem_id() const {
    const Chunk* chunk = app_.read_document([](const Document& document) {
        return document.active_chunk();
    });
    if (chunk == nullptr || chunk->elevations().empty()) {
        return -1;
    }
    return chunk->active_elevation_id();
}

std::optional<Eigen::Vector2d> DemEditTools::cell_to_plane(const QPointF& cell) const {
    const Orthomosaic& ortho = view_.orthomosaic();
    if (ortho.raster.empty()) {
        return std::nullopt;
    }
    const RasterGrid& grid = ortho.raster.grid;
    // The ortho cell's centre in the ortho's plane frame.
    const double x = grid.origin_x + cell.x() * grid.pixel_size_x;
    const double y = grid.origin_y - cell.y() * grid.pixel_size_y;
    return Eigen::Vector2d(x, y);
}

bool DemEditTools::apply_polygon(const std::vector<QPointF>& polygon) {
    if (tool_ == DemTool::None || polygon.size() < 3) {
        return false;
    }
    if (app_.jobs().busy()) {
        return false;
    }
    Chunk* chunk = app_.document().active_chunk();
    if (chunk == nullptr || chunk->elevations().empty()) {
        error_handler_(tr("DEM edit"), tr("This chunk has no elevation model."));
        return false;
    }
    const std::int32_t chunk_id = chunk->id();
    const std::int32_t asset_id = chunk->active_elevation_id();
    if (asset_id < 0) {
        error_handler_(tr("DEM edit"), tr("This chunk has no active elevation model."));
        return false;
    }
    std::vector<Eigen::Vector2d> ring;
    ring.reserve(polygon.size());
    for (const QPointF& cell : polygon) {
        const std::optional<Eigen::Vector2d> plane = cell_to_plane(cell);
        if (!plane) {
            error_handler_(tr("DEM edit"), tr("The orthomosaic has no grid to map the polygon."));
            return false;
        }
        ring.push_back(*plane);
    }
    try {
        std::unique_ptr<AbstractCommand> command;
        switch (tool_) {
            case DemTool::FillConstant:
            case DemTool::FillPlane:
            case DemTool::FillInterpolate: {
                elevation::Patch patch;
                patch.polygon = ring;
                if (tool_ == DemTool::FillConstant) {
                    patch.fill = elevation::PatchFill::Constant;
                    patch.value = fill_value_;
                } else if (tool_ == DemTool::FillPlane) {
                    patch.fill = elevation::PatchFill::Plane;
                    patch.fit_plane = true;
                } else {
                    patch.fill = elevation::PatchFill::Interpolate;
                }
                std::vector<elevation::Patch> patches;
                patches.push_back(std::move(patch));
                command = elevation::make_dem_fill_command(chunk_id, asset_id,
                                                           std::move(patches));
                break;
            }
            case DemTool::Erase: {
                std::vector<elevation::Ring> rings;
                rings.push_back(ring);
                command = elevation::make_dem_erase_command(chunk_id, asset_id,
                                                            std::move(rings));
                break;
            }
            case DemTool::Clip: {
                std::vector<elevation::Ring> rings;
                rings.push_back(ring);
                command = elevation::make_dem_clip_command(chunk_id, asset_id,
                                                           std::move(rings));
                break;
            }
            case DemTool::None:
                return false;
        }
        app_.execute(std::move(command));
    } catch (const std::exception& error) {
        error_handler_(tr("DEM edit"), QString::fromUtf8(error.what()));
        return false;
    }
    return true;
}

void DemEditTools::set_error_handler(ErrorHandler handler) {
    error_handler_ = std::move(handler);
}

void DemEditTools::rebuild_overlay() {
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

bool DemEditTools::eventFilter(QObject* watched, QEvent* event) {
    if (watched != &view_ || tool_ == DemTool::None) {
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
        close_polygon();
        return true;
    }
    return QObject::eventFilter(watched, event);
}

void DemEditTools::report(const QString& title, const QString& message) {
    QMessageBox::warning(&view_, title, message);
}

}  // namespace alphashape::gui
