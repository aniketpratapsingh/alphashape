#pragma once

// SeamEditor: draw and edit the chunk's "seamlines" shape layer over an OrthoView.
//
// BuildSeamlines writes one polyline per boundary between two cameras' regions into the shape
// layer "seamlines" (attributes left_camera / right_camera, marker generated=BuildSeamlines).
// This editor draws those polylines over the ortho and lets the user drag a vertex; every move
// is one undoable command on the application's undo stack, so undo restores the exact vertex.
//
// Coordinates. A shape vertex is chunk-local (x, y, z). The ortho view's scene is output cells,
// so the editor maps a vertex to a cell through the ortho's grid: cell = (x - origin_x) /
// pixel_size_x, (origin_y - y) / pixel_size_y. The inverse maps a dragged cell back to a
// chunk-local vertex. The mapping is the identity for an unreferenced chunk whose ortho grid
// starts at the origin, which is the common case; a georeferenced chunk's ortho is in its CRS
// plane, and the editor maps through the grid the same way.
//
// Editing. A left click near a vertex starts a drag; releasing it commits one command. A click
// on a polyline's body (not a vertex) selects it. The editor never edits a generated seam's
// camera attributes; it only moves vertices, which is what "edit a seamline" means here.
//
// "Update orthomosaic" runs the existing UpdateOrthomosaic task through the job manager, so the
// edited seams are honoured by the next re-blend.

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <QObject>
#include <QPointF>
#include <QString>

#include <Eigen/Core>

#include "common/core/shapes.hpp"

class QGraphicsPathItem;
class QGraphicsScene;

namespace alphashape {
class Chunk;
class Document;
}  // namespace alphashape

namespace alphashape::gui {

class GuiApp;
class OrthoView;

/// One drawn seam polyline, in scene (cell) coordinates.
struct SeamPolyline {
    std::int32_t shape_id = -1;
    std::vector<QPointF> cells;
    bool closed = false;
};

class SeamEditor : public QObject {
    Q_OBJECT

public:
    /// The shape layer the editor reads and writes.
    static constexpr const char* kLayer = "seamlines";

    explicit SeamEditor(GuiApp& app, OrthoView& view, QObject* parent = nullptr);
    ~SeamEditor() override;

    /// Rebuild the drawn polylines from the active chunk's seamlines layer. A no-op while a
    /// job owns the document.
    void refresh();
    /// The polylines currently drawn, in scene coordinates.
    const std::vector<SeamPolyline>& polylines() const { return polylines_; }
    /// The number of drawn polylines.
    int polyline_count() const { return static_cast<int>(polylines_.size()); }

    /// The vertex of `shape_id` at `index`, in scene coordinates, or nullopt.
    std::optional<QPointF> vertex_cell(std::int32_t shape_id, int index) const;
    /// The scene position of every vertex of `shape_id` (empty when the shape is not drawn).
    std::vector<QPointF> shape_cells(std::int32_t shape_id) const;

    /// Move vertex `index` of `shape_id` to `cell` as one undoable command. Returns false when
    /// the shape or vertex does not exist, a job runs, or the move is a no-op. This is what the
    /// drag handler calls, so a test drives the same path without synthesising mouse events.
    bool move_vertex(std::int32_t shape_id, int index, const QPointF& cell);

    /// The shape under a scene position (a vertex hit wins over a body hit), or -1.
    std::int32_t shape_at(const QPointF& cell, double tolerance_cells = 6.0) const;
    /// The vertex under a scene position: (shape id, index), or (-1, -1).
    std::pair<std::int32_t, int> vertex_at(const QPointF& cell,
                                           double tolerance_cells = 6.0) const;

    /// The selected shape id, or -1.
    std::int32_t selected_shape() const { return selected_; }
    void set_selected_shape(std::int32_t shape_id);

    /// Run UpdateOrthomosaic through the job manager (the edited seams are honoured by the
    /// re-blend). Returns false when a job already runs or there is no active chunk.
    bool update_orthomosaic();

    /// Told about a failed command (title, message). Default: a warning box.
    using ErrorHandler = std::function<void(const QString& title, const QString& message)>;
    void set_error_handler(ErrorHandler handler);

    /// The scene item the polylines are drawn into (a child of the view's scene).
    QGraphicsPathItem* overlay() const { return overlay_; }

    /// True while a vertex drag is in progress (a test hook).
    bool dragging() const { return drag_shape_ >= 0; }

Q_SIGNALS:
    /// The drawn polylines changed (a refresh or an edit).
    void seams_changed();

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    /// The active chunk, or nullptr.
    Chunk* active_chunk();
    const Chunk* active_chunk() const;
    /// Map a chunk-local vertex to a scene cell through the ortho grid.
    QPointF local_to_cell(const Eigen::Vector3d& local) const;
    /// Map a scene cell back to a chunk-local vertex (z kept from `z`).
    Eigen::Vector3d cell_to_local(const QPointF& cell, double z) const;
    /// Rebuild the overlay path from the polylines.
    void rebuild_overlay();
    /// The shape's vertices in scene cells, or empty.
    std::vector<QPointF> cells_of(const Shape& shape) const;
    void report(const QString& title, const QString& message);

    GuiApp& app_;
    OrthoView& view_;
    QGraphicsPathItem* overlay_ = nullptr;
    std::vector<SeamPolyline> polylines_;
    std::int32_t selected_ = -1;
    ErrorHandler error_handler_;

    /// Drag state: the shape and vertex being moved, and the cell the drag started at.
    std::int32_t drag_shape_ = -1;
    int drag_vertex_ = -1;
    QPointF drag_start_cell_;
    QPointF drag_current_cell_;
};

}  // namespace alphashape::gui
