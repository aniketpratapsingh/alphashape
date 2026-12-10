#pragma once

// DemEditTools: draw a polygon over the ortho view and run a DEM edit on it.
//
// The tools wrap the existing DEM edit commands (dem_edit.hpp): fill (constant, plane or
// interpolated), erase and clip-to-polygon. Each gesture builds the polygon in the DEM's plane
// frame from the cells the user clicked, then executes the matching make_dem_*_command on the
// application's undo stack. The command stores only the tiles it touched (dem_commands.hpp), so
// undo restores the previous raster bit for bit without copying the whole DEM.
//
// Coordinates. The ortho view's scene is output cells of the ORTHOMOSAIC grid. The DEM has its
// own grid, which may differ in origin and cell size, so a clicked cell is first mapped to a
// plane point through the ortho grid and then to the DEM's plane frame. For the common case
// (the ortho was built from the DEM, so the two grids share a CRS and roughly a cell size) the
// mapping is a scale and an offset; the tools do not resample, they only convert the polygon.
//
// The polygon is drawn as a rubber band in the view's scene; a double click or Enter closes it.
// The tools are inert while a job owns the document.

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include <QObject>
#include <QPointF>
#include <QString>

class QGraphicsPathItem;

namespace alphashape {
class Chunk;
class Document;
}  // namespace alphashape

namespace alphashape::gui {

class GuiApp;
class OrthoView;

/// The DEM edit a drawn polygon runs.
enum class DemTool { None, FillConstant, FillPlane, FillInterpolate, Erase, Clip };

class DemEditTools : public QObject {
    Q_OBJECT

public:
    explicit DemEditTools(GuiApp& app, OrthoView& view, QObject* parent = nullptr);
    ~DemEditTools() override;

    /// Select the tool. Dropping to DemTool::None discards a pending polygon.
    void set_tool(DemTool tool);
    DemTool tool() const { return tool_; }

    /// The constant height a FillConstant gesture writes (in the DEM's units).
    void set_fill_value(double value) { fill_value_ = value; }
    double fill_value() const { return fill_value_; }

    /// The polygon being drawn, in scene (ortho cell) coordinates.
    const std::vector<QPointF>& pending_polygon() const { return pending_; }
    /// Add a vertex to the pending polygon (a click). Returns false when no tool is selected.
    bool add_vertex(const QPointF& cell);
    /// Close the pending polygon and run the selected tool as one undoable command. Returns
    /// false when the polygon has fewer than three vertices, no DEM exists, a job runs, or the
    /// command failed.
    bool close_polygon();
    /// Drop the pending polygon.
    void cancel_polygon();
    /// True while a polygon is being drawn.
    bool drawing() const { return !pending_.empty(); }

    /// Run the selected tool on `polygon` (scene cells) directly, without the click path. This
    /// is what close_polygon() calls, so a test drives the same path.
    bool apply_polygon(const std::vector<QPointF>& polygon);

    /// The active DEM asset id, or -1.
    std::int32_t active_dem_id() const;

    /// Told about a failed command (title, message). Default: a warning box.
    using ErrorHandler = std::function<void(const QString& title, const QString& message)>;
    void set_error_handler(ErrorHandler handler);

    /// The rubber-band item the pending polygon is drawn into.
    QGraphicsPathItem* overlay() const { return overlay_; }

Q_SIGNALS:
    /// The pending polygon changed (a vertex added or the polygon cleared).
    void polygon_changed();

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    /// Map a scene (ortho cell) point to the DEM's plane frame.
    std::optional<Eigen::Vector2d> cell_to_plane(const QPointF& cell) const;
    /// Rebuild the rubber-band path.
    void rebuild_overlay();
    void report(const QString& title, const QString& message);

    GuiApp& app_;
    OrthoView& view_;
    QGraphicsPathItem* overlay_ = nullptr;
    DemTool tool_ = DemTool::None;
    double fill_value_ = 0.0;
    std::vector<QPointF> pending_;
    ErrorHandler error_handler_;
};

}  // namespace alphashape::gui
