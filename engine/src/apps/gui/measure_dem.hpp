#pragma once

// MeasureDem: the Profile and Volume measurement tools over the ortho view.
//
// Profile. The user draws a polyline over the ortho view; the tool samples the
// active DEM along it with the engine profile function at a step equal to the
// DEM's cell size, and shows a small chart (distance vs height) with the length
// and the height range. "Save as shape" stores the polyline as a shape with
// length/min/max attributes, as one undoable command.
//
// Volume. The user draws a polygon; the tool integrates the DEM against a base
// plane (a constant height, or the best-fit plane through the polygon's cells)
// with the engine volume function, and shows cut/fill/area. "Save as shape"
// stores the polygon with the same attributes.
//
// Coordinates. The ortho view's scene is output cells of the ORTHOMOSAIC grid.
// A clicked cell is mapped to a plane point through the ortho grid, then to the
// DEM's plane frame (the two grids share a CRS in the common case). The tools
// are inert while a job owns the document, and they never hold a Chunk pointer
// across a read_document() call: the DEM is copied out under the lock, and the
// measurement runs on that copy.

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include <QObject>
#include <QPointF>
#include <QString>

#include "common/core/chunk.hpp"

class QGraphicsPathItem;

namespace alphashape {
class Chunk;
class Document;
}  // namespace alphashape

namespace alphashape::gui {

class GuiApp;
class OrthoView;

/// Which measurement a gesture runs.
enum class MeasureTool { None, Profile, Volume };

/// The base plane a volume is measured against.
enum class VolumeBase { Constant, BestFit };

/// One profile sample, in the DEM's plane frame.
struct ProfilePoint {
    double distance = 0.0;
    double height = 0.0;
    bool valid = false;
};

/// The result of a profile measurement.
struct ProfileResult {
    std::vector<ProfilePoint> samples;
    double length = 0.0;
    double min_height = 0.0;
    double max_height = 0.0;
    bool has_range = false;
};

/// The result of a volume measurement.
struct VolumeMeasurement {
    double cut = 0.0;   ///< volume below the base (positive)
    double fill = 0.0;  ///< volume above the base (positive)
    double net = 0.0;
    double area = 0.0;
    std::size_t cells = 0;
};

class MeasureDem : public QObject {
    Q_OBJECT

public:
    explicit MeasureDem(GuiApp& app, OrthoView& view, QObject* parent = nullptr);
    ~MeasureDem() override;

    /// Select the tool. Dropping to MeasureTool::None discards a pending gesture.
    void set_tool(MeasureTool tool);
    MeasureTool tool() const { return tool_; }

    /// The constant base height a Volume gesture uses (VolumeBase::Constant).
    void set_base_height(double height) { base_height_ = height; }
    double base_height() const { return base_height_; }
    void set_volume_base(VolumeBase base) { volume_base_ = base; }
    VolumeBase volume_base() const { return volume_base_; }

    /// The vertices being drawn, in scene (ortho cell) coordinates.
    const std::vector<QPointF>& pending() const { return pending_; }
    /// Add a vertex (a click). False when no tool is selected.
    bool add_vertex(const QPointF& cell);
    /// Finish the gesture and measure. A profile needs two vertices, a volume
    /// three. False when there are too few, no DEM exists, or a job runs.
    bool finish();
    /// Drop the pending gesture.
    void cancel();
    bool drawing() const { return !pending_.empty(); }

    /// Measure a profile along `polyline` (scene cells) directly, without the
    /// click path. This is what finish() calls, so a test drives the same path.
    bool measure_profile(const std::vector<QPointF>& polyline);
    /// Measure a volume over `polygon` (scene cells) directly.
    bool measure_volume(const std::vector<QPointF>& polygon);

    /// The last profile / volume result.
    const ProfileResult& profile_result() const { return profile_; }
    const VolumeMeasurement& volume_result() const { return volume_; }

    /// Store the last measured gesture as a shape (polyline for a profile,
    /// polygon for a volume) with its attributes, as one undoable command.
    /// False when there is nothing to save or the command failed.
    bool save_as_shape();

    /// The active DEM asset id, or -1.
    std::int32_t active_dem_id() const;

    /// Told about a failed command (title, message). Default: a warning box.
    using ErrorHandler = std::function<void(const QString& title, const QString& message)>;
    void set_error_handler(ErrorHandler handler);

    /// The rubber-band item the pending gesture is drawn into.
    QGraphicsPathItem* overlay() const { return overlay_; }

Q_SIGNALS:
    /// The pending gesture changed (a vertex added or the gesture cleared).
    void pending_changed();
    /// A measurement finished (the chart and readout should refresh).
    void measured();

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    /// Map a scene (ortho cell) point to the DEM's plane frame.
    std::optional<Eigen::Vector2d> cell_to_plane(const QPointF& cell) const;
    /// Copy the active DEM out under the document lock (empty when there is none).
    std::optional<Elevation> read_dem() const;
    void rebuild_overlay();
    void report(const QString& title, const QString& message);

    GuiApp& app_;
    OrthoView& view_;
    QGraphicsPathItem* overlay_ = nullptr;
    MeasureTool tool_ = MeasureTool::None;
    VolumeBase volume_base_ = VolumeBase::Constant;
    double base_height_ = 0.0;
    std::vector<QPointF> pending_;
    ProfileResult profile_;
    VolumeMeasurement volume_;
    /// The plane-frame vertices of the last measured gesture, for save_as_shape().
    std::vector<Eigen::Vector2d> last_plane_;
    /// True when the last measurement was a volume (so save_as_shape() writes a polygon).
    bool last_was_volume_ = false;
    ErrorHandler error_handler_;
};

}  // namespace alphashape::gui
