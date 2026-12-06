#pragma once

/// @file select_task.hpp
/// @brief Point selection and point-cloud editing tasks.
///
/// The selection lives on the point cloud as one flag per point (`PointCloud::selected`,
/// empty = nothing selected). Every selection task computes a hit set from a rule and
/// folds it into the stored selection with `combine` ("replace" by default, "add",
/// "subtract" or "intersect"); the result is one undoable command
/// (make_set_point_selection_command). The editing tasks act on the selection:
///
///   SelectPointsByMask    points whose projection falls on a masked-out pixel
///                         (`require` "any" camera, or "all" cameras that see the point)
///   SelectPointsByColor  `colour` "#rrggbb" within `tolerance` (0..255) on each channel
///   SelectPointsByShapes  inside / outside the polygons of the shapes layer `shapes_layer`
///   SelectPointsByHeight  chunk-frame Z in [`min`, `max`]
///   SelectPointsByRegion  inside / outside the chunk's bounding region
///   InvertSelection       flips every flag (nothing selected becomes everything)
///   CropSelectedPoints    keeps the selected points (the selection stays on them)
///   RemoveSelectedPoints  deletes the selected points
///   AssignClass           sets `class_value` on the selection (all points when none is
///                         selected); class 0 resets the classification
///
/// Shapes are read in the chunk frame; a polygon may carry `min_altitude` / `max_altitude`
/// attributes that bound the volume it selects. A shape without an `EPSG` attribute is read
/// in the chunk frame; one with an `EPSG` attribute is read in that CRS (altitude limits in
/// its vertical units), which needs a georeferenced chunk.
///
/// All of these are explicit actions: no existing task changes behaviour.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/commands/command.hpp"
#include "common/tasks/task.hpp"
#include "model/cloud/cloud_ops.hpp"

namespace alphashape {

class Chunk;

/// Hits of the mask rule: a point is hit when its projection lands on a masked-out
/// pixel in at least one (`require_all` false) or in every camera that sees it
/// (`require_all` true; a point no masked camera sees is never hit). Only aligned
/// cameras with a valid mask take part; a mask of another size is sampled by scaling.
std::vector<std::uint8_t> select_points_by_mask(const Chunk& chunk, bool require_all);

/// A polygon of a shapes layer with the CRS its coordinates are expressed in.
struct ShapeRegion {
    cloud::PolygonRegion region;
    /// 0 = chunk frame; otherwise the shape's EPSG code. Vertex X/Y and the altitude
    /// limits are then in that CRS (its horizontal and vertical units).
    int epsg = 0;
};

/// The polygon regions of the shapes in `layer` (polygons, and closed polylines of three
/// or more vertices). Throws ValueError for a malformed altitude or EPSG attribute. An
/// empty result means the layer holds no polygon.
std::vector<ShapeRegion> shape_regions(const Chunk& chunk, const std::string& layer);

/// Points inside (or outside) the union of the layer's polygons. A polygon with an EPSG
/// attribute is tested in that CRS: the points are converted into it exactly through the
/// chunk transform and the CRS engine. Throws ValueError for such a shape on an
/// unreferenced chunk (no transform, so no CRS to convert through).
std::vector<std::uint8_t> select_points_by_shapes(const Chunk& chunk, const std::string& layer,
                                                  bool inside);

/// Base of the point-cloud edit tasks: chunk-targeted, one stage.
class PointCloudEditTask : public AbstractTask {
public:
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
};

class SelectPointsByMaskTask : public PointCloudEditTask {
public:
    std::string name() const override { return "SelectPointsByMask"; }
    void declare_params(Params& params) const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class SelectPointsByColorTask : public PointCloudEditTask {
public:
    std::string name() const override { return "SelectPointsByColor"; }
    void declare_params(Params& params) const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class SelectPointsByShapesTask : public PointCloudEditTask {
public:
    std::string name() const override { return "SelectPointsByShapes"; }
    void declare_params(Params& params) const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class SelectPointsByHeightTask : public PointCloudEditTask {
public:
    std::string name() const override { return "SelectPointsByHeight"; }
    void declare_params(Params& params) const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class SelectPointsByRegionTask : public PointCloudEditTask {
public:
    std::string name() const override { return "SelectPointsByRegion"; }
    void declare_params(Params& params) const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class InvertSelectionTask : public PointCloudEditTask {
public:
    std::string name() const override { return "InvertSelection"; }
    void declare_params(Params& params) const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class CropSelectedPointsTask : public PointCloudEditTask {
public:
    std::string name() const override { return "CropSelectedPoints"; }
    void declare_params(Params& params) const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class RemoveSelectedPointsTask : public PointCloudEditTask {
public:
    std::string name() const override { return "RemoveSelectedPoints"; }
    void declare_params(Params& params) const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class AssignClassTask : public PointCloudEditTask {
public:
    std::string name() const override { return "AssignClass"; }
    void declare_params(Params& params) const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

/// Command factories behind the editing tasks (the GUI uses them directly). Each throws
/// ValueError when the chunk has no point cloud; nothing changes until the command runs.

/// Keep only the selected points. Throws ValueError when no point is selected (the
/// result would be empty).
std::unique_ptr<AbstractCommand> make_crop_selected_points_command(const Chunk& chunk);

/// Delete the selected points. Throws ValueError when every point is selected (the
/// result would be empty); returns nullptr when nothing is selected.
std::unique_ptr<AbstractCommand> make_remove_selected_points_command(const Chunk& chunk);

/// Set `class_value` on the selected points, or on every point when none is selected.
std::unique_ptr<AbstractCommand> make_assign_class_command(const Chunk& chunk,
                                                           std::uint8_t class_value);

}  // namespace alphashape
