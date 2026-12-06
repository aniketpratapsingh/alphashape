#pragma once

/// @file colorize_task.hpp
/// @brief ColorizePointCloud: give the active point cloud per-point colours.
///
/// Params: `source_data` ("images" or "orthomosaic", default "images"); `cameras`
/// (labels or numeric ids of the cameras to sample, empty = every enabled camera;
/// images only); `apply_masks` (bool, default true: a masked pixel never supplies a
/// colour); `keep_colors` (bool, default false). With the default the cloud's
/// colours are overwritten; with true, points that already have a colour keep it and
/// only the others are coloured. A point no source covers keeps its existing colour,
/// or becomes mid-grey when it has none. See colorize.hpp for the visibility and
/// blending rule.
///
/// With the orthomosaic each point is first expressed in the orthomosaic's CRS through the
/// chunk transform (elevation::SurfaceFrame); only an unreferenced chunk uses the point's
/// coordinates directly.
///
/// An explicit action: BuildPointCloud's output is unchanged. The edit is one
/// undoable command (make_set_point_cloud_command).

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class ColorizePointCloudTask : public AbstractTask {
public:
    std::string name() const override { return "ColorizePointCloud"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
