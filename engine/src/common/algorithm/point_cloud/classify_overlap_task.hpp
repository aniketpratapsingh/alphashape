#pragma once

/// @file classify_overlap_task.hpp
/// @brief ClassifyOverlapPoints: mark the points more than one camera sees.
///
/// Params: `cameras` (string list of labels or ids, default empty = every enabled
/// camera). A point is an overlap point when at least two of the chosen cameras see
/// it: it projects inside the image (1 px tolerance at the border) and no nearer
/// point of the cloud covers its pixel neighbourhood (a coarse per-camera z-buffer of
/// the cloud itself, in the spirit of the visibility vote of Labatut et al. 2007).
/// When the cloud records `source_camera`, that camera counts as a view without
/// the occlusion test (it produced the point), so only the other cameras are tested.
/// Overlap points get the class OverlapPoints; all other classes are left alone.
///
/// An explicit action: BuildPointCloud's output is unchanged. The edit is one undoable
/// command.

#include <cstdint>
#include <string>
#include <vector>

#include "common/core/chunk.hpp"
#include "common/tasks/task.hpp"

namespace alphashape {

/// For every point of the chunk's cloud, the number of cameras (out of
/// `camera_ids`, empty = all enabled cameras with a valid sensor) that see it.
/// Throws CancelledError when `progress` asks to stop.
std::vector<std::uint16_t> count_point_views(const Chunk& chunk,
                                             const std::vector<std::int32_t>& camera_ids,
                                             const Progress& progress);

class ClassifyOverlapPointsTask : public AbstractTask {
public:
    std::string name() const override { return "ClassifyOverlapPoints"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
