#pragma once

/// @file smooth_cloud_task.hpp
/// @brief SmoothPointCloud: denoise the active point cloud, keeping creases.
///
/// Params: `strength` (float, 0..1, default 0.5) is the fraction of the way each
/// point moves to the weighted mean of its neighbours' offsets from its local plane;
/// `neighbours` (int, default 8, at least 3). See model/cloud/smoothing.hpp.
///
/// An explicit action: no other task runs it. The edit is one undoable command
/// (make_set_point_cloud_command); attributes other than the positions are kept.

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class SmoothPointCloudTask : public AbstractTask {
public:
    std::string name() const override { return "SmoothPointCloud"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
