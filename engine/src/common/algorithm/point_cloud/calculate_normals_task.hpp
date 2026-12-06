#pragma once

/// @file calculate_normals_task.hpp
/// @brief CalculatePointNormals: estimate and orient the normals of the active point cloud.
///
/// Params: `neighbours` (int, default 12, at least 3) is the neighbourhood of each
/// plane fit; `orient` (bool, default true) makes the normals point out of the
/// surface: towards the aligned camera that contributed each point when the cloud
/// records `source_camera`, otherwise by a consistent walk over the neighbour graph
/// that starts at the highest point facing +Z (the aerial case). See
/// model/cloud/normals.hpp.
///
/// An explicit action: BuildPointCloud's output is unchanged. The edit is one
/// undoable command (make_set_point_normals_command).

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class CalculatePointNormalsTask : public AbstractTask {
public:
    std::string name() const override { return "CalculatePointNormals"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
