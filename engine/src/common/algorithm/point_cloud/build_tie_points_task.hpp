#pragma once

/// @file build_tie_points_task.hpp
/// @brief BuildTiePoints and BuildPointCloudFromCameras.
///
/// BuildTiePoints turns the chunk's triangulated tie points (`tie_points().tracks[].point`)
/// into a NEW point-cloud asset: one point per triangulated track, class Unclassified,
/// confidence = the number of observations of the track. It is the fast sparse preview
/// of a scene; BuildPointCloud(source_data="tie_points") builds the same cloud.
/// Params: `min_observations` (int >= 2, tracks seen by fewer cameras are skipped) and
/// `label`.
///
/// BuildPointCloudFromCameras runs BuildDepthMaps and then BuildPointCloud under one
/// task, for chunks whose camera poses were imported or aligned. `reuse_depth` (default
/// on) lets maps that are still valid for the current geometry be reused. Every other
/// parameter keeps the name, default and meaning it has in those two tasks. The two steps
/// are not one transaction: when the fusion fails the depth maps built so far remain.

#include <cstddef>
#include <string>
#include <vector>

#include "common/tasks/task.hpp"
#include "model/mesh/point_cloud.hpp"

namespace alphashape {

class Chunk;

/// The cloud of triangulated tracks seen by at least `min_observations` observations.
/// Throws ValueError when no track qualifies.
PointCloud tie_point_cloud(const Chunk& chunk, std::size_t min_observations);

class BuildTiePointsTask : public AbstractTask {
public:
    std::string name() const override { return "BuildTiePoints"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class BuildPointCloudFromCamerasTask : public AbstractTask {
public:
    std::string name() const override { return "BuildPointCloudFromCameras"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
