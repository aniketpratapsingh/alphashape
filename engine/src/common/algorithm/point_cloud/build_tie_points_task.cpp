#include "common/algorithm/point_cloud/build_tie_points_task.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/stereo/build_depth_maps_task.hpp"
#include "common/algorithm/stereo/build_point_cloud_task.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "model/cloud/point_attributes.hpp"

namespace alphashape {
namespace {

/// Copy the spec called `name` from `from` into `into`, so the composite task shares the
/// exact default, documentation and constraints of the task it forwards to.
void adopt_param(const Params& from, const std::string& name, Params& into) {
    for (const ParamSpec& spec : from.specs()) {
        if (spec.name == name) {
            into.declare(spec);
            return;
        }
    }
    throw Error("BuildPointCloudFromCameras: the forwarded task has no parameter '" + name + "'");
}

const char* const kDepthParams[] = {"downscale", "filter_mode", "max_neighbors", "reuse_depth"};
const char* const kCloudParams[] = {"point_colors",    "point_confidence", "min_confidence",
                                    "uniform_sampling", "points_spacing",   "label"};

void forward_params(const Params& from, Params& into, const char* const* names,
                    std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        into.set(names[i], from.get(names[i]));
    }
}

}  // namespace

PointCloud tie_point_cloud(const Chunk& chunk, std::size_t min_observations) {
    PointCloud cloud;
    const std::uint8_t unclassified = class_index(PointClass::Unclassified);
    for (const Track& track : chunk.tie_points().tracks) {
        if (!track.point.has_value() || track.observations.size() < min_observations) {
            continue;
        }
        const Eigen::Vector3d& p = *track.point;
        if (!std::isfinite(p.x()) || !std::isfinite(p.y()) || !std::isfinite(p.z())) {
            continue;
        }
        cloud.points.push_back(p);
        cloud.confidence.push_back(static_cast<float>(track.observations.size()));
        cloud.classes.push_back(unclassified);
    }
    if (cloud.points.empty()) {
        throw ValueError(
            "the chunk has no triangulated tie points; run MatchPhotos and AlignCameras first");
    }
    return cloud;
}

// --- BuildTiePoints ------------------------------------------------------------

void BuildTiePointsTask::declare_params(Params& params) const {
    ParamSpec min_observations{"min_observations", ParamType::Int, std::int64_t{2},
                               "Skip tracks seen in fewer images than this (at least 2)."};
    min_observations.minimum = std::int64_t{2};
    params.declare(min_observations);
    params.declare({"label", ParamType::String, std::string{},
                    "Label for the new point-cloud asset. Empty selects \"Point Cloud <n>\"."});
}

std::vector<Stage> BuildTiePointsTask::stages() const {
    return {Stage{"export", 0}};
}

void BuildTiePointsTask::apply(Document& document, Params& params, const Progress& progress) {
    const std::int64_t min_observations = params.get_int("min_observations");
    if (min_observations < 2) {
        throw ValueError("BuildTiePoints: min_observations must be at least 2");
    }
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("BuildTiePoints needs an active chunk");
    }
    progress.update("export", 0.0);
    PointCloud cloud = tie_point_cloud(*chunk, static_cast<std::size_t>(min_observations));
    const std::size_t count = cloud.points.size();
    make_add_asset_command(chunk->id(), std::move(cloud), params.get_string("label"))
        ->apply(document);
    progress.update("export", 1.0);
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "BuildTiePoints: " << count << " tie points exported";
    }
}

// --- BuildPointCloudFromCameras -------------------------------------------------

void BuildPointCloudFromCamerasTask::declare_params(Params& params) const {
    Params depth;
    BuildDepthMapsTask{}.declare_params(depth);
    for (const char* name : kDepthParams) {
        adopt_param(depth, name, params);
    }
    Params cloud;
    BuildPointCloudTask{}.declare_params(cloud);
    for (const char* name : kCloudParams) {
        adopt_param(cloud, name, params);
    }
}

std::vector<Stage> BuildPointCloudFromCamerasTask::stages() const {
    return {Stage{"depth", 0}, Stage{"cloud", 0}};
}

void BuildPointCloudFromCamerasTask::apply(Document& document, Params& params,
                                           const Progress& progress) {
    if (document.active_chunk() == nullptr) {
        throw Error("BuildPointCloudFromCameras needs an active chunk");
    }
    BuildDepthMapsTask depth_task;
    Params depth_params;
    depth_task.declare_params(depth_params);
    forward_params(params, depth_params, kDepthParams, sizeof(kDepthParams) / sizeof(kDepthParams[0]));

    BuildPointCloudTask cloud_task;
    Params cloud_params;
    cloud_task.declare_params(cloud_params);
    forward_params(params, cloud_params, kCloudParams, sizeof(kCloudParams) / sizeof(kCloudParams[0]));

    depth_task.apply(document, depth_params, progress);
    cloud_task.apply(document, cloud_params, progress);
}

}  // namespace alphashape
