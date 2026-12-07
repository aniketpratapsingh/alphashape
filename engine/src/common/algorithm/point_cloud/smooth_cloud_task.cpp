#include "common/algorithm/point_cloud/smooth_cloud_task.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/commands/command.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "model/cloud/smoothing.hpp"

namespace alphashape {

void SmoothPointCloudTask::declare_params(Params& params) const {
    ParamSpec strength{"strength", ParamType::Float, 0.5,
                       "How far each point moves towards its neighbours' weighted mean, 0 "
                       "(unchanged) to 1 (all the way)."};
    strength.minimum = 0.0;
    strength.maximum = 1.0;
    params.declare(strength);
    ParamSpec neighbours{"neighbours", ParamType::Int, std::int64_t{8},
                         "Neighbours of each point that take part in the average (at least 3)."};
    neighbours.minimum = std::int64_t{3};
    neighbours.maximum = std::int64_t{1000};
    params.declare(neighbours);
}

std::vector<Stage> SmoothPointCloudTask::stages() const {
    return {Stage{"smooth", 0}};
}

void SmoothPointCloudTask::apply(Document& document, Params& params, const Progress& progress) {
    const double strength = params.get_float("strength");
    const std::int64_t neighbours = params.get_int("neighbours");
    if (!std::isfinite(strength) || strength < 0.0 || strength > 1.0) {
        throw ValueError("SmoothPointCloud: strength must be within 0..1");
    }
    if (neighbours < 3 || neighbours > 1000) {
        throw ValueError("SmoothPointCloud: neighbours must be within 3..1000");
    }
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("SmoothPointCloud needs an active chunk");
    }
    PointCloud cloud = chunk->point_cloud();
    if (cloud.points.empty()) {
        throw ValueError("SmoothPointCloud: the chunk has no point cloud; "
                         "run BuildPointCloud first");
    }
    progress.update("smooth", 0.0);
    cloud::SmoothOptions options;
    options.strength = strength;
    options.neighbours = static_cast<int>(neighbours);
    const std::size_t moved = cloud::smooth_points(cloud, options);
    std::unique_ptr<AbstractCommand> command =
        make_set_point_cloud_command(chunk->id(), std::move(cloud), "Smooth Point Cloud");
    command->apply(document);
    progress.update("smooth", 1.0);
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "SmoothPointCloud: moved " << moved << " points";
    }
}

}  // namespace alphashape
