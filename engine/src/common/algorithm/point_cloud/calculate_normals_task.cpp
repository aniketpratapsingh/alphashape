#include "common/algorithm/point_cloud/calculate_normals_task.hpp"

#include <cstdint>
#include <memory>
#include <utility>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "common/commands/command.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "model/cloud/normals.hpp"

namespace alphashape {

void CalculatePointNormalsTask::declare_params(Params& params) const {
    ParamSpec neighbours{"neighbours", ParamType::Int, std::int64_t{12},
                         "Points in the neighbourhood of each plane fit (at least 3)."};
    neighbours.minimum = std::int64_t{3};
    neighbours.maximum = std::int64_t{1000};
    params.declare(neighbours);
    params.declare({"orient", ParamType::Bool, true,
                    "Orient the normals outwards: towards the contributing camera when known, "
                    "else consistently with the highest point facing up."});
}

std::vector<Stage> CalculatePointNormalsTask::stages() const {
    return {Stage{"normals", 0}};
}

void CalculatePointNormalsTask::apply(Document& document, Params& params,
                                      const Progress& progress) {
    const std::int64_t neighbours = params.get_int("neighbours");
    if (neighbours < 3 || neighbours > 1000) {
        throw ValueError("CalculatePointNormals: neighbours must be within 3..1000");
    }
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("CalculatePointNormals needs an active chunk");
    }
    PointCloud cloud = chunk->point_cloud();
    if (cloud.points.empty()) {
        throw ValueError("CalculatePointNormals: the chunk has no point cloud; "
                         "run BuildPointCloud first");
    }
    progress.update("normals", 0.0);
    cloud::NormalOptions options;
    options.neighbours = static_cast<int>(neighbours);
    options.orient = params.get_bool("orient");
    if (options.orient && cloud.source_camera.size() == cloud.points.size()) {
        for (const Camera& camera : chunk->cameras()) {
            if (!camera.enabled) {
                continue;
            }
            // pose maps world to camera: the centre is -R^T t.
            const Eigen::Matrix3d rotation = camera.pose.block<3, 3>(0, 0);
            const Eigen::Vector3d translation = camera.pose.block<3, 1>(0, 3);
            options.camera_centres[camera.id] = -rotation.transpose() * translation;
        }
    }
    cloud::calculate_normals(cloud, options);
    std::unique_ptr<AbstractCommand> command = make_set_point_normals_command(
        chunk->id(), std::move(cloud.normals), "Calculate Point Normals");
    command->apply(document);
    progress.update("normals", 1.0);
}

}  // namespace alphashape
