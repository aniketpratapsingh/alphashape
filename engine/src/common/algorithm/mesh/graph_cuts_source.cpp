// Graph-cuts input from a chunk -- see graph_cuts_source.hpp.

#include "common/algorithm/mesh/graph_cuts_source.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "common/io/camera_image.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::meshing {

GraphCutsInput graph_cuts_input_from_cloud(const Chunk& chunk, const PointCloud& cloud) {
    GraphCutsInput input;
    input.points = cloud.points;
    input.normals = cloud.normals;

    struct View {
        Eigen::Matrix3d rotation;
        Eigen::Vector3d translation;
        Calibration calibration;
    };
    std::vector<View> views;
    for (const Camera& camera : chunk.cameras()) {
        if (!camera.enabled || camera.sensor_id < 0 ||
            camera.sensor_id >= static_cast<std::int32_t>(chunk.sensors().size())) {
            continue;
        }
        View view;
        view.rotation = camera.pose.block<3, 3>(0, 0);
        view.translation = camera.pose.block<3, 1>(0, 3);
        view.calibration = sensor_pipeline_calibration(effective_sensor(chunk, camera));
        input.camera_centres.push_back(-view.rotation.transpose() * view.translation);
        views.push_back(std::move(view));
    }

    const std::size_t count = input.points.size();
    const bool oriented = input.normals.size() == count;
    input.camera_offsets.reserve(count + 1);
    input.camera_offsets.push_back(0);
    for (std::size_t i = 0; i < count; ++i) {
        const Eigen::Vector3d& p = input.points[i];
        for (std::size_t c = 0; c < views.size(); ++c) {
            if (oriented &&
                input.normals[i].cast<double>().dot(input.camera_centres[c] - p) <= 0.0) {
                continue;
            }
            const Eigen::Vector3d in_camera = views[c].rotation * p + views[c].translation;
            Eigen::Vector2d pixel;
            if (!views[c].calibration.try_project(in_camera, &pixel)) {
                continue;
            }
            if (pixel.x() < 0.0 || pixel.y() < 0.0 ||
                pixel.x() >= static_cast<double>(views[c].calibration.width) ||
                pixel.y() >= static_cast<double>(views[c].calibration.height)) {
                continue;
            }
            input.camera_indices.push_back(static_cast<std::int32_t>(c));
        }
        input.camera_offsets.push_back(input.camera_indices.size());
    }
    return input;
}

}  // namespace alphashape::meshing
