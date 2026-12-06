#include "common/algorithm/point_cloud/classify_overlap_task.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <utility>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/document.hpp"
#include "model/camera/calibration.hpp"
#include "model/cloud/point_attributes.hpp"

namespace alphashape {
namespace {

/// Border slack and z-buffer cell edge, in pixels.
constexpr double kPixelTolerance = 1.0;
constexpr int kCellEdge = 2;
/// A point is hidden when another point of its cell is nearer by more than this many
/// pixel footprints (per cell pixel) of its own depth: a plane tilted up to about 76
/// degrees from the view direction never hides itself.
constexpr double kOcclusionFootprints = 4.0;
constexpr double kMinDepth = 1e-9;

/// The camera a `cameras` entry names: a label first, else a numeric id.
std::int32_t resolve_camera_id(const Chunk& chunk, const std::string& text) {
    for (const Camera& camera : chunk.cameras()) {
        if (camera.label == text) {
            return camera.id;
        }
    }
    try {
        std::size_t used = 0;
        const long value = std::stol(text, &used);
        if (used == text.size()) {
            for (const Camera& camera : chunk.cameras()) {
                if (camera.id == value) {
                    return camera.id;
                }
            }
        }
    } catch (const std::exception&) {
        // fall through to the error below
    }
    throw ValueError("ClassifyOverlapPoints: no camera '" + text + "'");
}

void pack_calibration(const Calibration& c, double* params) {
    params[0] = c.f;
    params[1] = c.cx;
    params[2] = c.cy;
    params[3] = c.b1;
    params[4] = c.b2;
    params[5] = c.k1;
    params[6] = c.k2;
    params[7] = c.k3;
    params[8] = c.k4;
    params[9] = c.p1;
    params[10] = c.p2;
    params[11] = c.p3;
    params[12] = c.p4;
}

}  // namespace

std::vector<std::uint16_t> count_point_views(const Chunk& chunk,
                                             const std::vector<std::int32_t>& camera_ids,
                                             const Progress& progress) {
    const PointCloud& cloud = chunk.point_cloud();
    const std::size_t n = cloud.points.size();
    std::vector<std::uint16_t> views(n, 0);
    const bool has_source = cloud.source_camera.size() == n;

    std::vector<const Camera*> cameras;
    for (const Camera& camera : chunk.cameras()) {
        if (!camera.enabled || camera.sensor_id < 0 ||
            camera.sensor_id >= static_cast<std::int32_t>(chunk.sensors().size())) {
            continue;
        }
        if (!camera_ids.empty() &&
            std::find(camera_ids.begin(), camera_ids.end(), camera.id) == camera_ids.end()) {
            continue;
        }
        cameras.push_back(&camera);
    }

    std::vector<float> depth(n, 0.0F);
    std::vector<std::int32_t> cell(n, -1);
    std::vector<float> zbuffer;
    progress.update("visibility", 0.0);
    for (std::size_t k = 0; k < cameras.size(); ++k) {
        if (progress.is_cancelled()) {
            throw CancelledError("ClassifyOverlapPoints: cancelled");
        }
        const Camera& camera = *cameras[k];
        const Sensor& sensor = chunk.sensors()[static_cast<std::size_t>(camera.sensor_id)];
        const Calibration& calibration = sensor.calibration;
        const int width = calibration.width > 0 ? calibration.width : sensor.width;
        const int height = calibration.height > 0 ? calibration.height : sensor.height;
        if (width <= 0 || height <= 0 || !(calibration.f > 0.0)) {
            continue;
        }
        double params[kCalibrationParamCount];
        pack_calibration(calibration, params);
        const Eigen::Matrix3d rotation = camera.pose.block<3, 3>(0, 0);
        const Eigen::Vector3d translation = camera.pose.block<3, 1>(0, 3);
        const int cells_x = (width + kCellEdge - 1) / kCellEdge;
        const int cells_y = (height + kCellEdge - 1) / kCellEdge;
        zbuffer.assign(static_cast<std::size_t>(cells_x) * static_cast<std::size_t>(cells_y),
                       std::numeric_limits<float>::infinity());

        // Pass 1: project every point; remember its depth and z-buffer cell.
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
            const std::size_t index = static_cast<std::size_t>(i);
            cell[index] = -1;
            const Eigen::Vector3d cam = rotation * cloud.points[index] + translation;
            if (!(cam.z() > kMinDepth)) {
                continue;
            }
            const double p_cam[3] = {cam.x(), cam.y(), cam.z()};
            double pixel[2] = {0.0, 0.0};
            if (!try_project_point<double>(calibration.type, width, height, params, p_cam,
                                           pixel)) {
                continue;
            }
            if (!(pixel[0] >= -kPixelTolerance) || !(pixel[1] >= -kPixelTolerance) ||
                !(pixel[0] < width + kPixelTolerance) || !(pixel[1] < height + kPixelTolerance)) {
                continue;
            }
            const int cx = std::clamp(static_cast<int>(std::floor(pixel[0])) / kCellEdge, 0,
                                      cells_x - 1);
            const int cy = std::clamp(static_cast<int>(std::floor(pixel[1])) / kCellEdge, 0,
                                      cells_y - 1);
            cell[index] = cy * cells_x + cx;
            depth[index] = static_cast<float>(cam.z());
        }
        // The z-buffer is a minimum over the cell, so it is built serially.
        for (std::size_t i = 0; i < n; ++i) {
            if (cell[i] >= 0) {
                float& slot = zbuffer[static_cast<std::size_t>(cell[i])];
                slot = std::min(slot, depth[i]);
            }
        }
        // Pass 2: a point is seen when nothing clearly nearer shares its cell.
        const double footprint = static_cast<double>(kCellEdge) / calibration.f;
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
            const std::size_t index = static_cast<std::size_t>(i);
            if (has_source && cloud.source_camera[index] == camera.id) {
                ++views[index];  // the contributing camera, no test needed
                continue;
            }
            if (cell[index] < 0) {
                continue;
            }
            const double z = static_cast<double>(depth[index]);
            const double nearest = static_cast<double>(zbuffer[static_cast<std::size_t>(cell[index])]);
            if (z <= nearest + kOcclusionFootprints * footprint * z) {
                ++views[index];
            }
        }
        progress.update("visibility",
                        static_cast<double>(k + 1) / static_cast<double>(cameras.size()));
    }
    return views;
}

void ClassifyOverlapPointsTask::declare_params(Params& params) const {
    params.declare({"cameras", ParamType::StringList, std::vector<std::string>{},
                    "Camera labels (or ids) whose views count. Empty = every enabled camera."});
}

std::vector<Stage> ClassifyOverlapPointsTask::stages() const {
    return {Stage{"visibility", 0}};
}

void ClassifyOverlapPointsTask::apply(Document& document, Params& params,
                                      const Progress& progress) {
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ClassifyOverlapPoints needs an active chunk");
    }
    PointCloud cloud = chunk->point_cloud();
    const std::size_t n = cloud.points.size();
    if (n == 0) {
        throw ValueError(
            "ClassifyOverlapPoints: the chunk has no point cloud; run BuildPointCloud first");
    }
    std::vector<std::int32_t> camera_ids;
    for (const std::string& text : params.get_string_list("cameras")) {
        camera_ids.push_back(resolve_camera_id(*chunk, text));
    }
    const std::vector<std::uint16_t> views = count_point_views(*chunk, camera_ids, progress);

    if (cloud.classes.size() != n) {
        cloud.classes.assign(n, class_index(PointClass::Unclassified));
    }
    std::size_t marked = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (views[i] > 1) {
            cloud.classes[i] = class_index(PointClass::OverlapPoints);
            ++marked;
        }
    }
    std::unique_ptr<AbstractCommand> command = make_set_point_cloud_command(
        chunk->id(), std::move(cloud), "Classify Overlap Points");
    command->apply(document);
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ClassifyOverlapPoints: " << marked << " of " << n
                            << " points seen by more than one camera";
    }
}

}  // namespace alphashape
