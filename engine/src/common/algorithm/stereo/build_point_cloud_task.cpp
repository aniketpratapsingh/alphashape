// BuildPointCloud: fuse the chunk's depth maps into one dense point cloud.
//
// The adapter between the chunk's data model and stereo::fuse_depth_maps. Every
// depth map whose camera still exists and is enabled is back-projected into
// chunk-local space (using the map's reduced calibration and the camera pose) and
// merged, voxel-decimated, into a single cloud. Full-resolution images are read
// only when point_colors is set; they colour each fused point.
//
// The cloud is built locally, then installed in a NEW point-cloud asset
// (appended and made active), so an error anywhere leaves the chunk untouched and
// an earlier cloud is never overwritten.

#include "common/algorithm/stereo/build_point_cloud_task.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/point_cloud/build_tie_points_task.hpp"
#include "common/algorithm/point_cloud/sampling.hpp"
#include "common/algorithm/stereo/depth_map_reader.hpp"
#include "common/algorithm/stereo/fusion.hpp"
#include "common/core/assets.hpp"
#include "common/core/frame.hpp"
#include "common/io/camera_image.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape {
namespace {

Eigen::Matrix3d pose_R(const Transform& pose) { return pose.block<3, 3>(0, 0); }
Eigen::Vector3d pose_t(const Transform& pose) { return pose.block<3, 1>(0, 3); }

}  // namespace

void BuildPointCloudTask::declare_params(Params& params) const {
    ParamSpec source_data{"source_data", ParamType::String, std::string{"depth_maps"},
                          "What the cloud is built from: \"depth_maps\" fuses the active depth-map "
                          "set (the default); \"tie_points\" exports the triangulated tie points as "
                          "a fast sparse preview cloud (no images or depth maps needed; "
                          "point_colors and min_confidence do not apply)."};
    source_data.choices = {"depth_maps", "tie_points"};
    params.declare(source_data);
    // Defaults follow Metashape's public Python API.
    params.declare({"point_colors", ParamType::Bool, true,
                    "Colour the fused points from the source images."});
    params.declare({"point_confidence", ParamType::Bool, true,
                    "Store a per-point confidence derived from the depth-map support."});
    params.declare({"min_confidence", ParamType::Float, 0.0,
                    "Keep only depth samples whose confidence is at least this value."});
    params.declare({"uniform_sampling", ParamType::Bool, false,
                    "Thin the fused cloud to one point per cell of points_spacing (the point "
                    "nearest the cell centre is kept)."});
    params.declare({"points_spacing", ParamType::Float, 0.0,
                    "Cell edge for uniform_sampling in chunk units. 0 = automatic (the median "
                    "distance to the 6th nearest neighbour)."});
    params.declare({"label", ParamType::String, std::string{},
                    "Label for the new point-cloud asset. Empty selects \"Point Cloud <n>\". "
                    "Each run creates a new asset."});
}

std::vector<Stage> BuildPointCloudTask::stages() const {
    return {Stage{"validate", 0}, Stage{"fuse", 0}, Stage{"finalize", 0}};
}

void BuildPointCloudTask::apply(Document& document, Params& params, const Progress& progress) {
    // -- validate every parameter before touching the chunk ------------------
    const bool point_colors = params.get_bool("point_colors");
    const bool point_confidence = params.get_bool("point_confidence");
    const double min_confidence = params.get_float("min_confidence");
    const bool uniform_sampling = params.get_bool("uniform_sampling");
    const double points_spacing = params.get_float("points_spacing");
    if (!std::isfinite(points_spacing) || points_spacing < 0.0) {
        throw ValueError("BuildPointCloud: points_spacing must be 0 (automatic) or positive");
    }

    const std::string source_data = params.get_string("source_data");
    if (source_data != "depth_maps" && source_data != "tie_points") {
        throw ValueError("BuildPointCloud: source_data must be \"depth_maps\" or \"tie_points\"");
    }

    progress.update("validate", 0.0);
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("BuildPointCloud needs an active chunk");
    }
    if (source_data == "tie_points") {
        PointCloud preview = tie_point_cloud(*chunk, 2);
        if (uniform_sampling) {
            const double spacing =
                points_spacing > 0.0 ? points_spacing : cloud::estimate_spacing(preview);
            if (spacing > 0.0) {
                cloud::uniform_sample(preview, spacing);
            }
        }
        if (!point_confidence) {
            preview.confidence.clear();
        }
        const std::size_t preview_count = preview.points.size();
        PointCloudAsset& preview_asset = chunk->add_point_cloud(params.get_string("label"));
        *preview_asset.data = std::move(preview);
        progress.update("finalize", 1.0);
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "BuildPointCloud: " << preview_count
                                << " points from tie points";
        }
        return;
    }
    // Read through a CONST view: the non-const legacy accessors lazily create an
    // empty asset, which would leave a phantom cloud behind on a failed run.
    const Chunk& source = *chunk;
    // Maps are read through the reader, so a store-backed set fuses one map at a
    // time and an in-memory set is read in place.
    const std::unique_ptr<DepthMapReader> reader = DepthMapReader::for_chunk(source);
    if (reader->maps().empty()) {
        throw ValueError("No depth maps");
    }

    // -- gather fuse inputs; skip maps whose camera is gone or disabled ------
    std::unordered_map<std::int32_t, const Frame*> frame_of;
    for (const auto& frame : chunk->frames()) {
        if (frame->camera_id() >= 0) {
            frame_of.emplace(frame->camera_id(), frame.get());
        }
    }
    std::unordered_map<std::int32_t, const Camera*> camera_by_id;
    for (const Camera& camera : chunk->cameras()) {
        camera_by_id[camera.id] = &camera;
    }

    std::vector<stereo::FusionInput> inputs;
    inputs.reserve(reader->maps().size());
    // Maps with no confidence buffer: never cross-view filtered, so the
    // min_confidence filter has nothing to judge them by. Counted so the task
    // can say so instead of quietly behaving one way or the other.
    std::size_t unfiltered_maps = 0;
    for (const DepthMapInfo& map : reader->maps()) {
        const auto camera_it = camera_by_id.find(map.camera_id);
        if (camera_it == camera_by_id.end()) {
            continue;  // camera no longer exists
        }
        const Camera& camera = *camera_it->second;
        if (!camera.enabled) {
            continue;  // not aligned: its map is stale
        }
        if (camera.sensor_id < 0 ||
            camera.sensor_id >= static_cast<std::int32_t>(chunk->sensors().size())) {
            throw ValueError("BuildPointCloud: camera " + std::to_string(map.camera_id) +
                             " has no sensor");
        }

        stereo::FusionInput input;
        input.reader = reader.get();
        input.camera_id = map.camera_id;
        input.calibration = scaled_calibration(
            sensor_pipeline_calibration(effective_sensor(*chunk, camera)),
            map.downscale);
        input.R = pose_R(camera.pose);
        input.t = pose_t(camera.pose);
        if (!map.has_confidence) {
            ++unfiltered_maps;
        }

        if (point_colors) {
            const auto frame_it = frame_of.find(map.camera_id);
            if (frame_it == frame_of.end()) {
                throw ValueError("BuildPointCloud: camera " + std::to_string(map.camera_id) +
                                 " has no linked frame to colour from");
            }
            // Decoded on demand inside the fusion loop and freed right after
            // use, so only one full-resolution photo per worker is resident
            // instead of every camera's photo for the whole fuse.
            const Document* doc_ptr = &document;
            const Chunk* chunk_ptr = chunk;
            const Camera* camera_ptr = &camera;
            input.image_loader = [doc_ptr, chunk_ptr, camera_ptr]() {
                return load_camera_image(*doc_ptr, *chunk_ptr, *camera_ptr);
            };
        }
        inputs.push_back(std::move(input));
    }
    if (inputs.empty()) {
        throw ValueError("No depth maps");
    }
    // An unfiltered map has no confidence buffer, so min_confidence cannot
    // judge it. Rather than silently drop all of its points (a filter that
    // rejected nothing measured and everything unmeasured), say so and let the
    // fusion treat it as passing.
    if (unfiltered_maps > 0U) {
        log(LogLevel::Warn) << "BuildPointCloud: " << unfiltered_maps << " of "
                            << inputs.size()
                            << " depth map(s) have no confidence (never cross-view filtered); "
                            << (min_confidence > 0.0
                                    ? "they are treated as passing min_confidence"
                                    : "they are fused as usual");
    }
    progress.update("validate", 1.0);

    // -- fuse ----------------------------------------------------------------
    progress.update("fuse", 0.0);
    stereo::FusionOptions options;
    options.colours = point_colors;
    options.min_confidence = static_cast<float>(min_confidence);
    PointCloud cloud = stereo::fuse_depth_maps(inputs, options);
    progress.update("fuse", 1.0);
    if (uniform_sampling && !cloud.points.empty()) {
        const double spacing =
            points_spacing > 0.0 ? points_spacing : cloud::estimate_spacing(cloud);
        if (spacing > 0.0) {
            cloud::uniform_sample(cloud, spacing);
        }
    }

    // -- commit atomically ---------------------------------------------------
    progress.update("finalize", 0.0);
    if (!point_confidence) {
        cloud.confidence.clear();
    }
    const std::size_t point_count = cloud.points.size();
    // A new point-cloud asset per run: the previous cloud is kept.
    PointCloudAsset& asset = chunk->add_point_cloud(params.get_string("label"));
    *asset.data = std::move(cloud);
    progress.update("finalize", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "BuildPointCloud: " << point_count << " points from "
                            << inputs.size() << " depth maps"
                            << (point_colors ? " (coloured)" : "")
                            << (point_confidence ? "" : " (no confidence)") << " -> asset "
                            << asset.id << " '" << asset.label << "'";
    }
}

}  // namespace alphashape
