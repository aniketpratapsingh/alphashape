#include "common/algorithm/mesh/refine_task.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/mesh/refine.hpp"
#include "common/algorithm/mesh/refine_view.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/camera_image.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape {
namespace {

/// Longest side, in pixels, of the luminance planes the refinement samples.
constexpr int kMaxViewSide = 2048;

constexpr std::int64_t kNeighbourhoodMax = 32;
constexpr std::int64_t kMinVisibilityMax = 16;

int iterations_for_quality(const std::string& quality) {
    if (quality == "low") {
        return 2;
    }
    if (quality == "medium") {
        return 4;
    }
    if (quality == "high") {
        return 8;
    }
    throw ValueError("RefineModel: quality must be \"low\", \"medium\" or \"high\"");
}

/// One RefineView per enabled camera, decoding the photographs one at a time.
std::vector<RefineView> collect_views(const Document& document, const Chunk& chunk,
                                      const Progress& progress) {
    std::unordered_map<std::int32_t, const Frame*> frame_of;
    for (const auto& frame : chunk.frames()) {
        if (frame->camera_id() >= 0) {
            frame_of.emplace(frame->camera_id(), frame.get());
        }
    }
    std::vector<RefineView> views;
    std::size_t enabled = 0;
    for (const Camera& camera : chunk.cameras()) {
        if (camera.enabled) {
            ++enabled;
        }
    }
    for (const Camera& camera : chunk.cameras()) {
        if (!camera.enabled) {
            continue;  // unaligned: identity pose
        }
        if (camera.sensor_id < 0 ||
            camera.sensor_id >= static_cast<std::int32_t>(chunk.sensors().size())) {
            throw ValueError("RefineModel: camera " + std::to_string(camera.id) +
                             " has no sensor");
        }
        if (frame_of.find(camera.id) == frame_of.end()) {
            throw ValueError("RefineModel: camera " + std::to_string(camera.id) +
                             " has no linked frame to sample from");
        }
        if (progress.is_cancelled()) {
            return {};
        }
        const Image image = load_camera_image(document, chunk, camera);
        const Calibration calibration = sensor_pipeline_calibration(effective_sensor(chunk, camera));
        const Eigen::Matrix3d R = camera.pose.block<3, 3>(0, 0);
        const Eigen::Vector3d t = camera.pose.block<3, 1>(0, 3);
        views.push_back(make_refine_view(image, calibration, R, t, kMaxViewSide, camera.id));
        progress.update("load_views",
                        static_cast<double>(views.size()) / static_cast<double>(enabled));
    }
    return views;
}

}  // namespace

void RefineModelTask::declare_params(Params& params) const {
    ParamSpec quality{"quality", ParamType::String, std::string("medium"),
                      "Refinement effort: \"low\" (2 iterations), \"medium\" (4) or \"high\" (8)."};
    quality.choices = {"low", "medium", "high"};
    params.declare(quality);

    ParamSpec lambda{"lambda", ParamType::Float, 0.5,
                     "Weight of the neighbour-mean smoothing of the vertex shifts, 0 (none) to 1."};
    lambda.minimum = 0.0;
    lambda.maximum = 1.0;
    params.declare(lambda);

    ParamSpec neighbourhood{"neighbourhood", ParamType::Int, std::int64_t{8},
                            "Most photographs compared per vertex."};
    neighbourhood.minimum = std::int64_t{2};
    neighbourhood.maximum = kNeighbourhoodMax;
    params.declare(neighbourhood);

    ParamSpec min_visibility{"min_visibility", ParamType::Int, std::int64_t{2},
                             "Photographs that must see a vertex before it is moved."};
    min_visibility.minimum = std::int64_t{2};
    min_visibility.maximum = kMinVisibilityMax;
    params.declare(min_visibility);
}

std::vector<Stage> RefineModelTask::stages() const {
    return {Stage{"load_views", 0}, Stage{"refine", 0}};
}

void RefineModelTask::apply(Document& document, Params& params, const Progress& progress) {
    RefineOptions options;
    options.iterations = iterations_for_quality(params.get_string("quality"));
    options.lambda = params.get_float("lambda");
    if (!std::isfinite(options.lambda) || options.lambda < 0.0 || options.lambda > 1.0) {
        throw ValueError("RefineModel: lambda must be within 0..1");
    }
    const std::int64_t neighbourhood = params.get_int("neighbourhood");
    if (neighbourhood < 2 || neighbourhood > kNeighbourhoodMax) {
        throw ValueError("RefineModel: neighbourhood must be within 2.." +
                         std::to_string(kNeighbourhoodMax));
    }
    const std::int64_t min_visibility = params.get_int("min_visibility");
    if (min_visibility < 2 || min_visibility > kMinVisibilityMax) {
        throw ValueError("RefineModel: min_visibility must be within 2.." +
                         std::to_string(kMinVisibilityMax));
    }
    options.neighbourhood = static_cast<int>(neighbourhood);
    options.min_visibility = static_cast<int>(min_visibility);

    const Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("RefineModel needs an active chunk");
    }
    if (chunk->model().empty()) {
        throw ValueError("RefineModel: the chunk has no model; run BuildModel first");
    }
    progress.update("load_views", 0.0);
    const std::vector<RefineView> views = collect_views(document, *chunk, progress);
    if (progress.is_cancelled()) {
        return;
    }
    if (views.empty()) {
        throw ValueError("RefineModel: no enabled cameras to refine against");
    }
    if (static_cast<std::int64_t>(views.size()) < min_visibility) {
        throw ValueError("RefineModel: min_visibility exceeds the number of enabled cameras");
    }

    Mesh refined = chunk->model();
    const RefineResult result = refine_mesh(
        refined, views, options, [&](double f) { progress.update("refine", f); },
        [&]() { return progress.is_cancelled(); });
    if (!result.completed) {
        return;  // cancelled: the chunk is untouched
    }
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "RefineModel: " << views.size() << " views, "
                            << options.iterations << " iterations, " << result.moved_vertices
                            << " of " << refined.vertices.size() << " vertices moved";
    }
    make_set_model_mesh_command(chunk->id(), std::move(refined), "Refine Model")->apply(document);
}

}  // namespace alphashape
