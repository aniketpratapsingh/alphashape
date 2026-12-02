#include "common/algorithm/calibration/estimate_vignetting_task.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/camera_image.hpp"
#include "image/image.hpp"
#include "model/camera/vignetting.hpp"

namespace alphashape {

void EstimateVignettingTask::declare_params(Params& params) const {
    params.declare({"cameras", ParamType::StringList, std::vector<std::string>{},
                    "Labels of the photos to analyse (at least 3 per sensor); "
                    "empty selects every camera with a linked image."});
    ParamSpec degree{"polynomial_degree", ParamType::Int, std::int64_t{3},
                     "Degree of the radial falloff polynomial: 2 or 3."};
    degree.minimum = std::int64_t{2};
    degree.maximum = std::int64_t{3};
    params.declare(degree);
}

std::vector<Stage> EstimateVignettingTask::stages() const {
    return {Stage{"decode", 0}, Stage{"fit", 0}};
}

void EstimateVignettingTask::apply(Document& document, Params& params,
                                   const Progress& progress) {
    const std::vector<std::string> labels = params.get_string_list("cameras");
    const std::int64_t degree_value = params.get_int("polynomial_degree");
    if (degree_value != 2 && degree_value != 3) {
        throw ValueError("EstimateVignetting: polynomial_degree must be 2 or 3");
    }
    const int degree = static_cast<int>(degree_value);

    const Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("EstimateVignetting needs an active chunk");
    }
    for (const std::string& label : labels) {
        const bool found = std::any_of(
            chunk->cameras().begin(), chunk->cameras().end(),
            [&](const Camera& camera) { return camera.label == label; });
        if (!found) {
            throw ValueError("EstimateVignetting: no camera with label '" + label + "'");
        }
    }
    // Group the selected cameras by the sensor that owns their calibration.
    std::map<std::int32_t, std::vector<const Camera*>> groups;
    std::size_t selected = 0;
    for (const Camera& camera : chunk->cameras()) {
        if (!labels.empty() &&
            std::find(labels.begin(), labels.end(), camera.label) == labels.end()) {
            continue;
        }
        if (camera.sensor_id < 0 ||
            camera.sensor_id >= static_cast<std::int32_t>(chunk->sensors().size())) {
            continue;
        }
        bool has_frame = false;
        for (const auto& frame : chunk->frames()) {
            if (frame != nullptr && frame->camera_id() == camera.id) {
                has_frame = true;
                break;
            }
        }
        if (!has_frame) {
            continue;
        }
        ++selected;
        groups[effective_sensor_id(chunk->sensors(), camera.sensor_id)].push_back(&camera);
    }
    if (selected < 3) {
        throw ValueError("EstimateVignetting: at least 3 cameras are required, got " +
                         std::to_string(selected));
    }
    for (const auto& [sensor_index, cameras] : groups) {
        if (cameras.size() < 3) {
            throw ValueError("EstimateVignetting: sensor " + std::to_string(sensor_index) +
                             " has only " + std::to_string(cameras.size()) +
                             " selected camera(s); at least 3 are required");
        }
    }

    // Decode one image at a time (a 12 MP frame is ~36 MB); each is reduced to
    // a small grid straight away, so memory stays flat in the camera count.
    const std::size_t total = selected;
    std::size_t done = 0;
    std::vector<std::pair<std::int32_t, Vignetting>> fitted;
    for (const auto& [sensor_index, cameras] : groups) {
        std::vector<VignettingGrid> grids;
        grids.reserve(cameras.size());
        for (const Camera* camera : cameras) {
            if (progress.is_cancelled()) {
                throw Error("EstimateVignetting: cancelled");
            }
            const Image image = load_camera_image(document, *chunk, *camera);
            grids.push_back(make_vignetting_grid(image));
            ++done;
            progress.update("decode", static_cast<double>(done) / static_cast<double>(total));
        }
        progress.update("fit", 0.0);
        const Calibration calibration =
            sensor_pipeline_calibration(chunk->sensors()[static_cast<std::size_t>(sensor_index)]);
        VignettingFitReport report;
        Vignetting model = fit_vignetting(grids, calibration, Vignetting::Model::Radial,
                                          degree, &report);
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "EstimateVignetting: sensor " << sensor_index << ", "
                                << report.images << " images, " << report.cells
                                << " cells, rms residual " << report.rms_residual;
        }
        fitted.emplace_back(sensor_index, std::move(model));
    }
    progress.update("fit", 1.0);
    for (auto& [sensor_index, model] : fitted) {
        make_set_sensor_vignetting_command(chunk->id(), sensor_index, std::move(model))
            ->apply(document);
    }
}

}  // namespace alphashape
