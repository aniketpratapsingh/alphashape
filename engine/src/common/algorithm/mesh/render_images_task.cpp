#include "common/algorithm/mesh/render_images_task.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <set>
#include <string>
#include <system_error>
#include <vector>

#include "base/utils/error.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/io/camera_image.hpp"
#include "image/image.hpp"
#include "image/io/write_formats.hpp"
#include "model/mesh/render.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

/// The camera a `cameras` entry names: a label first, else a numeric id.
const Camera& resolve_camera(const Chunk& chunk, const std::string& text) {
    for (const Camera& camera : chunk.cameras()) {
        if (camera.label == text) {
            return camera;
        }
    }
    try {
        std::size_t used = 0;
        const long value = std::stol(text, &used);
        if (used == text.size()) {
            for (const Camera& camera : chunk.cameras()) {
                if (camera.id == value) {
                    return camera;
                }
            }
        }
    } catch (const std::exception&) {
        // fall through to the error below
    }
    throw ValueError("RenderImages: no camera '" + text + "'");
}

/// A file-name stem from a camera label: path separators and characters most
/// file systems refuse become '_'.
std::string safe_stem(const std::string& label, std::int32_t id) {
    std::string stem = label;
    for (char& c : stem) {
        if (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' || c == '"' || c == '<' ||
            c == '>' || c == '|') {
            c = '_';
        }
    }
    if (stem.empty() || stem == "." || stem == "..") {
        stem = "camera_" + std::to_string(id);
    }
    return stem;
}

}  // namespace

void RenderImagesTask::declare_params(Params& params) const {
    params.declare({"cameras", ParamType::StringList, std::vector<std::string>{},
                    "Labels (or numeric ids) of the cameras to render from; empty selects "
                    "every enabled camera."});
    params.declare({"path", ParamType::String, std::string{},
                    "Destination directory; created when missing. Required."});
    params.declare({"image_format", ParamType::String, std::string("png"),
                    "Output format: png, tif, jpg, bmp or tga."});
    params.declare({"render_texture", ParamType::Bool, true,
                    "Colour the render from the model's texture (or vertex colours); false "
                    "renders plain shaded geometry."});
    ParamSpec resolution{"resolution", ParamType::Float, 1.0,
                         "Output size relative to the sensor's image size."};
    resolution.minimum = 0.0;
    params.declare(resolution);
}

std::vector<Stage> RenderImagesTask::stages() const {
    return {Stage{"render", 0}};
}

void RenderImagesTask::apply(Document& document, Params& params, const Progress& progress) {
    const std::string destination = params.get_string("path");
    if (destination.empty()) {
        throw ValueError("RenderImages: path is required");
    }
    const std::string format_text = params.get_string("image_format");
    OutputFormat format = OutputFormat::Png;
    if (!parse_output_format(format_text, format)) {
        throw ValueError("RenderImages: " + output_format_error(format_text));
    }
    const double resolution = params.get_float("resolution");
    if (!(resolution > 0.0) || !std::isfinite(resolution)) {
        throw ValueError("RenderImages: resolution must be positive");
    }
    RenderOptions options;
    options.texture = params.get_bool("render_texture");

    const Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("RenderImages needs an active chunk");
    }
    const Mesh& model = chunk->model();
    if (model.empty()) {
        throw ValueError("RenderImages: the chunk has no model; run BuildModel first");
    }

    std::vector<const Camera*> selected;
    const std::vector<std::string> labels = params.get_string_list("cameras");
    if (labels.empty()) {
        for (const Camera& camera : chunk->cameras()) {
            if (camera.enabled) {
                selected.push_back(&camera);
            }
        }
    } else {
        for (const std::string& text : labels) {
            const Camera& camera = resolve_camera(*chunk, text);
            if (!camera.enabled) {
                throw ValueError("RenderImages: camera '" + camera.label +
                                 "' is disabled and has no pose to render from");
            }
            if (std::find(selected.begin(), selected.end(), &camera) == selected.end()) {
                selected.push_back(&camera);
            }
        }
    }
    if (selected.empty()) {
        throw ValueError("RenderImages: no enabled cameras were selected");
    }

    std::error_code ec;
    fs::create_directories(fs::path(destination), ec);
    if (ec) {
        throw ProjectIOError("RenderImages: cannot create '" + destination + "': " + ec.message());
    }

    std::set<std::string> used_stems;
    std::size_t done = 0;
    progress.update("render", 0.0);
    for (const Camera* camera : selected) {
        if (progress.is_cancelled()) {
            throw Error("RenderImages: cancelled");
        }
        const Sensor& sensor = effective_sensor(*chunk, *camera);
        const Calibration calibration =
            scale_calibration(sensor_pipeline_calibration(sensor), resolution);
        const Eigen::Matrix3d R = camera->pose.block<3, 3>(0, 0);
        const Eigen::Vector3d t = camera->pose.block<3, 1>(0, 3);
        const MeshRender render =
            render_mesh_image(model, chunk->model_textures(), calibration, R, t, options);

        const std::string stem = safe_stem(camera->label, camera->id);
        std::string unique = stem;
        for (int n = 2; !used_stems.insert(unique).second; ++n) {
            unique = stem + "_" + std::to_string(n);
        }
        const fs::path target =
            fs::path(destination) / (unique + "." + output_format_extension(format));
        try {
            write_image_file(target.string(), render.image, nullptr, format);
        } catch (...) {
            std::error_code ignore;
            fs::remove(target, ignore);
            throw;
        }
        ++done;
        progress.update("render", static_cast<double>(done) / static_cast<double>(selected.size()));
    }
}

}  // namespace alphashape
