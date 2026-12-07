#include "common/algorithm/mesh/colorize_task.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <utility>

#include "base/utils/error.hpp"
#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/algorithm/mask/mask_application.hpp"
#include "common/algorithm/mesh/colorize.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/io/camera_image.hpp"

namespace alphashape {
namespace {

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
    throw ValueError("ColorizeModel: unknown camera '" + text + "'");
}

std::vector<const Camera*> select_cameras(const Chunk& chunk,
                                          const std::vector<std::string>& labels) {
    std::vector<const Camera*> selected;
    if (labels.empty()) {
        for (const Camera& camera : chunk.cameras()) {
            if (camera.enabled) {
                selected.push_back(&camera);
            }
        }
        return selected;
    }
    for (const std::string& text : labels) {
        const Camera& camera = resolve_camera(chunk, text);
        if (!camera.enabled) {
            throw ValueError("ColorizeModel: camera '" + camera.label +
                             "' is disabled and has no pose to colour from");
        }
        if (std::find(selected.begin(), selected.end(), &camera) == selected.end()) {
            selected.push_back(&camera);
        }
    }
    return selected;
}

colorize::VertexColours colours_from_images(const Document& document, const Chunk& chunk,
                                            const Mesh& mesh,
                                            const ColorizeModelOptions& options) {
    const std::vector<const Camera*> cameras = select_cameras(chunk, options.cameras);
    if (cameras.empty()) {
        throw ValueError("ColorizeModel: no enabled cameras to colour from");
    }
    const bool use_masks = options.apply_masks && default_mask_application(chunk.meta()).texture;

    std::vector<colorize::ImageSource> sources;
    sources.reserve(cameras.size());
    for (const Camera* camera : cameras) {
        colorize::ImageSource source;
        source.camera_id = camera->id;
        source.calibration = sensor_pipeline_calibration(effective_sensor(chunk, *camera));
        source.R = camera->pose.block<3, 3>(0, 0);
        source.t = camera->pose.block<3, 1>(0, 3);
        if (use_masks) {
            const Mask* mask = chunk.find_mask(camera->id);
            source.mask = (mask != nullptr && mask->is_valid()) ? mask : nullptr;
        }
        const Document* doc = &document;
        const Chunk* owner = &chunk;
        const Camera* cam = camera;
        source.load = [doc, owner, cam]() { return load_camera_image(*doc, *owner, *cam); };
        sources.push_back(std::move(source));
    }
    return colorize::colorize_from_images(mesh, sources);
}

}  // namespace

std::unique_ptr<AbstractCommand> make_colorize_model_command(const Document& document,
                                                             const Chunk& chunk,
                                                             const ColorizeModelOptions& options) {
    const std::string& source = options.source_data;
    if (source != "images" && source != "point_cloud" && source != "orthomosaic") {
        throw ValueError("ColorizeModel: source_data must be \"images\", \"point_cloud\" or "
                         "\"orthomosaic\", got \"" + source + "\"");
    }
    if (chunk.model().empty()) {
        throw ValueError("ColorizeModel: the chunk has no model; run BuildModel first");
    }
    Mesh coloured = chunk.model();

    colorize::VertexColours result;
    if (source == "images") {
        result = colours_from_images(document, chunk, coloured, options);
    } else if (source == "point_cloud") {
        const PointCloud& cloud = chunk.point_cloud();
        if (cloud.points.empty()) {
            throw ValueError("ColorizeModel: the chunk has no point cloud; run BuildPointCloud");
        }
        result = colorize::colorize_from_point_cloud(coloured, cloud);
    } else {
        const Orthomosaic& ortho = chunk.orthomosaic();
        if (ortho.empty()) {
            throw ValueError("ColorizeModel: the chunk has no orthomosaic; run BuildOrthomosaic");
        }
        // The orthomosaic is laid out in its own CRS; bring the vertices there
        // through the chunk transform instead of reading chunk-local x, y.
        const elevation::SurfaceFrame frame = elevation::for_options(chunk, ortho.crs);
        result = colorize::colorize_from_orthomosaic(coloured, ortho, frame);
    }
    colorize::apply_vertex_colours(coloured, result, options.keep_colors);
    return make_set_model_mesh_command(chunk.id(), std::move(coloured), "Colorize Model");
}

void ColorizeModelTask::declare_params(Params& params) const {
    params.declare({"source_data", ParamType::String, std::string("images"),
                    "Colour source: \"images\", \"point_cloud\" or \"orthomosaic\"."});
    params.declare({"cameras", ParamType::StringList, std::vector<std::string>{},
                    "Labels (or numeric ids) of the cameras to colour from; empty selects every "
                    "enabled camera. Used by the images source."});
    params.declare({"keep_colors", ParamType::Bool, false,
                    "Keep the existing colour of vertices the source cannot reach instead of "
                    "painting them neutral grey."});
    params.declare({"apply_masks", ParamType::Bool, true,
                    "Do not colour a vertex from a pixel its camera's mask excludes (images "
                    "source)."});
}

std::vector<Stage> ColorizeModelTask::stages() const {
    return {Stage{"colorize", 0}};
}

void ColorizeModelTask::apply(Document& document, Params& params, const Progress& progress) {
    ColorizeModelOptions options;
    options.source_data = params.get_string("source_data");
    options.cameras = params.get_string_list("cameras");
    options.keep_colors = params.get_bool("keep_colors");
    options.apply_masks = params.get_bool("apply_masks");

    const Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ColorizeModel needs an active chunk");
    }
    progress.update("colorize", 0.0);
    std::unique_ptr<AbstractCommand> command =
        make_colorize_model_command(document, *chunk, options);
    command->apply(document);
    progress.update("colorize", 1.0);
}

}  // namespace alphashape
