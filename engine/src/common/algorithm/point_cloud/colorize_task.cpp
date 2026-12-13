#include "common/algorithm/point_cloud/colorize_task.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/algorithm/mask/depth_mask.hpp"
#include "common/algorithm/point_cloud/colorize.hpp"
#include "common/commands/command.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/io/camera_image.hpp"

namespace alphashape {
namespace {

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
    throw ValueError("ColorizePointCloud: no camera '" + text + "'");
}

}  // namespace

void ColorizePointCloudTask::declare_params(Params& params) const {
    params.declare({"source_data", ParamType::String, std::string("images"),
                    "Where colours come from: \"images\" (the camera photographs) or "
                    "\"orthomosaic\" (the active orthomosaic, by the points' plane position)."});
    params.declare({"cameras", ParamType::StringList, std::vector<std::string>{},
                    "Labels (or numeric ids) of the cameras to sample; empty selects every "
                    "enabled camera. Used with source_data=\"images\"."});
    params.declare({"apply_masks", ParamType::Bool, true,
                    "Honour the cameras' masks: a masked pixel never supplies a colour. "
                    "Used with source_data=\"images\"."});
    params.declare({"keep_colors", ParamType::Bool, false,
                    "Keep the colours points already have and colour only the others; false "
                    "overwrites every colour a source covers."});
}

std::vector<Stage> ColorizePointCloudTask::stages() const {
    return {Stage{"colorize", 0}};
}

void ColorizePointCloudTask::apply(Document& document, Params& params, const Progress& progress) {
    const std::string source = params.get_string("source_data");
    if (source != "images" && source != "orthomosaic") {
        throw ValueError("ColorizePointCloud: source_data must be \"images\" or \"orthomosaic\"");
    }
    const bool keep_colors = params.get_bool("keep_colors");
    const bool apply_masks = params.get_bool("apply_masks");
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ColorizePointCloud needs an active chunk");
    }
    const Chunk& view = *chunk;
    PointCloud cloud = view.point_cloud();
    if (cloud.points.empty()) {
        throw ValueError("ColorizePointCloud: the chunk has no point cloud; "
                         "run BuildPointCloud first");
    }

    cloud::ColorizeOptions options;
    options.on_progress = [&progress](double fraction) {
        progress.update("colorize", fraction);
    };
    options.cancelled = [&progress]() { return progress.is_cancelled(); };

    cloud::ColorizeResult result;
    if (source == "orthomosaic") {
        const Orthomosaic& ortho = view.orthomosaic();
        if (ortho.empty()) {
            throw ValueError("ColorizePointCloud: the chunk has no orthomosaic; "
                             "run BuildOrthomosaic first");
        }
        // The raster is in the orthomosaic's CRS, not the chunk-local frame: express
        // each point there the way BuildOrthomosaic does. An unreferenced chunk is the
        // identity.
        const elevation::SurfaceFrame frame = elevation::for_options(view, ortho.crs);
        PointCloud planar;
        const PointCloud* sampled = &cloud;
        if (!frame.is_local()) {
            planar.points.reserve(cloud.points.size());
            for (const Eigen::Vector3d& point : cloud.points) {
                planar.points.push_back(frame.to_plane(point));
            }
            sampled = &planar;
        }
        result = cloud::colorize_from_raster(*sampled, ortho.full_raster(), options);
    } else {
        std::vector<const Camera*> selected;
        const std::vector<std::string> labels = params.get_string_list("cameras");
        if (labels.empty()) {
            for (const Camera& camera : view.cameras()) {
                if (camera.enabled) {
                    selected.push_back(&camera);
                }
            }
        } else {
            for (const std::string& text : labels) {
                const Camera& camera = resolve_camera(view, text);
                if (!camera.enabled) {
                    throw ValueError("ColorizePointCloud: camera '" + camera.label +
                                     "' is disabled and has no pose");
                }
                if (std::find(selected.begin(), selected.end(), &camera) == selected.end()) {
                    selected.push_back(&camera);
                }
            }
        }
        if (selected.empty()) {
            throw ValueError("ColorizePointCloud: no enabled cameras to sample from");
        }
        std::vector<cloud::ColorView> views;
        views.reserve(selected.size());
        for (const Camera* camera : selected) {
            cloud::ColorView entry;
            entry.camera_id = camera->id;
            entry.calibration = sensor_pipeline_calibration(effective_sensor(view, *camera));
            entry.R = camera->pose.block<3, 3>(0, 0);
            entry.t = camera->pose.block<3, 1>(0, 3);
            views.push_back(std::move(entry));
        }
        if (apply_masks) {
            options.excluded = [&](std::size_t index) {
                const Mask* camera_mask = view.find_mask(selected[index]->id);
                if (camera_mask == nullptr || !camera_mask->is_valid()) {
                    return std::vector<std::uint8_t>{};
                }
                const Calibration& cal = views[index].calibration;
                std::vector<std::uint8_t> flags =
                    mask::exclusion_flags(*camera_mask, cal.width, cal.height);
                if (!mask::any_excluded(flags)) {
                    flags.clear();
                }
                return flags;
            };
        }
        const Document& const_document = document;
        result = cloud::colorize_from_views(
            cloud, views,
            [&](std::size_t index) {
                return load_camera_image(const_document, view, *selected[index]);
            },
            options);
    }

    const std::size_t n = cloud.points.size();
    std::vector<std::uint8_t> colours = std::move(result.colours);
    const bool had_colours = cloud.colours.size() == n * 3;
    for (std::size_t i = 0; i < n; ++i) {
        const bool covered = result.covered[i] != 0;
        const bool keep_existing = had_colours && (keep_colors || !covered);
        if (keep_existing) {
            std::copy_n(cloud.colours.begin() + static_cast<std::ptrdiff_t>(i * 3), 3,
                        colours.begin() + static_cast<std::ptrdiff_t>(i * 3));
        } else if (!covered) {
            std::fill_n(colours.begin() + static_cast<std::ptrdiff_t>(i * 3), 3, std::uint8_t{128});
        }
    }
    cloud.colours = std::move(colours);
    std::unique_ptr<AbstractCommand> command =
        make_set_point_cloud_command(chunk->id(), std::move(cloud), "Colorize Point Cloud");
    command->apply(document);
    progress.update("colorize", 1.0);
}

}  // namespace alphashape
