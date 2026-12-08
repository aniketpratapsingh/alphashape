// BuildUV: lay the reconstructed mesh out on a texture atlas (milestone 8).
//
// Two stages, both pure geometry on the chunk model:
//
//   * charts   build_charts() (model/mesh/uv_charts.hpp) partitions the mesh's
//              faces into charts of similar normal and flattens each one.
//   * pack     pack_atlas() (model/mesh/atlas_pack.hpp) rotates, scales and
//              places every chart on one square page with a shared uniform
//              scale, then writes mesh.uvs / mesh.uv_faces.
//
// Both run against a COPY of chunk.model(). The finished copy replaces the
// chunk's mesh with a single move, so a validation error, a chart failure or a
// pack failure leaves the chunk exactly as it was.
//
// Several pages (page_count > 1): charts are balanced across the pages by area
// and each page is packed on its own (texture/page_layout.hpp); Mesh::uv_page
// records the page of every face.
//
// Mapping modes (texture/uv_mapping_modes.hpp). "generic" is the default and
// the only mode that existed before: charts, then the packer. "orthophoto",
// "spherical" and "camera" write the UV layout directly onto one page;
// "adaptive_orthophoto" feeds an orthophoto chart plus generic wall charts to
// the same packer, so it also honours page_count.
//
// Clearing textures. A previous BuildTexture page addresses the layout that
// used to be here. Re-running BuildUV invalidates it, so a successful run
// clears chunk.model_textures(). Baking again is a separate BuildTexture call.

#include "common/algorithm/texture/build_uv_task.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/texture/page_layout.hpp"
#include "common/algorithm/texture/uv_mapping_modes.hpp"
#include "common/core/document.hpp"
#include "common/io/camera_image.hpp"
#include "model/mesh/atlas_pack.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/uv_charts.hpp"

namespace alphashape {
namespace {

// -- tuning constants (ours) ------

/// Texture page side in texels: [256, 16384], default 4096 (as in Metashape's
/// public Python API).
constexpr std::int64_t kTextureSizeMin = 256;
constexpr std::int64_t kTextureSizeMax = 16384;
constexpr std::int64_t kTextureSizeDefault = 4096;

/// Gap kept between charts and between a chart and the page border. Four texels
/// absorbs the bilinear bleed of a conventional 8-bit filter kernel.
constexpr int kAtlasPaddingPx = 4;

// -- validated parameter bundle ----------------------------------------------

/// The validated `mapping_mode` choice.
enum class MappingMode { Generic, Orthophoto, AdaptiveOrthophoto, Spherical, Camera };

/// Everything apply() needs, resolved once so the stage helpers take plain
/// values rather than the raw Params.
struct ResolvedOptions {
    MappingMode mapping = MappingMode::Generic;
    std::int64_t page_count = 1;
    std::int64_t texture_size = kTextureSizeDefault;
    std::string camera_label;
};

MappingMode resolve_mapping_mode(const std::string& value) {
    if (value == "generic") {
        return MappingMode::Generic;
    }
    if (value == "orthophoto") {
        return MappingMode::Orthophoto;
    }
    if (value == "adaptive_orthophoto") {
        return MappingMode::AdaptiveOrthophoto;
    }
    if (value == "spherical") {
        return MappingMode::Spherical;
    }
    if (value == "camera") {
        return MappingMode::Camera;
    }
    throw ValueError("BuildUV: mapping_mode must be one of \"generic\", \"orthophoto\", "
                     "\"adaptive_orthophoto\", \"spherical\", \"camera\" (got \"" +
                     value + "\")");
}

ResolvedOptions resolve_options(const Params& params) {
    ResolvedOptions resolved;
    resolved.mapping = resolve_mapping_mode(params.get_string("mapping_mode"));
    resolved.camera_label = params.get_string("camera_label");

    resolved.page_count = params.get_int("page_count");
    if (resolved.page_count < 1) {
        throw ValueError("BuildUV: page_count must be at least 1");
    }
    if (resolved.page_count > texturing::kMaxTexturePages) {
        throw ValueError("BuildUV: page_count must be at most " +
                         std::to_string(texturing::kMaxTexturePages));
    }
    const bool packed = resolved.mapping == MappingMode::Generic ||
                        resolved.mapping == MappingMode::AdaptiveOrthophoto;
    if (!packed && resolved.page_count > 1) {
        throw ValueError("BuildUV: page_count above 1 needs mapping_mode \"generic\" or "
                         "\"adaptive_orthophoto\"");
    }

    resolved.texture_size = params.get_int("texture_size");
    if (resolved.texture_size < kTextureSizeMin || resolved.texture_size > kTextureSizeMax) {
        throw ValueError("BuildUV: texture_size must be between " +
                         std::to_string(kTextureSizeMin) + " and " +
                         std::to_string(kTextureSizeMax));
    }
    return resolved;
}

/// The enabled cameras in chunk order, with the one labelled `label` first
/// (the first enabled camera when `label` is empty).
std::vector<texturing::MappingCamera> collect_mapping_cameras(const Chunk& chunk,
                                                              const std::string& label) {
    std::vector<texturing::MappingCamera> cameras;
    int preferred = -1;
    for (const Camera& camera : chunk.cameras()) {
        if (!camera.enabled) {
            continue;
        }
        if (camera.sensor_id < 0 ||
            camera.sensor_id >= static_cast<std::int32_t>(chunk.sensors().size())) {
            continue;
        }
        texturing::MappingCamera entry;
        entry.id = camera.id;
        entry.calibration = sensor_pipeline_calibration(effective_sensor(chunk, camera));
        entry.R = camera.pose.block<3, 3>(0, 0);
        entry.t = camera.pose.block<3, 1>(0, 3);
        if (preferred < 0 && !label.empty() && camera.label == label) {
            preferred = static_cast<int>(cameras.size());
        }
        cameras.push_back(std::move(entry));
    }
    if (!label.empty() && preferred < 0) {
        throw ValueError("BuildUV: no aligned camera labelled \"" + label + "\"");
    }
    if (cameras.empty()) {
        throw ValueError("BuildUV: camera mapping needs at least one aligned camera");
    }
    if (preferred > 0) {
        std::rotate(cameras.begin(), cameras.begin() + preferred, cameras.begin() + preferred + 1);
    }
    return cameras;
}

/// Split the mesh into charts and pack them onto the page, on `mesh` in place.
PackResult pack_mesh(Mesh& mesh, const ResolvedOptions& resolved, ChartStats* stats) {
    ChartOptions chart_options;  // defaults: 40 degree cone, 50000 faces per chart
    const std::vector<Chart> charts =
        resolved.mapping == MappingMode::AdaptiveOrthophoto
            ? texturing::build_adaptive_charts(mesh, chart_options, stats)
            : build_charts(mesh, chart_options, stats);
    if (charts.empty()) {
        throw Error("BuildUV: build_charts produced no charts");
    }
    PackOptions pack_options;
    pack_options.texture_size = static_cast<int>(resolved.texture_size);
    pack_options.padding_px = kAtlasPaddingPx;
    if (resolved.page_count > 1) {
        return texturing::pack_atlas_pages(mesh, charts, pack_options,
                                           static_cast<int>(resolved.page_count));
    }
    mesh.uv_page.clear();  // a single page needs no per-face page table
    return pack_atlas(mesh, charts, pack_options);
}

}  // namespace

void BuildUVTask::declare_params(Params& params) const {
    // Names follow Metashape's public Python API; the accepted values
    // and defaults are ours.
    params.declare({"mapping_mode", ParamType::String, std::string("generic"),
                    "How the surface is unwrapped: \"generic\" (per-chart flattening), "
                    "\"orthophoto\" (top-down projection), \"adaptive_orthophoto\" "
                    "(top-down for near-horizontal faces, charts for walls), \"spherical\" "
                    "(equirectangular around the model centre) or \"camera\" (projection "
                    "through camera_label)."});
    params.declare({"camera_label", ParamType::String, std::string(),
                    "Camera used by mapping_mode \"camera\"; empty means the first aligned "
                    "camera. Ignored by the other modes."});
    params.declare({"page_count", ParamType::Int, std::int64_t{1},
                    "Number of texture pages, 1 to 100. Charts are spread over the pages by "
                    "area; with 1 no per-face page table is stored."});
    params.declare({"texture_size", ParamType::Int, kTextureSizeDefault,
                    "Texture page side in pixels."});
}

std::vector<Stage> BuildUVTask::stages() const {
    return {Stage{"charts", 0}, Stage{"pack", 0}};
}

void BuildUVTask::apply(Document& document, Params& params, const Progress& progress) {
    // -- resolve and validate every parameter before touching the chunk ------
    progress.update("charts", 0.0);
    const ResolvedOptions resolved = resolve_options(params);

    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("BuildUV needs an active chunk");
    }
    // Read through a CONST view: the non-const accessor would lazily create an
    // empty model on a chunk that has none, so a rejected run would leave one.
    const Chunk& source_chunk = *chunk;
    if (source_chunk.model().empty()) {
        throw ValueError("BuildUV: build a model first");
    }

    // -- charts + pack, on a copy --------------------------------------------
    Mesh mesh = source_chunk.model();
    ChartStats stats;
    PackResult pack;
    switch (resolved.mapping) {
        case MappingMode::Generic:
        case MappingMode::AdaptiveOrthophoto:
            pack = pack_mesh(mesh, resolved, &stats);
            break;
        case MappingMode::Orthophoto:
            texturing::map_orthophoto(mesh, static_cast<int>(resolved.texture_size),
                                      kAtlasPaddingPx);
            break;
        case MappingMode::Spherical:
            texturing::map_spherical(mesh);
            break;
        case MappingMode::Camera:
            texturing::map_camera(
                mesh, collect_mapping_cameras(source_chunk, resolved.camera_label));
            break;
    }
    progress.update("charts", 1.0);
    const std::size_t chart_uvs = mesh.uvs.size();
    const std::size_t chart_faces = mesh.uv_faces.size();
    progress.update("pack", 1.0);

    // -- commit --------------------------------------------------------------
    // The stale page addresses the previous layout; dropping it here means a
    // texture can never be shown or exported against coordinates it no longer
    // matches. Baking is a separate BuildTexture run. (The declared parameters
    // are recorded into the chunk meta by run_task itself.)
    const std::size_t stale_pages = source_chunk.model_textures().size();
    chunk->model() = std::move(mesh);
    chunk->model_textures().clear();
    chunk->model_texture_maps().clear();

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "BuildUV: " << chart_faces << " faces, " << chart_uvs
                            << " uv coordinates, fill " << pack.fill_ratio << ", "
                            << stats.overlap_splits << " overlap splits"
                            << (stale_pages > 0 ? " (cleared stale texture)" : "");
    }
}

}  // namespace alphashape
