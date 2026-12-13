// BuildTexture: bake the model's photographs into a texture page (milestone 8).
//
//   * views    one TexView per ENABLED camera: the full-resolution photograph
//              (decoded once, here), the full-resolution sensor calibration and
//              the world-to-camera pose from Camera::pose. Disabled cameras are
//              skipped: their pose is identity, so they would sample noise.
//   * select   select_face_views() (texture/face_views.hpp) labels every face
//              with the views that see it and picks one best view per face.
//   * bake     bake_texture() (texture/bake.hpp) walks the atlas texels and
//              writes the page.
//
// A UV layout is a precondition, not something this task builds: the mesh must
// carry uv_faces from a previous BuildUV run ("Build UV first").
//
// Commit. The page is a local Image until the last statement of apply(), where
// it becomes page 0 of chunk.model_textures(). Any failure keeps the previous
// page. The mesh is never modified; the bake only reads the uv layout.

#include "common/algorithm/texture/build_texture_task.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "base/io/scratch_dir.hpp"
#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "base/platform/memory.hpp"
#include "common/algorithm/texture/bake.hpp"
#include "common/algorithm/texture/face_views.hpp"
#include "common/algorithm/texture/multispectral.hpp"
#include "common/algorithm/texture/page_layout.hpp"
#include "common/algorithm/texture/texture_types.hpp"
#include "common/algorithm/texture/tiled_bake.hpp"
#include "common/algorithm/texture/transfer.hpp"
#include "common/algorithm/texture/zncc_views.hpp"
#include "common/core/budget_tile_gate.hpp"
#include "common/core/document.hpp"
#include "common/core/out_of_core_policy.hpp"
#include "common/core/frame.hpp"
#include "common/io/camera_image.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/mesh.hpp"
#include "model/raster/band_image.hpp"

namespace alphashape {
namespace {

// -- tuning constants (ours) ------

/// Texture page side in texels; the same [256, 16384] window BuildUV accepts.
/// Default 4096, as in Metashape's public API.
constexpr std::int64_t kTextureSizeMin = 256;
constexpr std::int64_t kTextureSizeMax = 16384;
constexpr std::int64_t kTextureSizeDefault = 4096;

/// Gutter filled outward beyond each chart's border so bilinear filtering at a
/// chart edge does not pull in uncovered texels.
constexpr int kDilationPx = 4;

// -- validated parameter bundle ----------------------------------------------

/// Everything apply() needs, resolved once so the bake helper takes plain values
/// rather than the raw Params.
struct ResolvedOptions {
    texturing::BlendingMode blending = texturing::BlendingMode::Mosaic;
    std::int64_t texture_size = kTextureSizeDefault;
    bool fill_holes = true;
    bool ghosting_filter = true;
    bool remove_ghosts = false;
    double ghost_threshold = 0.25;
    bool out_of_focus_filter = false;
    bool color_correction = true;
    bool calibrate_colors = false;
    double brightness_tolerance = 0.1;
    bool anti_aliasing = false;
    double sharpening = 0.0;
    int dilation_px = kDilationPx;
    bool photoconsistency = false;
    texturing::ZnccOptions zncc;
    texturing::TextureType texture_type = texturing::TextureType::Diffuse;
    std::vector<std::string> texture_bands;
    std::vector<std::string> band_palettes;
    bool use_occlusion_texture = false;
    int occlusion_rays = 32;
    double occlusion_radius = 0.0;
    bool transfer_texture = false;
    std::int64_t source_model = -1;
    bool transfer_uv = false;
    bool use_assigned_images = false;
    std::string out_of_core = "auto";
    int bake_tile = texturing::kDefaultBakeTile;
};

ResolvedOptions resolve_options(const Params& params) {
    ResolvedOptions resolved;
    resolved.blending = texturing::parse_blending_mode(params.get_string("blending_mode"));

    resolved.texture_size = params.get_int("texture_size");
    if (resolved.texture_size < kTextureSizeMin || resolved.texture_size > kTextureSizeMax) {
        throw ValueError("BuildTexture: texture_size must be between " +
                         std::to_string(kTextureSizeMin) + " and " +
                         std::to_string(kTextureSizeMax));
    }
    resolved.fill_holes = params.get_bool("fill_holes");
    resolved.ghosting_filter = params.get_bool("ghosting_filter");
    resolved.remove_ghosts = params.get_bool("remove_ghosts");
    resolved.ghost_threshold = params.get_float("ghost_threshold");
    if (!(resolved.ghost_threshold > 0.0 && resolved.ghost_threshold <= 1.0)) {
        throw ValueError("BuildTexture: ghost_threshold must be in (0, 1]");
    }
    resolved.out_of_focus_filter = params.get_bool("out_of_focus_filter");
    resolved.color_correction = params.get_bool("color_correction");
    resolved.calibrate_colors = params.get_bool("calibrate_colors");
    resolved.brightness_tolerance = params.get_float("brightness_tolerance");
    if (!(resolved.brightness_tolerance > 0.0 && resolved.brightness_tolerance <= 1.0)) {
        throw ValueError("BuildTexture: brightness_tolerance must be in (0, 1]");
    }
    resolved.anti_aliasing = params.get_bool("anti_aliasing");
    resolved.sharpening = params.get_float("sharpening");
    if (!(resolved.sharpening >= 0.0 && resolved.sharpening <= 1.0)) {
        throw ValueError("BuildTexture: sharpening must be between 0 and 1");
    }
    const std::int64_t dilation = params.get_int("dilation_px");
    if (dilation < 0 || dilation > 64) {
        throw ValueError("BuildTexture: dilation_px must be between 0 and 64");
    }
    resolved.dilation_px = static_cast<int>(dilation);
    resolved.photoconsistency = params.get_bool("photoconsistency");
    const std::int64_t window = params.get_int("zncc_window");
    if (window < 2 || window > 16) {
        throw ValueError("BuildTexture: zncc_window must be between 2 and 16");
    }
    resolved.zncc.grid = static_cast<int>(window);
    resolved.zncc.min_zncc = params.get_float("min_zncc");
    if (!(resolved.zncc.min_zncc >= 0.0 && resolved.zncc.min_zncc <= 1.0)) {
        throw ValueError("BuildTexture: min_zncc must be between 0 and 1");
    }
    resolved.texture_type = texturing::parse_texture_type(params.get_string("texture_type"));
    resolved.texture_bands = params.get_string_list("texture_bands");
    resolved.band_palettes = params.get_string_list("band_palettes");
    if (resolved.texture_type == texturing::TextureType::Multispectral) {
        if (resolved.texture_bands.empty()) {
            throw ValueError("BuildTexture: texture_type \"multispectral\" needs texture_bands "
                             "(the band names, in order)");
        }
        if (resolved.texture_bands.size() > static_cast<std::size_t>(
                texturing::kMaxTextureBands)) {
            throw ValueError("BuildTexture: at most " +
                             std::to_string(texturing::kMaxTextureBands) +
                             " texture_bands are supported");
        }
    } else if (!resolved.texture_bands.empty() || !resolved.band_palettes.empty()) {
        throw ValueError("BuildTexture: texture_bands and band_palettes need "
                         "texture_type \"multispectral\"");
    }
    resolved.use_occlusion_texture = params.get_bool("use_occlusion_texture");
    if (resolved.use_occlusion_texture &&
        resolved.texture_type == texturing::TextureType::Multispectral) {
        throw ValueError("BuildTexture: use_occlusion_texture is not supported with "
                         "texture_type \"multispectral\"");
    }
    const std::int64_t rays = params.get_int("occlusion_rays");
    if (rays < 1 || rays > 4096) {
        throw ValueError("BuildTexture: occlusion_rays must be between 1 and 4096");
    }
    resolved.occlusion_rays = static_cast<int>(rays);
    resolved.occlusion_radius = params.get_float("occlusion_radius");
    if (!(resolved.occlusion_radius >= 0.0)) {
        throw ValueError("BuildTexture: occlusion_radius must be >= 0");
    }
    resolved.transfer_texture = params.get_bool("transfer_texture");
    resolved.source_model = params.get_int("source_model");
    resolved.transfer_uv = params.get_bool("transfer_uv");
    resolved.use_assigned_images = params.get_bool("use_assigned_images");
    resolved.out_of_core = params.get_string("out_of_core");
    if (resolved.out_of_core != "auto" && resolved.out_of_core != "off" &&
        resolved.out_of_core != "on") {
        throw ValueError("BuildTexture: out_of_core must be \"auto\", \"off\" or \"on\" (got \"" +
                         resolved.out_of_core + "\")");
    }
    const std::int64_t tile = params.get_int("bake_tile");
    if (tile < 16 || tile > 4096 || tile % 16 != 0) {
        throw ValueError("BuildTexture: bake_tile must be a multiple of 16 between 16 and 4096");
    }
    resolved.bake_tile = static_cast<int>(tile);
    return resolved;
}

/// Bake one non-colour map (normal, occlusion or displacement) for every page of
/// the mesh's layout. Needs no photographs.
TextureMap bake_map(const Mesh& mesh, texturing::TextureType type,
                    const ResolvedOptions& resolved, const Progress& progress) {
    texturing::MapOptions options;
    options.size = static_cast<int>(resolved.texture_size);
    options.dilation_px = resolved.dilation_px;
    options.occlusion_rays = resolved.occlusion_rays;
    options.occlusion_radius = resolved.occlusion_radius;

    TextureMap map;
    map.kind = texturing::to_string(type);
    const int page_total = texturing::map_page_count(mesh);
    if (page_total > 1 && mesh.uv_page.size() != mesh.faces.size()) {
        throw ValueError("BuildTexture: the page table does not match the faces; "
                         "run BuildUV again");
    }
    texturing::DisplacementField field;
    std::unique_ptr<TriangleBvh> bvh;
    if (type == texturing::TextureType::Displacement) {
        field = texturing::displacement_field(mesh);
        map.range_lo = static_cast<float>(field.lo);
        map.range_hi = static_cast<float>(field.hi);
    } else if (type == texturing::TextureType::Occlusion) {
        bvh = std::make_unique<TriangleBvh>(mesh.vertices, mesh.faces);
    }
    for (int page = 0; page < page_total; ++page) {
        switch (type) {
            case texturing::TextureType::Normal:
                map.pages.push_back(texturing::bake_normal_page(mesh, page, options));
                break;
            case texturing::TextureType::Occlusion:
                map.pages.push_back(texturing::bake_occlusion_page(mesh, *bvh, page, options));
                break;
            case texturing::TextureType::Displacement:
                map.pages.push_back(texturing::bake_displacement_page(mesh, field, page, options));
                break;
            case texturing::TextureType::Diffuse:
            case texturing::TextureType::Multispectral:
                // Neither is a geometry-only map; bake_map is never called for
                // them (the colour paths handle them before this point).
                break;
        }
        progress.update("bake", static_cast<double>(page + 1) / static_cast<double>(page_total));
    }
    return map;
}

/// Replace the map of the same kind, or append a new one.
void store_map(std::vector<TextureMap>& maps, TextureMap map) {
    for (TextureMap& existing : maps) {
        if (existing.kind == map.kind) {
            existing = std::move(map);
            return;
        }
    }
    maps.push_back(std::move(map));
}

/// The model asset a texture transfer reads from: the asset with id
/// `source_model`, or (-1) the first other model asset that has texture pages.
const ModelAsset& find_transfer_source(const Chunk& chunk, std::int64_t source_model) {
    if (source_model >= 0) {
        if (source_model == chunk.active_model_id()) {
            throw ValueError("BuildTexture: source_model is the model being textured");
        }
        const ModelAsset* asset =
            find_asset(chunk.models(), static_cast<std::int32_t>(source_model));
        if (asset == nullptr || !asset->data || asset->textures.empty()) {
            throw ValueError("BuildTexture: source_model " + std::to_string(source_model) +
                             " is not a model with a texture");
        }
        return *asset;
    }
    for (const ModelAsset& asset : chunk.models()) {
        if (asset.id != chunk.active_model_id() && asset.data && !asset.textures.empty()) {
            return asset;
        }
    }
    throw ValueError("BuildTexture: transfer_texture needs another model with a texture; "
                     "set source_model");
}

Eigen::Matrix3d pose_R(const Transform& pose) { return pose.block<3, 3>(0, 0); }
Eigen::Vector3d pose_t(const Transform& pose) { return pose.block<3, 1>(0, 3); }

/// One TexView per enabled camera, in camera order. `images` holds the decoded
/// photographs and outlives the views (TexView borrows the pointer), so the two
/// are returned together and the caller keeps both alive through the bake.
struct ViewSet {
    std::vector<Image> images;               ///< parallel to views
    std::vector<texturing::TexView> views;   ///< one per enabled camera
};

/// The enabled cameras that have a linked frame, in camera order. Shared by the
/// ordinary and the multispectral view collection so both see exactly the same
/// cameras.
struct CameraFrame {
    const Camera* camera = nullptr;
};

std::vector<CameraFrame> enabled_camera_frames(const Chunk& chunk) {
    std::unordered_map<std::int32_t, const Frame*> frame_of;
    for (const auto& frame : chunk.frames()) {
        if (frame->camera_id() >= 0) {
            frame_of.emplace(frame->camera_id(), frame.get());
        }
    }

    std::vector<CameraFrame> out;
    for (const Camera& camera : chunk.cameras()) {
        if (!camera.enabled) {
            continue;  // unaligned: identity pose, nothing to sample
        }
        if (camera.sensor_id < 0 ||
            camera.sensor_id >= static_cast<std::int32_t>(chunk.sensors().size())) {
            throw ValueError("BuildTexture: camera " + std::to_string(camera.id) +
                             " has no sensor");
        }
        const auto frame_it = frame_of.find(camera.id);
        if (frame_it == frame_of.end()) {
            throw ValueError("BuildTexture: camera " + std::to_string(camera.id) +
                             " has no linked frame to sample from");
        }
        out.push_back(CameraFrame{&camera});
    }
    return out;
}

ViewSet collect_views(const Document& document, const Chunk& chunk) {
    ViewSet set;
    for (const CameraFrame& entry : enabled_camera_frames(chunk)) {
        const Camera& camera = *entry.camera;
        set.images.push_back(load_camera_image(document, chunk, camera));

        texturing::TexView view;
        view.camera_id = camera.id;
        view.image = nullptr;  // set below, once the vector has stopped growing
        view.calibration =
            sensor_pipeline_calibration(effective_sensor(chunk, camera));
        view.R = pose_R(camera.pose);
        view.t = pose_t(camera.pose);
        set.views.push_back(std::move(view));
    }
    // Resize above may have reallocated, so bind the image pointers last.
    for (std::size_t i = 0; i < set.views.size(); ++i) {
        set.views[i].image = &set.images[i];
    }
    return set;
}

/// One band's views: the same cameras as collect_views, each photograph decoded
/// as the single stored sample `band`. The images are owned here, so the caller
/// can release the whole group after baking it.
std::vector<texturing::BandView> collect_band_views(const Document& document, const Chunk& chunk,
                                                    int band) {
    std::vector<texturing::BandView> views;
    for (const CameraFrame& entry : enabled_camera_frames(chunk)) {
        const Camera& camera = *entry.camera;
        texturing::BandView view;
        view.camera_id = camera.id;
        view.image = load_camera_channel(document, chunk, camera, band);
        view.calibration = sensor_pipeline_calibration(effective_sensor(chunk, camera));
        view.R = pose_R(camera.pose);
        view.t = pose_t(camera.pose);
        views.push_back(std::move(view));
    }
    return views;
}

/// The multispectral bake: one page group per band, reusing the base band's UV
/// layout and view selection. Bands are streamed one group at a time so only one
/// band's photographs are resident; the finished pages are the only thing that
/// accumulates. Commits the whole page list at the end, so a failure leaves the
/// previous texture in place.
void apply_multispectral(Document& document, Chunk& chunk, const Mesh& mesh,
                         const ResolvedOptions& resolved, const Progress& progress) {
    const int band_count = static_cast<int>(resolved.texture_bands.size());
    if (band_count < 1 || band_count > texturing::kMaxTextureBands) {
        throw ValueError("BuildTexture: multispectral needs 1 to " +
                         std::to_string(texturing::kMaxTextureBands) + " bands");
    }
    const int page_count = texturing::mesh_page_count(mesh);
    if (page_count > 1 && mesh.uv_page.size() != mesh.faces.size()) {
        throw ValueError("BuildTexture: the page table does not match the faces; "
                         "run BuildUV again");
    }

    // -- the base band's views and view selection ----------------------------
    // The base band is the first entry of texture_bands. Its views and labels
    // are what every band reuses, so the bands line up texel for texel. The
    // base band's photograph is decoded as stored sample 0 of the multiband
    // source (the whole-image decode rejects a band stack), and the same views
    // are then baked as band 0.
    progress.update("select_views", 0.0);
    const std::vector<CameraFrame> cameras = enabled_camera_frames(chunk);
    if (cameras.empty()) {
        throw ValueError("BuildTexture: no enabled cameras to sample from");
    }
    std::vector<texturing::BandView> base_band = collect_band_views(document, chunk, 0);
    std::vector<texturing::TexView> base_views;
    base_views.reserve(base_band.size());
    for (const texturing::BandView& band_view : base_band) {
        texturing::TexView view;
        view.camera_id = band_view.camera_id;
        view.image = &band_view.image;
        view.calibration = band_view.calibration;
        view.R = band_view.R;
        view.t = band_view.t;
        base_views.push_back(std::move(view));
    }
    texturing::FaceViewOptions view_options;
    texturing::FaceViews face_views =
        resolved.photoconsistency
            ? texturing::select_face_views(
                  mesh, base_views, view_options,
                  texturing::make_zncc_refiner(mesh, base_views, resolved.zncc))
            : texturing::select_face_views(mesh, base_views, view_options);
    if (resolved.use_assigned_images) {
        std::vector<std::pair<std::int32_t, std::string>> camera_labels;
        for (const Camera& camera : chunk.cameras()) {
            camera_labels.emplace_back(camera.id, camera.label);
        }
        const std::vector<texturing::FaceAssignment> assignments =
            texturing::parse_assigned_images(chunk.meta(), mesh.faces.size(), camera_labels);
        if (!assignments.empty()) {
            texturing::apply_assigned_images(face_views, assignments, base_views);
        }
    }
    progress.update("select_views", 1.0);

    // -- memory plan ---------------------------------------------------------
    // One band group is resident at a time: every enabled camera's band plane.
    // Refuse a plan that cannot fit the machine's budget before decoding.
    std::uint64_t pixels = 0;
    for (const CameraFrame& entry : cameras) {
        const Sensor& sensor = effective_sensor(chunk, *entry.camera);
        const std::pair<int, int> size = sensor_pipeline_size(sensor);
        pixels = std::max(pixels, static_cast<std::uint64_t>(std::max(size.first, 0)) *
                                      static_cast<std::uint64_t>(std::max(size.second, 0)));
    }
    const std::uint64_t group_bytes =
        texturing::band_group_bytes(cameras.size(), pixels);
    const std::uint64_t budget = platform::memory_budget_bytes();
    if (budget > 0 && group_bytes > budget) {
        throw ValueError("BuildTexture: one multispectral band group needs " +
                         platform::format_gb(static_cast<double>(group_bytes)) +
                         " but the memory budget is " +
                         platform::format_gb(static_cast<double>(budget)) +
                         "; reduce the band count or the photograph size");
    }

    const std::vector<texturing::BandPalette> palettes =
        texturing::resolve_band_palettes(resolved.band_palettes, band_count);

    texturing::BakeOptions bake_options;
    bake_options.blending = resolved.blending;
    bake_options.fill_holes = resolved.fill_holes;
    bake_options.color_correction = resolved.color_correction;
    bake_options.calibrate_colors = resolved.calibrate_colors;
    bake_options.brightness_tolerance = static_cast<float>(resolved.brightness_tolerance);
    bake_options.dilation_px = resolved.dilation_px;
    bake_options.anti_aliasing = resolved.anti_aliasing;
    bake_options.sharpening = static_cast<float>(resolved.sharpening);
    bake_options.remove_ghosts = resolved.remove_ghosts;
    bake_options.ghost_threshold = static_cast<float>(resolved.ghost_threshold);
    bake_options.out_of_focus_filter = resolved.out_of_focus_filter;

    // -- bake, one band group at a time --------------------------------------
    // `base_views` borrows the base band's images; the move below transfers the
    // vector's buffer, so those addresses stay valid for band 0. The expected
    // view count is captured first so the loop never reads a dangling pointer.
    const std::size_t expected_views = base_views.size();
    base_views.clear();
    progress.update("bake", 0.0);
    std::vector<Image> pages;
    pages.reserve(static_cast<std::size_t>(band_count) * static_cast<std::size_t>(page_count));
    for (int band = 0; band < band_count; ++band) {
        if (progress.is_cancelled()) {
            throw Error("BuildTexture: cancelled");
        }
        // Band 0's views are already decoded for view selection; reuse them.
        std::vector<texturing::BandView> band_views =
            band == 0 ? std::move(base_band) : collect_band_views(document, chunk, band);
        if (band_views.size() != expected_views) {
            throw ValueError("BuildTexture: band " + std::to_string(band) + " has " +
                             std::to_string(band_views.size()) + " views, expected " +
                             std::to_string(expected_views));
        }
        std::vector<Image> band_pages = texturing::bake_band_group(
            mesh, band_views, face_views, page_count, static_cast<int>(resolved.texture_size),
            bake_options, palettes[static_cast<std::size_t>(band)]);
        for (Image& page : band_pages) {
            pages.push_back(std::move(page));
        }
        // Release this band's photographs before the next band decodes its own.
        band_views.clear();
        progress.update("bake", static_cast<double>(band + 1) / static_cast<double>(band_count));
    }
    progress.update("bake", 1.0);

    // -- commit --------------------------------------------------------------
    chunk.drop_model_textures();
    chunk.model_textures() = std::move(pages);
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "BuildTexture: multispectral " << band_count << " bands x "
                            << page_count << " page(s) -> " << band_count * page_count
                            << " pages";
    }
}

}  // namespace

void BuildTextureTask::declare_params(Params& params) const {
    // Names follow Metashape's public Python API; the accepted values and
    // defaults are ours. `color_correction` is our own addition.
    params.declare({"blending_mode", ParamType::String, std::string("mosaic"),
                    "How views combine on a texel: \"mosaic\", \"average\", \"disabled\", "
                    "\"natural\" (multi-band), \"min\" or \"max\"."});
    params.declare({"texture_size", ParamType::Int, kTextureSizeDefault,
                    "Texture page side in pixels."});
    params.declare({"fill_holes", ParamType::Bool, true,
                    "Fill texels no view covers from the surrounding covered texels."});
    params.declare({"ghosting_filter", ParamType::Bool, true,
                    "Accepted for compatibility; it has no effect. Use remove_ghosts to switch "
                    "ghost removal on."});
    params.declare({"remove_ghosts", ParamType::Bool, false,
                    "Drop, at each texel, the views that disagree with the majority of the views "
                    "seeing it (moving objects). Needs three or more views on a texel (ours). "
                    "Off keeps today's output."});
    params.declare({"ghost_threshold", ParamType::Float, 0.25,
                    "Deviation from the multi-view median, as a fraction of full scale, above "
                    "which a view is a ghost at a texel; in (0, 1] (ours)."});
    params.declare({"out_of_focus_filter", ParamType::Bool, false,
                    "Ignore a view where its photograph is out of focus, when another view "
                    "remains for the texel (uses the defocus detector). Off keeps today's "
                    "output."});
    params.declare({"color_correction", ParamType::Bool, true,
                    "Level each view's gain before mixing (ours; not in Metashape's API)."});
    params.declare({"calibrate_colors", ParamType::Bool, false,
                    "Level each view with a per-channel gain AND offset found by RANSAC over "
                    "overlapping views, instead of the gain-only solve; needs color_correction "
                    "(ours). Off keeps the gain-only levelling."});
    params.declare({"brightness_tolerance", ParamType::Float, 0.1,
                    "Inlier band of the calibrate_colors fit as a fraction of the 0..255 range, "
                    "in (0, 1] (ours)."});
    params.declare({"anti_aliasing", ParamType::Bool, false,
                    "Supersample each texel 2x2 where it covers more than one source pixel."});
    params.declare({"sharpening", ParamType::Float, 0.0,
                    "Unsharp-mask strength in [0, 1] applied to the finished page; 0 = off."});
    params.declare({"dilation_px", ParamType::Int, static_cast<std::int64_t>(kDilationPx),
                    "Gutter width in pixels grown outward from each chart."});
    params.declare({"photoconsistency", ParamType::Bool, false,
                    "Choose each face's view by agreement with the other views that see it "
                    "(ZNCC), not by projected area alone (ours). Off keeps the area-only choice."});
    params.declare({"zncc_window", ParamType::Int, std::int64_t{5},
                    "Side of the per-face sample grid used by photoconsistency, 2 to 16 (ours)."});
    params.declare({"texture_type", ParamType::String, std::string("diffuse"),
                    "What to bake: \"diffuse\" (colour from the photographs), \"normal\", "
                    "\"occlusion\" or \"displacement\" (from the geometry; no cameras needed), "
                    "or \"multispectral\" (one page group per spectral band; needs "
                    "texture_bands)."});
    params.declare({"texture_bands", ParamType::StringList, std::vector<std::string>{},
                    "With texture_type \"multispectral\": the band names, in order. One page "
                    "group is baked per entry, up to 8. Empty for every other texture_type."});
    params.declare({"band_palettes", ParamType::StringList, std::vector<std::string>{},
                    "With texture_type \"multispectral\": an optional palette name per band "
                    "(terrain, grey, viridis, spectral, elevation), positionally matched to "
                    "texture_bands. A missing or empty entry leaves that band grey."});
    params.declare({"use_occlusion_texture", ParamType::Bool, false,
                    "With texture_type diffuse, also bake the occlusion map next to the colour "
                    "pages (ours)."});
    params.declare({"occlusion_rays", ParamType::Int, std::int64_t{32},
                    "Hemisphere rays per texel for the occlusion map, 1 to 4096 (ours)."});
    params.declare({"occlusion_radius", ParamType::Float, 0.0,
                    "Occlusion ray length in model units; 0 = 0.05 x the bounding-box diagonal "
                    "(ours)."});
    params.declare({"min_zncc", ParamType::Float, 0.3,
                    "Views whose mean ZNCC is below this are dropped for the face (ours)."});
    params.declare({"transfer_texture", ParamType::Bool, false,
                    "Do not bake from photographs: carry the texture of another model of the "
                    "same surface onto this model's UV layout (the topologies may differ)."});
    params.declare({"source_model", ParamType::Int, std::int64_t{-1},
                    "Model asset id read by transfer_texture; -1 picks the first other model "
                    "with a texture."});
    params.declare({"transfer_uv", ParamType::Bool, false,
                    "With transfer_texture: copy the source model's UV layout and pages as they "
                    "are (needs identical faces) instead of re-baking onto this layout."});
    params.declare({"use_assigned_images", ParamType::Bool, false,
                    "Honour the chunk's \"AssignImage/<faces>\" meta entries: the named camera "
                    "is the only view of those faces."});
    ParamSpec out_of_core{
        "out_of_core", ParamType::String, std::string("auto"),
        "Where a diffuse page is baked. \"off\" bakes whole pages in memory (the previous "
        "behaviour, byte for byte). \"on\" bakes each page tile by tile into an on-disk page "
        "store, so no page-sized buffer is held; the per-texel colour code is the same. "
        "\"auto\" switches on only when one page's in-memory bake would exceed a quarter of "
        "the memory budget. Natural blending needs the whole page: \"on\" refuses it and "
        "\"auto\" stays in memory (ours)."};
    out_of_core.choices = {"auto", "off", "on"};
    params.declare(out_of_core);
    params.declare({"bake_tile", ParamType::Int, static_cast<std::int64_t>(texturing::kDefaultBakeTile),
                    "out_of_core: the side of one bake tile in texels, a multiple of 16 in "
                    "[16, 4096] (ours)."});
}

std::vector<Stage> BuildTextureTask::stages() const {
    return {Stage{"select_views", 0}, Stage{"bake", 0}};
}

void BuildTextureTask::apply(Document& document, Params& params, const Progress& progress) {
    // -- resolve and validate every parameter before touching the chunk ------
    progress.update("select_views", 0.0);
    const ResolvedOptions resolved = resolve_options(params);

    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("BuildTexture needs an active chunk");
    }
    // Read through a CONST view: the non-const accessor would lazily create an
    // empty model on a chunk that has none, so a rejected run would leave one.
    const Chunk& source_chunk = *chunk;
    const Mesh& mesh = source_chunk.model();
    if (mesh.empty()) {
        throw ValueError("BuildTexture: build a model first");
    }
    if (resolved.transfer_texture) {
        if (mesh.uv_faces.empty() && !resolved.transfer_uv) {
            throw ValueError("BuildTexture: the model has no texture coordinates; run BuildUV "
                             "first, or set transfer_uv to take the source layout");
        }
        progress.update("select_views", 1.0);
        progress.update("bake", 0.0);
        const ModelAsset& source = find_transfer_source(source_chunk, resolved.source_model);
        std::vector<Image> pages;
        if (resolved.transfer_uv) {
            // Validates the topology before anything is modified.
            texturing::transfer_uv(chunk->model(), *source.data);
            pages = source.texture_pages();
        } else {
            pages = texturing::transfer_texture_pages(
                mesh, *source.data, source.texture_pages(), static_cast<int>(resolved.texture_size));
        }
        chunk->drop_model_textures();
        chunk->model_textures() = std::move(pages);
        progress.update("bake", 1.0);
        return;
    }
    if (mesh.uv_faces.empty()) {
        throw ValueError("BuildTexture: the model has no texture coordinates; "
                         "run BuildUV first");
    }
    if (resolved.texture_type == texturing::TextureType::Multispectral) {
        apply_multispectral(document, *chunk, mesh, resolved, progress);
        return;
    }
    if (resolved.texture_type != texturing::TextureType::Diffuse) {
        // Geometry-only maps: no views, no colour pass. The colour pages stay as
        // they are.
        progress.update("select_views", 1.0);
        progress.update("bake", 0.0);
        TextureMap map = bake_map(mesh, resolved.texture_type, resolved, progress);
        store_map(chunk->model_texture_maps(), std::move(map));
        progress.update("bake", 1.0);
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "BuildTexture: " << texturing::to_string(resolved.texture_type)
                                << " map, " << texturing::map_page_count(mesh) << " page(s)";
        }
        return;
    }

    std::vector<texturing::FaceAssignment> assignments;
    if (resolved.use_assigned_images) {
        std::vector<std::pair<std::int32_t, std::string>> cameras;
        for (const Camera& camera : source_chunk.cameras()) {
            cameras.emplace_back(camera.id, camera.label);
        }
        assignments =
            texturing::parse_assigned_images(source_chunk.meta(), mesh.faces.size(), cameras);
    }

    ViewSet set = collect_views(document, *chunk);
    if (set.views.empty()) {
        throw ValueError("BuildTexture: no enabled cameras to sample from");
    }

    // -- view selection ------------------------------------------------------
    texturing::FaceViewOptions view_options;  // defaults: downscale 2, cos 0.15, smoothing
    texturing::FaceViews face_views =
        resolved.photoconsistency
            ? texturing::select_face_views(
                  mesh, set.views, view_options,
                  texturing::make_zncc_refiner(mesh, set.views, resolved.zncc))
            : texturing::select_face_views(mesh, set.views, view_options);
    if (!assignments.empty()) {
        texturing::apply_assigned_images(face_views, assignments, set.views);
    }
    progress.update("select_views", 1.0);

    // -- bake ----------------------------------------------------------------
    progress.update("bake", 0.0);
    texturing::BakeOptions bake_options;
    bake_options.blending = resolved.blending;
    bake_options.fill_holes = resolved.fill_holes;
    bake_options.color_correction = resolved.color_correction;
    bake_options.calibrate_colors = resolved.calibrate_colors;
    bake_options.brightness_tolerance = static_cast<float>(resolved.brightness_tolerance);
    bake_options.dilation_px = resolved.dilation_px;
    bake_options.anti_aliasing = resolved.anti_aliasing;
    bake_options.sharpening = static_cast<float>(resolved.sharpening);
    bake_options.remove_ghosts = resolved.remove_ghosts;
    bake_options.ghost_threshold = static_cast<float>(resolved.ghost_threshold);
    bake_options.out_of_focus_filter = resolved.out_of_focus_filter;
    const int page_total = texturing::mesh_page_count(mesh);
    if (page_total > 1 && mesh.uv_page.size() != mesh.faces.size()) {
        throw ValueError("BuildTexture: the page table does not match the faces; "
                         "run BuildUV again");
    }

    // Out-of-core decision. Natural blending is a page-wide blend that cannot be
    // baked tile by tile: "on" refuses it, "auto" keeps it in memory.
    const bool natural = resolved.blending == texturing::BlendingMode::Natural;
    if (resolved.out_of_core == "on" && natural) {
        throw ValueError("BuildTexture: out_of_core=\"on\" does not support natural blending "
                         "(the multi-band blend needs the whole page); use another "
                         "blending_mode or out_of_core=\"off\"");
    }
    bool use_store = false;
    if (resolved.out_of_core == "on") {
        use_store = true;
    } else if (resolved.out_of_core == "auto" && !natural) {
        const std::uint64_t side = static_cast<std::uint64_t>(resolved.texture_size);
        use_store = core::exceeds_quarter_budget(core::texture_bake_working_set_bytes(side),
                                                 core::active_budget().limit());
    }
    if (use_store) {
        std::shared_ptr<ScratchDir> scratch =
            std::make_shared<ScratchDir>(document.path(), "texture-out-of-core");
        texturing::TiledBakeOptions tiled;
        tiled.bake_tile = resolved.bake_tile;
        tiled.cancelled = [&progress]() { return progress.is_cancelled(); };
        std::vector<std::shared_ptr<TexturePageSource>> stores;
        for (int page = 0; page < std::max(page_total, 1); ++page) {
            tiled.on_progress = [&progress, page, page_total](double fraction) {
                const double total = static_cast<double>(std::max(page_total, 1));
                progress.update("bake", (static_cast<double>(page) + fraction) / total);
            };
            const std::string name = "page" + std::to_string(page);
            if (page_total <= 1) {
                stores.push_back(texturing::bake_texture_tiled(
                    mesh, set.views, face_views, static_cast<int>(resolved.texture_size),
                    bake_options, tiled, scratch, name));
            } else {
                Mesh sub;
                sub.vertices = mesh.vertices;
                sub.uvs = mesh.uvs;
                texturing::FaceViews sub_views;
                for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
                    if (mesh.uv_page[f] != page) continue;
                    sub.faces.push_back(mesh.faces[f]);
                    sub.uv_faces.push_back(mesh.uv_faces[f]);
                    sub_views.best.push_back(face_views.best[f]);
                    sub_views.visible.push_back(face_views.visible[f]);
                }
                stores.push_back(texturing::bake_texture_tiled(
                    sub, set.views, sub_views, static_cast<int>(resolved.texture_size),
                    bake_options, tiled, scratch, name));
            }
        }
        progress.update("bake", 1.0);
        std::optional<TextureMap> occlusion_map;
        if (resolved.use_occlusion_texture) {
            occlusion_map = bake_map(mesh, texturing::TextureType::Occlusion, resolved, progress);
        }
        // Commit: placeholders in `textures`, the stores beside them.
        ModelAsset* slot = chunk->active_model_slot();
        if (slot == nullptr) {
            throw Error("BuildTexture: the active model vanished");
        }
        if (stores.size() == 1 && !slot->textures.empty()) {
            slot->page_stores.resize(slot->textures.size());
            slot->textures[0] = Image{};
            slot->page_stores[0] = std::move(stores[0]);
        } else {
            slot->textures.assign(stores.size(), Image{});
            slot->page_stores = std::move(stores);
        }
        if (occlusion_map) {
            store_map(chunk->model_texture_maps(), std::move(*occlusion_map));
        }
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "BuildTexture: " << set.views.size() << " views -> "
                                << resolved.texture_size << "x" << resolved.texture_size << " "
                                << texturing::to_string(resolved.blending) << " page(s), "
                                << "out of core (" << resolved.bake_tile << " px tiles)";
        }
        return;
    }

    std::vector<Image> pages;
    if (page_total <= 1) {
        // Single page: bake the mesh as it is (the only path before multi-page
        // atlases existed, kept unchanged).
        pages.push_back(texturing::bake_texture(mesh, set.views, face_views,
                                                static_cast<int>(resolved.texture_size),
                                                bake_options));
    } else {
        for (int page = 0; page < page_total; ++page) {
            // The page's own sub-mesh and view labels: the faces whose page is
            // `page`, sharing the vertex array and the uv pool. Pages are baked
            // one at a time so only one page image is in flight.
            Mesh sub;
            sub.vertices = mesh.vertices;
            sub.uvs = mesh.uvs;
            texturing::FaceViews sub_views;
            for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
                if (mesh.uv_page[f] != page) continue;
                sub.faces.push_back(mesh.faces[f]);
                sub.uv_faces.push_back(mesh.uv_faces[f]);
                sub_views.best.push_back(face_views.best[f]);
                sub_views.visible.push_back(face_views.visible[f]);
            }
            pages.push_back(texturing::bake_texture(sub, set.views, sub_views,
                                                    static_cast<int>(resolved.texture_size),
                                                    bake_options));
            progress.update("bake", static_cast<double>(page + 1) /
                                        static_cast<double>(page_total));
        }
    }
    progress.update("bake", 1.0);

    // The occlusion map is baked before anything is committed, so a failure in
    // it leaves the previous colour page in place.
    std::optional<TextureMap> occlusion;
    if (resolved.use_occlusion_texture) {
        occlusion = bake_map(mesh, texturing::TextureType::Occlusion, resolved, progress);
    }

    // -- commit --------------------------------------------------------------
    if (pages.size() != 1) {
        // Replaced wholesale: do not compose old disk-backed pages first.
        chunk->drop_model_textures();
    }
    if (pages.size() == 1 && !chunk->model_textures().empty()) {
        chunk->model_textures()[0] = std::move(pages[0]);  // replace, keep the count
    } else {
        chunk->model_textures() = std::move(pages);
    }

    if (occlusion) {
        store_map(chunk->model_texture_maps(), std::move(*occlusion));
    }

    // The declared parameters are recorded into the chunk meta by run_task, so
    // apply() writes nothing here beyond the page itself.

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "BuildTexture: " << set.views.size() << " views -> "
                            << resolved.texture_size << "x" << resolved.texture_size << " "
                            << texturing::to_string(resolved.blending) << " page";
    }
}

void CalibrateColorsTask::declare_params(Params& params) const {
    params.declare({"brightness_tolerance", ParamType::Float, 0.1,
                    "Inlier band of the fit as a fraction of the 0..255 range, in (0, 1] (ours)."});
}

std::vector<Stage> CalibrateColorsTask::stages() const {
    return {Stage{"select_views", 0}, Stage{"calibrate", 0}};
}

void CalibrateColorsTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("select_views", 0.0);
    const double tolerance = params.get_float("brightness_tolerance");
    if (!(tolerance > 0.0 && tolerance <= 1.0)) {
        throw ValueError("CalibrateColors: brightness_tolerance must be in (0, 1]");
    }
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("CalibrateColors needs an active chunk");
    }
    const Chunk& source_chunk = *chunk;
    const Mesh& mesh = source_chunk.model();
    if (mesh.empty()) {
        throw ValueError("CalibrateColors: build a model first");
    }
    ViewSet set = collect_views(document, *chunk);
    if (set.views.empty()) {
        throw ValueError("CalibrateColors: no enabled cameras to sample from");
    }
    texturing::FaceViewOptions view_options;
    const texturing::FaceViews face_views =
        texturing::select_face_views(mesh, set.views, view_options);
    progress.update("select_views", 1.0);

    progress.update("calibrate", 0.0);
    const std::vector<texturing::ViewLevel> levels =
        texturing::estimate_view_levels(mesh, set.views, face_views, tolerance);
    // Commit: one meta entry per enabled camera, "gainR gainG gainB offR offG offB"
    // (offsets in 0..255 units: corrected = gain * value + offset).
    Meta& meta = chunk->meta();
    for (std::size_t v = 0; v < levels.size(); ++v) {
        std::ostringstream text;
        text << std::setprecision(9);
        for (int c = 0; c < 3; ++c) {
            text << levels[v].gain[static_cast<std::size_t>(c)] << ' ';
        }
        for (int c = 0; c < 3; ++c) {
            text << levels[v].offset[static_cast<std::size_t>(c)] << (c < 2 ? " " : "");
        }
        meta.set("CalibrateColors/gain/" + std::to_string(set.views[v].camera_id), text.str());
    }
    progress.update("calibrate", 1.0);
}

}  // namespace alphashape
