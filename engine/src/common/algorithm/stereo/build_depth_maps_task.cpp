// BuildDepthMaps: the dense depth-map stage of the stereo pipeline.
//
// The adapter between the chunk's data model and the stereo:: primitives. For
// every aligned camera that stereo::select_views gives a neighbourhood, the
// camera's luminance image is box-downsampled to the working resolution and its
// reduced calibration derived, stereo::run_patch_match estimates a per-pixel
// depth (distance along the unit bearing) and normals, and
// stereo::filter_depth_map cross-checks the map against its neighbours, leaving
// the retained count as the pixel's confidence and, when repair_holes is on,
// stereo::repair_depth_map refills small holes the filter opened inside an
// otherwise consistent surface.
//
// INCREMENTAL. A camera's search is hours of work at downscale 2, so the run is
// checkpointed in this task's own terms: every finished map stays staged, and a
// cancellation stores the maps finished so far before rethrowing CancelledError.
// Those maps are unfiltered (no cross-view pass has run yet) but complete per
// camera, carry their alignment fingerprint, and are reused by the next run with
// `reuse_depth` — which then filters them properly against the neighbourhood
// that finally exists.
//
// REUSE. `reuse_depth` (default on) skips the PatchMatch search for a camera
// whose existing map matches BOTH the working downscale and the camera's
// current geometry AND neighbourhood: depth_map_fingerprint() over the pose,
// the sensor calibration and the downscale, extended with the neighbour ids,
// their poses and calibrations, the depth range, the reference image file and
// the PatchMatch options. Re-aligning a camera, re-calibrating a sensor or
// changing max_neighbors therefore invalidates every affected map instead of
// silently consuming stale ones. A map with fingerprint 0 (saved by a build
// that did not record one) is never reused.
//
// Progress inside one camera comes from stereo::PatchMatchOptions::on_sweep,
// which the CPU and GPU paths both call after every refinement half-sweep; the
// hook also polls for cancellation, so Cancel takes effect within one sweep
// rather than after the current camera.
//
// Everything else is committed with a single assignment. A finished run appends
// a NEW depth-map asset and makes it active (or completes the "partial" set it
// resumed from), and drops every point cloud (each was fused from maps that are
// no longer active). A CANCELLED run commits depth maps only: point clouds and
// every other product are left untouched. Images are decoded once and cached
// for the task's lifetime, keyed by camera id.

#include "common/algorithm/stereo/build_depth_maps_task.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "base/io/scratch_dir.hpp"
#include "base/platform/memory.hpp"
#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/mask/depth_mask.hpp"
#include "common/algorithm/stereo/depth_filter.hpp"
#include "common/algorithm/stereo/depth_repair.hpp"
#include "common/algorithm/stereo/patch_match_kernels.hpp"
#include "common/algorithm/stereo/depth_map_reader.hpp"
#include "common/algorithm/stereo/patch_match.hpp"
#include "common/algorithm/stereo/patch_match_gpu.hpp"
#include "common/algorithm/stereo/tiled_patch_match.hpp"
#include "common/algorithm/stereo/view_selection.hpp"
#include "common/core/assets.hpp"
#include "common/core/depth_map_store.hpp"
#include "common/core/frame.hpp"
#include "common/core/memory_budget.hpp"
#include "common/core/out_of_core_policy.hpp"
#include "common/tasks/checkpoint.hpp"
#include "common/io/camera_image.hpp"
#include "gpu/gpu.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "image/operators/downsample.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape {
namespace {

// A tile keeps its own neighbour subset only when at least this many neighbours
// can see it; otherwise it uses the camera's whole set.
constexpr std::size_t kMinTileNeighbours = 2;

constexpr int kMaxNeighborsExclusive = 256;

/// Upper bound on repair_max_area. A hole this large at the working resolution
/// is no longer a filter artefact, and the repair pass must not spend its time
/// on one; 1e6 pixels is a quarter of a 2000x2000 map.
constexpr std::int64_t kMaxRepairArea = 1000000;

/// Set metadata marking a depth-map set a CANCELLED run left behind: every map
/// in it is per-camera complete but has not been through the cross-view filter.
/// It is how a later run recognises the set to merge into (further cancels) or
/// to replace (on success) instead of appending yet another set. Persisted with
/// the asset's <meta>, so it survives a save/load.
/// FNV-1a, 64 bit, over the bytes of `text`.
std::uint64_t fnv1a64(const std::string& text) {
    std::uint64_t h = 14695981039346656037ULL;
    for (const char c : text) {
        h ^= static_cast<std::uint8_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

constexpr const char* kPartialStatusKey = "status";
constexpr const char* kPartialStatusValue = "partial";

Eigen::Matrix3d pose_R(const Transform& pose) { return pose.block<3, 3>(0, 0); }
Eigen::Vector3d pose_t(const Transform& pose) { return pose.block<3, 1>(0, 3); }

/// A deterministic per-camera PatchMatch seed: a splitmix64 mix of the camera
/// id, so a run does not depend on thread scheduling.
std::uint64_t seed_for_camera(std::int32_t camera_id) {
    std::uint64_t x = static_cast<std::uint64_t>(static_cast<std::uint32_t>(camera_id));
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/// A camera's luminance image at the working resolution, with the reduced
/// calibration that matches it.
struct LoadedImage {
    FloatImage image;         ///< luminance, downsampled by the task's factor
    Calibration calibration;  ///< scaled_calibration(sensor, downscale)
    /// Exclusion flags at the working resolution (1 = masked) when masks apply
    /// and this camera's mask excludes anything; empty otherwise.
    std::vector<std::uint8_t> masked;
};

std::size_t valid_count(const DepthMap& map) {
    std::size_t n = 0;
    for (const float d : map.depths) {
        if (d > 0.0F) {
            ++n;
        }
    }
    return n;
}

/// Logs which device the dense stage uses, once per task. The GPU is used only
/// when a context exists and the process-wide switch is on; the kernels then
/// fall back per image through gpu::with_fallback.
void log_device_once() {
    static std::atomic<bool> logged{false};
    if (logged.exchange(true)) {
        return;
    }
    if (gpu::available() && gpu::enabled()) {
        const std::string name = gpu::default_context()->info().name;
        log(LogLevel::Info) << "[GPU 1] " << (name.empty() ? std::string("unknown device") : name);
    } else {
        log(LogLevel::Info) << "[CPU] " << (gpu::enabled()
                                                ? gpu::unavailable_reason()
                                                : std::string("GPU layer disabled"));
    }
}

/// ALPHASHAPE_GPU_SELF_CHECK=1: on the first image, also run the CPU and report
/// gpu::compare stats (relative depth) plus the fraction of pixels within 1%.
bool self_check_enabled() {
    static const bool value = [] {
        const char* text = std::getenv("ALPHASHAPE_GPU_SELF_CHECK");
        return text != nullptr && std::string(text) == "1";
    }();
    return value;
}

void log_self_check(const stereo::PatchMatchResult& gpu_result,
                    const stereo::PatchMatchResult& cpu_result) {
    std::vector<float> relative(gpu_result.depth.size(), 0.0F);
    std::size_t both = 0;
    std::size_t within = 0;
    for (std::size_t p = 0; p < relative.size(); ++p) {
        const float dg = gpu_result.depth[p];
        const float dc = cpu_result.depth[p];
        if (!(dg > 0.0F) || !(dc > 0.0F)) {
            continue;
        }
        ++both;
        const double diff = std::abs(static_cast<double>(dg) - static_cast<double>(dc)) /
                            static_cast<double>(dc);
        relative[p] = static_cast<float>(diff);
        if (diff < 0.01) {
            ++within;
        }
    }
    const std::vector<float> costs(gpu_result.cost.begin(), gpu_result.cost.end());
    const std::vector<float> cpu_costs(cpu_result.cost.begin(), cpu_result.cost.end());
    const gpu::GoldReport depth_report = gpu::compare(
        std::vector<float>(gpu_result.depth.begin(), gpu_result.depth.end()),
        std::vector<float>(cpu_result.depth.begin(), cpu_result.depth.end()));
    const gpu::GoldReport cost_report = gpu::compare(costs, cpu_costs);
    const double fraction = both > 0 ? static_cast<double>(within) / static_cast<double>(both) : 0.0;
    log(LogLevel::Info) << "[GPU self-check] depth mean|d| " << depth_report.mean_abs << ", max|d| "
                        << depth_report.max_abs << "; cost mean|d| " << cost_report.mean_abs
                        << "; within 1% of CPU depth: " << 100.0 * fraction << "% of "
                        << both << " pixels valid in both";
}

/// Bytes one finished map occupies in memory: depth (4), normals (12),
/// confidence (4) and the provenance byte. The unit of the storage estimate.
constexpr std::uint64_t kBytesPerMapPixel = core::kBytesPerDepthMapPixel;

/// Tile edge, in depth-map pixels, of an on-disk set whose search is not tiled.
constexpr int kDefaultStoreTile = 512;

/// The largest tile the store can hold (its tile header stores 16-bit sizes).
constexpr std::int64_t kMaxTileSize = 4096;

/// Counts the tiles searched (test hook, see depth_map_tile_count()).
std::atomic<std::uint64_t> g_tile_count{0};

/// Neighbour views searched / dropped per tile (test hook, see
/// depth_map_tile_neighbour_counts()).
std::atomic<std::uint64_t> g_tile_neighbours_searched{0};
std::atomic<std::uint64_t> g_tile_neighbours_pruned{0};

/// A fresh directory for an on-disk depth-map set: under the project's cache
/// directory when the document has one, otherwise under the system scratch
/// parent. Unique per call, so two sets never share tiles.
std::filesystem::path new_store_root(const Document& document) {
    static std::atomic<std::uint64_t> counter{0};
    const std::string project_cache = document.cache_dir();
    const std::filesystem::path parent =
        project_cache.empty() ? system_scratch_parent()
                              : std::filesystem::path(project_cache) / "depth_maps";
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    return parent / ("depth-" + std::to_string(static_cast<long long>(stamp)) + "-" +
                     std::to_string(counter.fetch_add(1)));
}

/// The budget this run answers to: the one the task runner published, else the
/// process-wide one.
core::MemoryBudget& active_budget() {
    core::MemoryBudget* current = core::current_budget();
    return current != nullptr ? *current : core::MemoryBudget::global();
}

/// The tile (tx, ty) of `map` cut for a store whose info is `info`: the map's
/// pixels, with the optional arrays the store expects filled with zeros when the
/// map has none (a freshly searched map has no confidence and no flags).
DepthTile cut_tile(const DepthMap& map, const DepthMapInfo& info, int tx, int ty) {
    const int x0 = tx * info.tile_size;
    const int y0 = ty * info.tile_size;
    const int tw = std::min(info.tile_size, info.width - x0);
    const int th = std::min(info.tile_size, info.height - y0);
    DepthTile tile;
    tile.width = tw;
    tile.height = th;
    const std::size_t pixels = static_cast<std::size_t>(tw) * static_cast<std::size_t>(th);
    tile.depth.resize(pixels);
    if (info.has_normals) {
        tile.normals.assign(pixels * 3U, 0.0F);
    }
    if (info.has_confidence) {
        tile.confidence.assign(pixels, 0.0F);
    }
    if (info.has_flags) {
        tile.flags.assign(pixels, 0U);
    }
    for (int y = 0; y < th; ++y) {
        for (int x = 0; x < tw; ++x) {
            const std::size_t dst = static_cast<std::size_t>(y) * static_cast<std::size_t>(tw) +
                                    static_cast<std::size_t>(x);
            const std::size_t src = static_cast<std::size_t>(y0 + y) *
                                        static_cast<std::size_t>(info.width) +
                                    static_cast<std::size_t>(x0 + x);
            tile.depth[dst] = map.depths[src];
            if (info.has_normals && !map.normals.empty()) {
                for (std::size_t c = 0; c < 3; ++c) {
                    tile.normals[dst * 3U + c] = map.normals[src * 3U + c];
                }
            }
            if (info.has_confidence && !map.confidence.empty()) {
                tile.confidence[dst] = map.confidence[src];
            }
            if (info.has_flags && !map.flags.empty()) {
                tile.flags[dst] = map.flags[src];
            }
        }
    }
    return tile;
}

/// Writes every tile of `map` into `store` (the map's camera must be in it).
void write_map_to_store(DepthMapStore& store, const DepthMap& map) {
    const DepthMapInfo* info = store.info(map.camera_id);
    if (info == nullptr || info->width != map.width || info->height != map.height) {
        throw Error("BuildDepthMaps: depth map does not match its slot in the store");
    }
    for (int ty = 0; ty < info->tile_rows; ++ty) {
        for (int tx = 0; tx < info->tile_cols; ++tx) {
            store.write_tile(map.camera_id, tx, ty, cut_tile(map, *info, tx, ty));
        }
    }
}

/// Copies the tiles of `camera_id` from `from` into `to`, which must describe
/// the camera with the same tile grid and layout.
void copy_map_tiles(const DepthMapStore& from, DepthMapStore& to, std::int32_t camera_id) {
    const DepthMapInfo* info = to.info(camera_id);
    if (info == nullptr) {
        throw Error("BuildDepthMaps: no slot for the map being copied");
    }
    for (int ty = 0; ty < info->tile_rows; ++ty) {
        for (int tx = 0; tx < info->tile_cols; ++tx) {
            DepthTile tile;
            if (from.read_tile(camera_id, tx, ty, tile)) {
                to.write_tile(camera_id, tx, ty, tile);
            }
        }
    }
}

/// Counts PatchMatch searches started by this task (test hook). Deliberately
/// not per-task-instance: the tests drive a task through the registry and need
/// to count across several apply() calls.
std::atomic<std::uint64_t> g_search_count{0};

}  // namespace

std::uint64_t depth_map_search_count() { return g_search_count.load(); }

std::uint64_t depth_map_tile_count() { return g_tile_count.load(); }

void reset_depth_map_tile_count() { g_tile_count.store(0); }

TileNeighbourCounts depth_map_tile_neighbour_counts() {
    return {g_tile_neighbours_searched.load(), g_tile_neighbours_pruned.load()};
}

void reset_depth_map_tile_neighbour_counts() {
    g_tile_neighbours_searched.store(0);
    g_tile_neighbours_pruned.store(0);
}

void reset_depth_map_search_count() { g_search_count.store(0); }

void BuildDepthMapsTask::declare_params(Params& params) const {
    ParamSpec downscale{"downscale", ParamType::Int, std::int64_t{4},
                        "Image downscale factor (power of two). Depth maps are built at the "
                        "reduced resolution."};
    downscale.minimum = std::int64_t{1};
    downscale.power_of_two = true;
    params.declare(downscale);

    // "moderate" is the default because it is measurably better on real aerial
    // blocks at no time cost: against "mild" on the aerial-nadir benchmark,
    // moderate left 21% less hole area, with DSM NMAD 0.653 -> 0.574 m and p95
    // 2.51 -> 2.12 m. "mild" restores the previous behaviour.
    ParamSpec filter_mode{"filter_mode", ParamType::String, std::string{"moderate"},
                          "Depth filter strength: \"disabled\", \"mild\", \"moderate\" (default) "
                          "or \"aggressive\". A stronger mode rejects more weakly supported "
                          "pixels, keeping fewer but more reliable ones."};
    filter_mode.choices = {"disabled", "mild", "moderate", "aggressive"};
    params.declare(filter_mode);

    // 8 is the default because a wider neighbourhood costs search time and buys
    // nothing measurable: against 16 on the aerial-nadir benchmark, the depth
    // stage was 30-40% faster and coverage, hole area and DSM accuracy were equal
    // or slightly better. 16 restores the previous behaviour.
    ParamSpec max_neighbors{"max_neighbors", ParamType::Int, std::int64_t{8},
                            "Maximum number of neighbour cameras per reference (default 8). "
                            "More neighbours cost search time without improving the map on "
                            "typical blocks. Must be in [1, 256)."};
    max_neighbors.minimum = std::int64_t{1};
    max_neighbors.maximum = static_cast<std::int64_t>(kMaxNeighborsExclusive) - 1;
    params.declare(max_neighbors);

    // Large blocks: scoring every camera pair costs more than the squared number of
    // cameras observing each tie point, so above a few hundred cameras the choice of
    // neighbours is narrowed to cameras that are spatially close first.
    ParamSpec spatial_prefilter{
        "spatial_prefilter", ParamType::String, std::string{"auto"},
        "Narrow each reference camera's neighbour candidates to the cameras closest to it "
        "(by distance relative to the capture distance and viewing direction) before "
        "counting shared tie points: \"on\", \"off\", or \"auto\" (default), which turns it "
        "on only above 200 aligned cameras so smaller projects choose neighbours exactly as "
        "before. When on and the search runs in tiles, each tile also drops neighbours that "
        "cannot see it."};
    spatial_prefilter.choices = {"auto", "off", "on"};
    params.declare(spatial_prefilter);

    ParamSpec candidate_pool{"candidate_pool", ParamType::Int, std::int64_t{30},
                             "Spatial candidates kept per reference camera when "
                             "spatial_prefilter is on (default 30). The neighbours are chosen "
                             "among these; keep it above max_neighbors."};
    candidate_pool.minimum = std::int64_t{1};
    candidate_pool.maximum = std::int64_t{1000};
    params.declare(candidate_pool);

    // On by default: a finished map is expensive, and a re-run after a cancel
    // should continue rather than start over. Only a map whose downscale AND
    // alignment fingerprint match is reused, so the default cannot consume a
    // stale map after a re-alignment.
    params.declare({"reuse_depth", ParamType::Bool, true,
                    "Reuse existing depth maps for cameras whose map was built at this "
                    "downscale and against the current camera alignment and calibration. A "
                    "map from before a re-alignment is rebuilt rather than reused."});
    params.declare({"label", ParamType::String, std::string{},
                    "Label for the new depth-map set. Empty selects \"Depth Maps <n>\". Each "
                    "run creates a new set unless replace_active is on."});
    // Off by default: today's behaviour is one new set per run, so "try
    // downscale 4, then rebuild at 2" keeps the first set.
    params.declare({"replace_active", ParamType::Bool, false,
                    "Overwrite the active depth-map set in place (its revision is bumped) "
                    "instead of adding a new set. With no active set a new one is added. "
                    "Other sets are never touched."});

    params.declare({"resume", ParamType::Bool, false,
                    "Make an interrupted run resumable. A progress file in a scratch folder "
                    "named after the project, the task and these settings records every "
                    "finished camera; a cancelled run keeps the folder and the maps it "
                    "finished, and a later run with resume on continues from them (it "
                    "implies reuse_depth). A successful run removes the folder. Off by "
                    "default."});

    // Coarse-to-fine search. Automatic is the default because it is
    // what makes the stage faster: the coarse levels decide the basin at a
    // quarter of the pixels each, and the reference-resolution level only has to
    // refine. 1 restores the pre-pyramid search exactly.
    ParamSpec pyramid_levels{"pyramid_levels", ParamType::Int, std::int64_t{0},
                             "Coarse-to-fine depth-search levels: 0 = automatic (halve until the "
                             "shorter side reaches pyramid_min_size), 1 = a single level at the "
                             "working resolution (no pyramid), N = exactly N levels."};
    pyramid_levels.minimum = std::int64_t{0};
    pyramid_levels.maximum = std::int64_t{8};
    params.declare(pyramid_levels);

    ParamSpec pyramid_min_size{"pyramid_min_size", ParamType::Int, std::int64_t{256},
                               "Shortest side, in pixels, an automatic pyramid stops shrinking "
                               "at. Ignored when pyramid_levels is not 0."};
    pyramid_min_size.minimum = std::int64_t{32};
    pyramid_min_size.maximum = std::int64_t{8192};
    params.declare(pyramid_min_size);

    // Photometric cost. Census is opt-in because it costs one extra
    // transform per view; it is the more robust of the two on real photo sets
    // (exposure / white-balance differences, low texture), which is where depth
    // map holes come from. "zncc" is the original intensity cost.
    ParamSpec cost_type{"cost_type", ParamType::String, std::string{"zncc"},
                        "Photometric cost the depth search minimises: \"zncc\" (intensity "
                        "normalised cross-correlation) or \"census\" (census descriptors "
                        "correlated by the same ZNCC; more robust to lighting differences and "
                        "low texture)."};
    cost_type.choices = {"zncc", "census"};
    params.declare(cost_type);

    // max_cost is on the selected cost's own scale -- intensity (1 - ZNCC) in
    // [0, 2], census (1 - ZNCC) / 2 in [0, 1] -- and its useful value differs
    // between the two costs. -1 means "whatever this cost's default is"
    // (patch_match_default_max_cost()), which is how a run gets a sensible
    // threshold without the caller having to know either scale.
    ParamSpec max_cost{"max_cost", ParamType::Float, -1.0,
                       "Final pixels whose cost at the selected cost_type's own scale is above "
                       "this are left empty (depth -1). The scale is [0, 2] for zncc "
                       "(1 - ZNCC) and [0, 1] for census ((1 - ZNCC) / 2). -1 selects the cost "
                       "type's own default (0.5 for zncc, 0.6 for census)."};
    max_cost.minimum = -1.0;
    max_cost.maximum = 2.0;
    params.declare(max_cost);

    // Post-filter hole repair. Off by default: it synthesises depth the search
    // never measured, so a run opts in explicitly. Only maps REPAIRED this way
    // take the new fingerprint component (see fingerprint_of), so turning it on
    // and off does not invalidate maps built without it.
    params.declare({"repair_holes", ParamType::Bool, false,
                    "After cross-view filtering, refill small holes left inside an otherwise "
                    "consistent surface. A hole is filled only when one plane explains its "
                    "measured boundary, no coherent second surface owns an arc of that "
                    "boundary, and it does not straddle a depth discontinuity; the filled "
                    "pixels are marked with a reduced confidence. Has no effect when "
                    "filter_mode is \"disabled\": without the filter there are no holes to "
                    "repair, only genuine no-data, and inventing depth there would be wrong."});
    ParamSpec repair_max_area{"repair_max_area", ParamType::Int, std::int64_t{2000},
                              "Largest hole, in pixels at the working resolution, that "
                              "repair_holes may fill (default 2000). Larger holes are left "
                              "empty. Ignored (and not validated) when repair_holes is "
                              "false or filter_mode is \"disabled\"."};
    repair_max_area.minimum = std::int64_t{0};
    repair_max_area.maximum = kMaxRepairArea;
    params.declare(repair_max_area);

    // Multi-view cost aggregation (patch_match.hpp): the mean of the best_k
    // smallest per-neighbour costs. 0 keeps the historical ceil(n/2).
    ParamSpec best_k{"best_k", ParamType::Int, std::int64_t{0},
                     "The multi-view cost is the mean of the best_k smallest per-neighbour "
                     "costs. 0 (default) uses ceil(n/2), the historical behaviour; 1 trusts "
                     "the single best neighbour."};
    best_k.minimum = std::int64_t{0};
    best_k.maximum = std::int64_t{255};
    params.declare(best_k);

    // Q2 adaptive min+margin aggregation: after taking the best_k smallest
    // voting costs, average only the entries within cost_margin of the best
    // one. 0 (default) keeps the plain mean of the best_k, bit-identically.
    ParamSpec cost_margin{
        "cost_margin", ParamType::Float, 0.0,
        "After keeping the best_k smallest neighbour costs, average only those within "
        "cost_margin of the smallest one (an adaptive k in [1, best_k]). An occluded "
        "neighbour, whose cost is dragged up, then stops diluting a correct hypothesis. "
        "0 (default) averages all best_k, the previous behaviour. On the selected cost's "
        "interval: intensity (1 - ZNCC) in [0, 2], census in [0, 1]."};
    cost_margin.minimum = 0.0;
    cost_margin.maximum = 2.0;
    params.declare(cost_margin);

    // Flat-window gate. 1/255 is the historical value (one 8-bit level of
    // intensity); lowering it matches windows that were previously skipped.
    ParamSpec min_texture_stddev{
        "min_texture_stddev", ParamType::Float, 1.0 / 255.0,
        "Windows whose intensity standard deviation is below this are not matched, so they "
        "keep no depth. On intensity in [0, 1]; the default 1/255 is roughly one 8-bit level."};
    min_texture_stddev.minimum = 0.0;
    min_texture_stddev.maximum = 1.0;
    params.declare(min_texture_stddev);

    // Masks. On by default: a chunk without masks is unaffected, and one
    // with masks should honour them.
    params.declare({"apply_masks", ParamType::Bool, true,
                    "Honour the cameras' masks: a masked pixel gets no depth (depth -1, cost "
                    "2.0), masked samples are left out of the matching cost (which is "
                    "normalised by the samples that remain) and are never used as support "
                    "by other views. Has no effect on cameras without a mask."});
    params.declare({"filter_mask", ParamType::Bool, false,
                    "Also reject a depth pixel when at least half of the samples that "
                    "supported it fell on masked pixels. Needs apply_masks; with it off this "
                    "has no effect."});

    // Tiled search and storage (large projects). Tiles bound what one search
    // holds; the storage choice bounds what the finished set holds.
    ParamSpec tile_size{"tile_size", ParamType::Int, std::int64_t{512},
                        "Edge, in depth-map pixels, of the tiles a large map is searched in and "
                        "stored in on disk (default 512). A tiled search holds one tile at a time, "
                        "so memory no longer grows with image size, at the cost of searching a "
                        "border around every tile; its result agrees with the untiled search to "
                        "within the search's own noise. A map is searched in tiles when it is "
                        "larger than one and either this value is set explicitly or its whole-map "
                        "working set does not fit its share of the memory budget; otherwise it is "
                        "searched whole in memory (and, on disk, written to the store tile by "
                        "tile). 0 always searches whole maps."};
    tile_size.minimum = std::int64_t{0};
    tile_size.maximum = kMaxTileSize;
    params.declare(tile_size);

    ParamSpec depth_storage{"depth_storage", ParamType::String, std::string{"auto"},
                            "Where the finished depth maps live: \"memory\", \"disk\" (an "
                            "on-disk tile store under the project's scratch area), or \"auto\" "
                            "(default): disk when the set would take more than a quarter of the "
                            "memory limit, memory otherwise. Consumers read either; building a "
                            "model with TV-L1 fusion loads a stored set back into memory."};
    depth_storage.choices = {"auto", "memory", "disk"};
    params.declare(depth_storage);
}

std::vector<Stage> BuildDepthMapsTask::stages() const {
    return {Stage{"initialize", 0}, Stage{"buildDepthMaps", 0}, Stage{"filterDepthMaps", 0},
            Stage{"finalize", 0}};
}

void BuildDepthMapsTask::apply(Document& document, Params& params, const Progress& progress) {
    // Stage wall clocks for the Debug-level timing lines at the end. They only
    // read the clock: nothing they record changes what is computed.
    using Clock = std::chrono::steady_clock;
    const auto apply_started = Clock::now();
    const auto elapsed_ms = [](Clock::time_point from) {
        return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
    };
    double select_ms = 0.0;
    double decode_ms = 0.0;
    double search_ms = 0.0;
    double filter_ms = 0.0;
    double repair_ms = 0.0;
    stereo::PatchMatchPhaseTimes search_times;
    // -- validate every parameter before touching the chunk ------------------
    const std::int64_t downscale_value = params.get_int("downscale");
    const std::string filter_mode_text = params.get_string("filter_mode");
    const std::int64_t max_neighbors = params.get_int("max_neighbors");
    const bool resume = params.get_bool("resume");
    // A resumed run continues from the maps the interrupted run kept, so it always
    // reuses them, whatever reuse_depth says.
    const bool reuse_depth = params.get_bool("reuse_depth") || resume;
    const bool replace_active = params.get_bool("replace_active");
    const std::int64_t pyramid_levels_value = params.get_int("pyramid_levels");
    const std::int64_t pyramid_min_size = params.get_int("pyramid_min_size");
    const std::string cost_type_text = params.get_string("cost_type");
    const double max_cost_value = params.get_float("max_cost");
    const bool repair_holes = params.get_bool("repair_holes");
    const std::int64_t repair_max_area = params.get_int("repair_max_area");
    const std::int64_t best_k_value = params.get_int("best_k");
    const double cost_margin_value = params.get_float("cost_margin");
    const double min_texture_stddev_value = params.get_float("min_texture_stddev");
    const bool apply_masks = params.get_bool("apply_masks");
    const bool filter_mask = params.get_bool("filter_mask");
    const std::int64_t tile_size_value = params.get_int("tile_size");
    const std::string storage_text = params.get_string("depth_storage");
    const std::string prefilter_text = params.get_string("spatial_prefilter");
    const std::int64_t candidate_pool_value = params.get_int("candidate_pool");

    if (tile_size_value < 0 || tile_size_value > kMaxTileSize ||
        (tile_size_value > 0 && tile_size_value < 64)) {
        throw ValueError("tile_size must be 0 or in [64, " + std::to_string(kMaxTileSize) +
                         "]");
    }
    if (storage_text != "auto" && storage_text != "memory" && storage_text != "disk") {
        throw ValueError("depth_storage must be \"auto\", \"memory\" or \"disk\"");
    }
    if (prefilter_text != "auto" && prefilter_text != "on" && prefilter_text != "off") {
        throw ValueError("spatial_prefilter must be \"auto\", \"on\" or \"off\"");
    }
    if (candidate_pool_value < 1 || candidate_pool_value > 1000) {
        throw ValueError("candidate_pool must be in [1, 1000]");
    }
    if (downscale_value <= 0) {
        throw ValueError("Downscale must be positive");
    }
    if (downscale_value > std::int64_t{1} << 20) {
        throw ValueError("Downscale must be a power of two");
    }
    const int downscale = static_cast<int>(downscale_value);
    if ((downscale & (downscale - 1)) != 0) {
        throw ValueError("Downscale must be a power of two");
    }
    if (max_neighbors < 1 || max_neighbors >= kMaxNeighborsExclusive) {
        throw ValueError("max_neighbors must be in [1, 256)");
    }
    // The search's own validation also rejects these, but a task must name a bad
    // parameter before it touches the chunk (and before it looks at 300 photos
    // to decide it cannot use them).
    if (pyramid_levels_value < 0 || pyramid_levels_value > 8) {
        throw ValueError("pyramid_levels must be in [0, 8]");
    }
    if (pyramid_min_size < 32 || pyramid_min_size > 8192) {
        throw ValueError("pyramid_min_size must be in [32, 8192]");
    }
    // The cost type is a closed set; the name is validated here rather than
    // defaulted, so a typo fails before the chunk is touched (and before the
    // CLI writes an unknown value into the project file).
    stereo::CostType cost_type = stereo::CostType::Zncc;
    if (cost_type_text == "census") {
        cost_type = stereo::CostType::Census;
    } else if (cost_type_text != "zncc") {
        throw ValueError("cost_type must be \"zncc\" or \"census\"");
    }
    if (max_cost_value < -1.0 || max_cost_value > 2.0) {
        throw ValueError("max_cost must be in [-1, 2]");
    }
    // Only validate repair_max_area when the pass will actually run. With
    // repair off (or the filter disabled) the value is dead configuration, and
    // rejecting a stored project over a parameter nothing reads would be
    // gratuitous. The parse below resolves the filter mode, so validate after.
    const stereo::FilterMode filter_mode = stereo::parse_filter_mode(filter_mode_text);
    if (repair_holes && filter_mode != stereo::FilterMode::Disabled) {
        // Same range-style message as max_neighbors and best_k. 0 is a real
        // value, not a shorthand: RepairOptions::max_area == 0 makes the pass a
        // no-op (it returns the map unchanged), so "repair on, fill nothing" is
        // expressible. The upper bound keeps the value inside the int the task
        // casts to and refuses a hole too large to be a filter artefact.
        if (repair_max_area < 0 || repair_max_area > kMaxRepairArea) {
            throw ValueError("repair_max_area must be in [0, " +
                             std::to_string(kMaxRepairArea) + "]");
        }
    }
    // -1 means "the cost type's own default", resolved once here so every map of
    // the run (and the log line) uses the same number.
    const double max_cost = max_cost_value < 0.0
                                ? stereo::patch_match_default_max_cost(cost_type)
                                : max_cost_value;
    // best_k is clamped to the neighbour count by the search itself; the upper
    // bound here only catches a caller passing a nonsense count. 0 is the
    // historical ceil(n/2).
    if (best_k_value < 0 || best_k_value > 255) {
        throw ValueError("best_k must be in [0, 255]");
    }
    const int best_k = static_cast<int>(best_k_value);
    // The margin lives on the selected cost's interval. Intensity costs span
    // [0, 2] and census [0, 1]; 2 is the full intensity span, above which the
    // margin is indistinguishable from "keep every vote". NaN fails the check.
    if (!(cost_margin_value >= 0.0 && cost_margin_value <= 2.0)) {
        throw ValueError("cost_margin must be in [0, 2]");
    }
    const double cost_margin = cost_margin_value;
    // The texture gate is an intensity stddev on [0, 1]; the maximum such
    // stddev is 0.5, but 1.0 is the honest bound for a value that silently
    // stops every window from matching.
    if (!(min_texture_stddev_value >= 0.0) || min_texture_stddev_value > 1.0) {
        throw ValueError("min_texture_stddev must be in [0, 1]");
    }
    const double min_texture_stddev = min_texture_stddev_value;

    // -- validate the chunk --------------------------------------------------
    progress.update("initialize", 0.0);
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("BuildDepthMaps needs an active chunk");
    }

    std::size_t aligned = 0;
    for (const Camera& camera : chunk->cameras()) {
        if (camera.enabled) {
            ++aligned;
        }
    }
    if (aligned < 2) {
        throw ValueError("BuildDepthMaps: align cameras first");
    }
    const bool have_points =
        std::any_of(chunk->tie_points().tracks.begin(), chunk->tie_points().tracks.end(),
                    [](const Track& track) { return track.point.has_value(); });
    if (!have_points) {
        throw ValueError("BuildDepthMaps: align cameras first");
    }

    // Frame lookup by camera id (first frame wins, as elsewhere in the pipeline)
    // and a sensor lookup, so a camera can be turned into (image, calibration).
    std::unordered_map<std::int32_t, const Frame*> frame_of;
    for (const auto& frame : chunk->frames()) {
        if (frame->camera_id() >= 0) {
            frame_of.emplace(frame->camera_id(), frame.get());
        }
    }

    // -- neighbourhoods and reference-camera centres -------------------------
    stereo::ViewSelectionOptions selection;
    selection.max_neighbors = static_cast<int>(max_neighbors);
    selection.candidate_pool = static_cast<int>(candidate_pool_value);
    selection.spatial_prefilter = prefilter_text == "on"    ? stereo::SpatialPrefilter::On
                                  : prefilter_text == "off" ? stereo::SpatialPrefilter::Off
                                                            : stereo::SpatialPrefilter::Auto;
    // The per-tile neighbour refinement below belongs to the same large-project
    // mode: it runs only when the narrowed selection does.
    const bool prefilter_active = stereo::spatial_prefilter_active(*chunk, selection);
    const auto select_started = Clock::now();
    std::vector<stereo::ViewNeighbourhood> neighbourhoods = stereo::select_views(*chunk, selection);
    select_ms = elapsed_ms(select_started);
    if (neighbourhoods.empty()) {
        throw ValueError("BuildDepthMaps: no camera has usable neighbour views");
    }

    std::unordered_map<std::int32_t, const Camera*> camera_by_id;
    for (const Camera& camera : chunk->cameras()) {
        camera_by_id[camera.id] = &camera;
    }

    // The neighbourhood of every camera, for the fingerprint AND for the reuse
    // test that reads it. select_views above already produced it in camera
    // order; index by id so a map can be fingerprinted where it is stamped.
    std::unordered_map<std::int32_t, const stereo::ViewNeighbourhood*> hood_of;
    for (const stereo::ViewNeighbourhood& hood : neighbourhoods) {
        hood_of[hood.camera_id] = &hood;
    }

    // The size a camera's depth map has at the working resolution, from the
    // sensor alone (no image is decoded), and whether its search runs in tiles.
    const auto working_size = [&](std::int32_t camera_id) -> std::pair<int, int> {
        const auto it = camera_by_id.find(camera_id);
        if (it == camera_by_id.end()) {
            return {0, 0};
        }
        const Sensor* sensor = find_effective_sensor(*chunk, *it->second);
        if (sensor == nullptr) {
            return {0, 0};
        }
        const std::pair<int, int> size = sensor_pipeline_size(*sensor);
        return {size.first / downscale, size.second / downscale};
    };

    // The PatchMatch options every map of this run is searched with. Fixed here
    // rather than inline so the fingerprint stamps exactly what ran.
    const int kWindowRadius = stereo::PatchMatchOptions{}.window_radius;
    const int kWindowStep = stereo::PatchMatchOptions{}.window_step;
    const int kIterations = stereo::PatchMatchOptions{}.iterations;
    const int kPyramidLevels = static_cast<int>(pyramid_levels_value);
    const int kPyramidMinSize = static_cast<int>(pyramid_min_size);

    // Storage. The finished set is estimated at 21 bytes per pixel (depth,
    // normals, confidence, provenance); when that would take more than a quarter
    // of the memory limit (and the limit is enforced at all) the maps are written
    // to an on-disk store as they are found. "memory" and "disk" force the choice.
    std::uint64_t estimated_bytes = 0;
    for (const stereo::ViewNeighbourhood& hood : neighbourhoods) {
        const std::pair<int, int> size = working_size(hood.camera_id);
        estimated_bytes += static_cast<std::uint64_t>(std::max(size.first, 0)) *
                           static_cast<std::uint64_t>(std::max(size.second, 0)) *
                           kBytesPerMapPixel;
    }
    const std::uint64_t memory_limit = active_budget().limit();
    const bool use_disk =
        storage_text == "disk" ||
        (storage_text == "auto" && core::exceeds_quarter_budget(estimated_bytes, memory_limit));

    // BuildDepthMaps searches one camera at a time, so one search owns the whole
    // budget; divide the budget by the camera concurrency if that ever changes.
    constexpr std::uint64_t kConcurrentSearches = 1;

    // The number of pyramid levels a search at this size runs, from the same
    // plan the search itself uses. The working-set estimate needs it because a
    // multi-level search also holds the warm-start hypotheses.
    const auto search_pyramid_levels = [&](int width, int height) {
        stereo::PatchMatchOptions estimate_options;
        estimate_options.pyramid_levels = kPyramidLevels;
        estimate_options.pyramid_min_size = kPyramidMinSize;
        estimate_options.iterations = kIterations;
        estimate_options.window_radius = kWindowRadius;
        return static_cast<int>(
            stereo::patch_match_iteration_plan(width, height, estimate_options).size());
    };

    // A search is tiled when the map is larger than one tile, it is a frame
    // camera, and either `tile_size` was set explicitly or the whole-map working
    // set (reference + neighbour images and the search's hypothesis buffers) does
    // not fit this search's share of the memory budget. Storage alone no longer
    // forces tiling: a map whose whole search fits is searched whole and, on the
    // disk path, written to the store tile by tile.
    const int tile_px = static_cast<int>(tile_size_value);
    const bool tile_size_explicit = params.is_set("tile_size");
    const auto tiled_search = [&](std::int32_t camera_id) {
        if (tile_px <= 0) {
            return false;
        }
        const std::pair<int, int> size = working_size(camera_id);
        if (size.first <= tile_px && size.second <= tile_px) {
            return false;
        }
        const Sensor* sensor = find_effective_sensor(*chunk, *camera_by_id.at(camera_id));
        if (sensor == nullptr ||
            sensor_pipeline_calibration(*sensor).type != CameraType::Frame) {
            return false;
        }
        if (tile_size_explicit) {
            return true;
        }
        const auto hood_it = hood_of.find(camera_id);
        const int neighbour_count =
            hood_it == hood_of.end() ? 0 : static_cast<int>(hood_it->second->neighbours.size());
        const int levels = search_pyramid_levels(size.first, size.second);
        const std::uint64_t working_set = core::depth_search_working_set_bytes(
            size.first, size.second, neighbour_count, kWindowRadius, kWindowStep, levels,
            cost_type == stereo::CostType::Census);
        return !core::fits_budget_share(working_set, memory_limit, kConcurrentSearches);
    };
    const int store_tile = tile_px > 0 ? tile_px : kDefaultStoreTile;
    // Keeps a replaced store alive until this run is over: the reuse reader may
    // read from it until the new set is committed.
    const std::shared_ptr<const DepthMapStore> previous_store = chunk->depth_map_store();

    // The geometry AND neighbourhood a depth map for this camera at this
    // downscale must have been built from to be reusable. Computed once per
    // camera for the reuse test and stamped on every map this run produces.
    //
    // It deliberately covers the WHOLE neighbourhood: moving a neighbour
    // changes this camera's map (the search compares against that neighbour's
    // pixels), so a re-alignment must invalidate every map that had the moved
    // camera as a neighbour, not just the moved camera's own map.
    const auto fingerprint_of = [&](std::int32_t camera_id) -> std::uint64_t {
        const Camera& camera = *camera_by_id.at(camera_id);
        if (camera.sensor_id < 0 ||
            camera.sensor_id >= static_cast<std::int32_t>(chunk->sensors().size())) {
            return 0;  // no sensor: nothing can be reused, and the mismatch is caught in load()
        }
        DepthMapFingerprintContext context;
        context.max_neighbors = static_cast<int>(max_neighbors);
        context.window_radius = kWindowRadius;
        context.window_step = kWindowStep;
        context.iterations = kIterations;
        context.seed = seed_for_camera(camera_id);
        // The number of levels this camera's search runs at, resolved from the
        // request and the working image size -- the same plan the search itself
        // uses. A pyramid run and a flat run are different maps, so the level
        // count is part of the map's identity; a single-level run folds nothing
        // (see depth_map_fingerprint), so a project built before the pyramid
        // existed still matches it. The working resolution is what the search
        // sees, so the sensor size is divided by the same downscale the task
        // loads at.
        context.pyramid_levels = [&] {
            stereo::PatchMatchOptions pyramid_options;
            pyramid_options.pyramid_levels = kPyramidLevels;
            pyramid_options.pyramid_min_size = kPyramidMinSize;
            pyramid_options.iterations = kIterations;
            pyramid_options.window_radius = kWindowRadius;
            const std::int32_t sensor_id = camera.sensor_id;
            if (sensor_id < 0 ||
                sensor_id >= static_cast<std::int32_t>(chunk->sensors().size())) {
                return 1;
            }
            const Sensor& sensor = effective_sensor(*chunk, camera);
            const std::pair<int, int> size = sensor_pipeline_size(sensor);
            const int width = size.first / downscale;
            const int height = size.second / downscale;
            if (width <= 0 || height <= 0) {
                return 1;
            }
            return static_cast<int>(
                stereo::patch_match_iteration_plan(width, height, pyramid_options).size());
        }();
        // The cost changes the map as much as the geometry does: the same inputs
        // searched with a different cost find different planes.
        context.cost_type = static_cast<int>(cost_type);
        // And the cut changes which of those planes survive into the map, so the
        // EFFECTIVE threshold (the resolved default included) is folded too.
        context.max_cost = max_cost;
        context.best_k = best_k;
        context.cost_margin = cost_margin;
        context.min_texture_stddev = min_texture_stddev;
        const auto hood_it = hood_of.find(camera_id);
        if (hood_it != hood_of.end()) {
            const stereo::ViewNeighbourhood& hood = *hood_it->second;
            context.depth_min = hood.depth_min;
            context.depth_max = hood.depth_max;
            context.neighbour_ids = hood.neighbours;
            context.neighbour_poses.reserve(hood.neighbours.size());
            context.neighbour_calibrations.reserve(hood.neighbours.size());
            for (const std::int32_t id : hood.neighbours) {
                const auto nb = camera_by_id.find(id);
                if (nb == camera_by_id.end()) {
                    continue;
                }
                context.neighbour_poses.push_back(nb->second->pose);
                const std::int32_t sensor_id = nb->second->sensor_id;
                // A neighbour with no sensor is a broken chunk; the same
                // condition is caught in load(). Hash a default calibration so
                // the fingerprint stays a function of the model, not of a throw.
                context.neighbour_calibrations.push_back(
                    sensor_id >= 0 &&
                            sensor_id < static_cast<std::int32_t>(chunk->sensors().size())
                        ? sensor_pipeline_calibration(
                              effective_sensor(*chunk, *nb->second))
                        : Calibration{});
            }
        }
        // The reference image, resolved the way load() will resolve it. Absent
        // frames are caught in load(); an unresolvable path hashes as empty.
        const auto frame_it = frame_of.find(camera_id);
        if (frame_it != frame_of.end()) {
            const std::filesystem::path path = resolve_frame_path(document, frame_it->second->path());
            context.image_path = path.string();
            // Size and mtime are a cheap, portable proxy for "the pixels are the
            // same file". Failing to stat is not an error: the map is still a
            // function of the path, and 0/0 hashes consistently.
            std::error_code ec;
            const auto size = std::filesystem::file_size(path, ec);
            if (!ec) {
                context.image_size = static_cast<std::uint64_t>(size);
            }
            ec.clear();
            const auto mtime = std::filesystem::last_write_time(path, ec);
            if (!ec) {
                context.image_mtime = static_cast<std::int64_t>(mtime.time_since_epoch().count());
            }
        }
        // Hole repair changes the final depths, so a repaired map is a different
        // map from an unrepaired one. Folded ONLY when repair_holes is on: a map
        // built before the feature existed hashed neither value, so it keeps
        // matching a repair-off run exactly and existing maps stay reusable.
        // The EFFECTIVE sensor owns the calibration the search actually uses,
        // so fold that one (a slave's stored copy may be stale).
        std::uint64_t fingerprint = depth_map_fingerprint(
            camera, effective_sensor(*chunk, camera), downscale, &context);
        // The fold follows what the pass actually DOES: with the filter disabled
        // it never runs, so the map is the unrepaired one and must keep the
        // historic fingerprint (and stay reusable).
        if (repair_holes && filter_mode != stereo::FilterMode::Disabled) {
            // A string marker, not a bare 1: no unrepaired fingerprint folds a
            // string here, so enabling repair can never collide with a map built
            // while it was off.
            fingerprint = depth_map_fingerprint_fold_string(fingerprint, "repair_holes");
            fingerprint = depth_map_fingerprint_fold_int(fingerprint, repair_max_area);
        }
        // Masks change the map exactly when they are applied and one of
        // the cameras involved has a mask, so the fold is conditional: an
        // unmasked project, and a run with apply_masks off, keep the historic
        // fingerprint and stay reusable.
        if (apply_masks) {
            std::vector<std::int32_t> ids;
            ids.push_back(camera_id);
            const auto hood = hood_of.find(camera_id);
            if (hood != hood_of.end()) {
                std::vector<std::int32_t> sorted = hood->second->neighbours;
                std::sort(sorted.begin(), sorted.end());
                ids.insert(ids.end(), sorted.begin(), sorted.end());
            }
            bool any = false;
            for (const std::int32_t id : ids) {
                const Mask* id_mask = chunk->find_mask(id);
                const std::uint64_t hash = id_mask != nullptr ? mask::content_hash(*id_mask) : 0;
                if (hash != 0) {
                    if (!any) {
                        fingerprint = depth_map_fingerprint_fold_string(fingerprint, "masks");
                        any = true;
                    }
                    fingerprint = depth_map_fingerprint_fold_int(fingerprint, id);
                    fingerprint = depth_map_fingerprint_fold_int(
                        fingerprint, static_cast<std::int64_t>(hash));
                }
            }
            if (any && filter_mask) {
                fingerprint = depth_map_fingerprint_fold_string(fingerprint, "filter_mask");
            }
        }
        // A tiled search finds the same surface to within the search's noise but
        // not the same bits, so a map it produced is a different map. Folded only
        // for a camera that is actually tiled, so every map a whole-map search
        // makes keeps the fingerprint it always had.
        if (tiled_search(camera_id)) {
            fingerprint = depth_map_fingerprint_fold_string(fingerprint, "tiled");
            fingerprint = depth_map_fingerprint_fold_int(fingerprint, tile_px);
        }
        return fingerprint;
    };

    // Existing maps by camera id, for reuse_depth. Read through a CONST view: the
    // non-const accessor would lazily create an empty set on a chunk with none.
    const Chunk& source = *chunk;
    // Reuse is decided from each map's metadata alone (geometry, downscale,
    // fingerprint, filter mode), so the reader answers it without decoding any
    // depth; only a map actually reused is read.
    const std::unique_ptr<DepthMapReader> existing_reader = DepthMapReader::for_chunk(source);
    std::unordered_map<std::int32_t, const DepthMapInfo*> existing;
    if (reuse_depth) {
        for (const DepthMapInfo& info : existing_reader->maps()) {
            // A stored map whose search was interrupted has tiles missing; it is
            // searched again, never reused.
            if (source.depth_map_store() != nullptr &&
                !source.depth_map_store()->is_complete(info.camera_id)) {
                continue;
            }
            existing.emplace(info.camera_id, &info);
        }
    }
    // A map's SEARCH is reusable only when it was built at this downscale from
    // this geometry, and its stored depths are still the raw search output:
    // filter_mode -1 (never filtered, e.g. checkpointed by a cancelled run) or
    // exactly the mode this run asks for. A map filtered at another strength
    // holds post-filter depths, and the filter does not invert, so its search
    // is repeated rather than re-filtered into something it never was.
    //
    // Fingerprint 0 means "unknown" (a project saved before the field existed),
    // which never matches, so an old project's maps are rebuilt once and carry a
    // fingerprint from then on.
    const int requested_mode = static_cast<int>(filter_mode);
    // The pixel grid the map must have. A film sensor whose normalised geometry
    // was re-derived can produce a differently-sized working image, and a map
    // at the old size must not be reused even if its fingerprint matched.
    const auto map_size_of = [&](std::int32_t camera_id) -> std::pair<int, int> {
        const auto it = camera_by_id.find(camera_id);
        if (it == camera_by_id.end()) {
            return {0, 0};
        }
        const std::pair<int, int> size =
            sensor_pipeline_size(effective_sensor(*chunk, *it->second));
        return {size.first / downscale, size.second / downscale};
    };
    const auto reusable = [&](const DepthMapInfo& map) {
        const std::pair<int, int> size = map_size_of(map.camera_id);
        return reuse_depth && map.downscale == downscale &&
               map.width == size.first && map.height == size.second &&
               map.alignment_fingerprint != 0 &&
               map.alignment_fingerprint == fingerprint_of(map.camera_id) &&
               (map.filter_mode < 0 || map.filter_mode == requested_mode);
    };
    // "This map still describes the current chunk", independent of whether this
    // run IS reusing maps (`reuse_depth` may be off). A checkpoint may carry
    // forward a map it did not search this time, but never one the current
    // geometry has invalidated: a partial set written before a re-alignment must
    // not resurrect those maps when a later cancel merges into it. Also requires
    // the camera to still exist and still be in this run's neighbourhood.
    const auto still_current = [&](const DepthMap& map) {
        return map.downscale == downscale && map.alignment_fingerprint != 0 &&
               map.filter_mode < 0 &&
               camera_by_id.find(map.camera_id) != camera_by_id.end() &&
               hood_of.find(map.camera_id) != hood_of.end() &&
               map.alignment_fingerprint == fingerprint_of(map.camera_id);
    };
    // On the disk path every map is written into a store as it is found. The
    // "raw" store holds the searched (not yet cross-view-filtered) maps; the
    // filtered set is written to a second store at the end. A map reused from an
    // earlier run is copied in up front, so a cancel at any point keeps it.
    std::shared_ptr<DepthMapStore> raw_store;
    std::unordered_set<std::int32_t> reused_ids;   // maps carried over from before
    std::unordered_set<std::int32_t> final_ids;    // ... already filtered as requested
    if (use_disk) {
        std::vector<DepthMapInfo> infos;
        infos.reserve(neighbourhoods.size());
        for (const stereo::ViewNeighbourhood& hood : neighbourhoods) {
            const std::pair<int, int> size = map_size_of(hood.camera_id);
            if (size.first <= 0 || size.second <= 0) {
                throw ValueError("BuildDepthMaps: camera " + std::to_string(hood.camera_id) +
                                 " has no usable image size");
            }
            DepthMapInfo info;
            info.camera_id = hood.camera_id;
            info.width = size.first;
            info.height = size.second;
            info.downscale = downscale;
            info.tile_size = store_tile;
            info.has_normals = true;
            info.has_confidence = true;
            info.has_flags = true;
            info.filter_mode = -1;
            info.alignment_fingerprint = fingerprint_of(hood.camera_id);
            if (reuse_depth) {
                const auto kept = existing.find(hood.camera_id);
                if (kept != existing.end() && reusable(*kept->second)) {
                    info.filter_mode = kept->second->filter_mode;
                    reused_ids.insert(hood.camera_id);
                    if (info.filter_mode == requested_mode) {
                        final_ids.insert(hood.camera_id);
                    }
                }
            }
            infos.push_back(info);
        }
        raw_store = std::make_shared<DepthMapStore>(
            DepthMapStore::create(new_store_root(document), infos));
        raw_store->take_ownership();
        // The filter reads each reference map against its whole neighbourhood in
        // parallel: up to max_neighbors maps of several tiles each. A 512 MiB
        // cache holds that working set at the default tile size, so the filter
        // does not re-decode evicted tiles on every pixel.
        raw_store->set_cache_cap_bytes(512ULL * 1024ULL * 1024ULL);
        for (const stereo::ViewNeighbourhood& hood : neighbourhoods) {
            if (reused_ids.count(hood.camera_id) != 0) {
                write_map_to_store(*raw_store, existing_reader->read_map(hood.camera_id));
            }
        }
    }
    // Resume bookkeeping: a progress file in the task's own scratch folder lists the
    // cameras whose maps are finished. The maps themselves live where a cancel
    // always left them (the chunk's partial set, or the raw store), and reuse above
    // decides from their fingerprints which are still valid, so there is one
    // mechanism for skipping a camera; the file records it per camera and ties the
    // run to its settings.
    std::optional<ScratchDir> resume_scratch;
    std::optional<Checkpoint> checkpoint;
    if (resume) {
        const std::uint64_t params_hash = params_fingerprint(params);
        resume_scratch.emplace(open_resume_scratch(document.path(), "BuildDepthMaps",
                                                   params_hash, chunk->id()));
        checkpoint.emplace(resume_scratch->path(), "BuildDepthMaps", params_hash,
                           camera_input_hash(*chunk));
        if (checkpoint->resumed()) {
            log(LogLevel::Info) << "BuildDepthMaps: resuming, " << checkpoint->unit_count()
                                << " camera(s) were finished by the interrupted run";
        }
    }
    const auto note_camera_done = [&](std::int32_t camera_id) {
        if (checkpoint) {
            checkpoint->mark(checkpoint->unit_key("camera:" + std::to_string(camera_id) + ":" +
                                                  hex64(fingerprint_of(camera_id))));
        }
    };
    progress.update("initialize", 1.0);

    // -- build depth maps (sequential over cameras) --------------------------
    // The luminance image of every camera that participates is decoded and
    // downsampled once, cached for the task's lifetime. A missing frame is a
    // hard error: a camera in the neighbourhood graph has a photo by definition.
    std::unordered_map<std::int32_t, std::shared_ptr<LoadedImage>> cache;

    const auto load = [&](std::int32_t camera_id) -> const LoadedImage& {
        const auto found = cache.find(camera_id);
        if (found != cache.end()) {
            return *found->second;
        }
        const auto camera_it = camera_by_id.find(camera_id);
        if (camera_it == camera_by_id.end()) {
            throw ValueError("BuildDepthMaps: depth map references an unknown camera");
        }
        const Camera& camera = *camera_it->second;
        if (camera.sensor_id < 0 ||
            camera.sensor_id >= static_cast<std::int32_t>(chunk->sensors().size())) {
            throw ValueError("BuildDepthMaps: camera " + std::to_string(camera_id) +
                             " has no sensor");
        }
        const auto frame_it = frame_of.find(camera_id);
        if (frame_it == frame_of.end()) {
            throw ValueError("BuildDepthMaps: camera " + std::to_string(camera_id) +
                             " has no linked frame");
        }
        const auto decode_started = Clock::now();
        auto loaded = std::make_shared<LoadedImage>();
        loaded->image = load_camera_luminance_downscaled(document, *chunk, camera, downscale);
        loaded->calibration = scaled_calibration(
            sensor_pipeline_calibration(effective_sensor(*chunk, camera)),
            downscale);
        if (apply_masks) {
            const Mask* camera_mask = chunk->find_mask(camera_id);
            if (camera_mask != nullptr) {
                std::vector<std::uint8_t> flags = mask::exclusion_flags(
                    *camera_mask, loaded->image.width(), loaded->image.height());
                if (mask::any_excluded(flags)) {
                    loaded->masked = std::move(flags);
                }
            }
        }
        cache.emplace(camera_id, loaded);
        decode_ms += elapsed_ms(decode_started);
        if (use_disk) {
            // The decode's intermediates (file bytes, the colour frame) are as
            // large as the image itself; return them before the search starts.
            platform::release_free_memory();
        }
        return *loaded;
    };

    struct NeighbourhoodViews {
        std::vector<stereo::PMView> views;
        double depth_min = 0.0;
        double depth_max = 0.0;
    };
    const auto build_views = [&](const stereo::ViewNeighbourhood& hood) {
        NeighbourhoodViews out;
        out.depth_min = hood.depth_min;
        out.depth_max = hood.depth_max;
        for (const std::int32_t id : hood.neighbours) {
            const LoadedImage& loaded = load(id);
            const Camera& camera = *camera_by_id.at(id);
            stereo::PMView view;
            view.image = &loaded.image;
            view.calibration = loaded.calibration;
            view.masked = loaded.masked.empty() ? nullptr : &loaded.masked;
            view.R = pose_R(camera.pose);
            view.t = pose_t(camera.pose);
            out.views.push_back(std::move(view));
        }
        return out;
    };

    // Maps finished so far, in neighbourhood order so the committed set is
    // deterministic.
    std::vector<DepthMap> built;
    built.reserve(neighbourhoods.size());
    std::vector<std::string> errors(neighbourhoods.size());
    std::atomic<bool> self_checked{false};

    // A set an EARLIER run left behind when it was cancelled: its maps are
    // per-camera complete but unfiltered. Resuming from it means the next
    // checkpoint must MERGE into it and a successful run must REPLACE it,
    // rather than piling up a new set per cancel. -1 means "this run started
    // from no partial set" and a cancel simply appends one.
    const std::int32_t resumed_partial_id = [&]() -> std::int32_t {
        const DepthMapsAsset* active =
            find_asset(chunk->depth_map_sets(), chunk->active_depth_maps_id());
        if (active == nullptr) {
            return -1;
        }
        const std::string* status = active->meta.find(kPartialStatusKey);
        return status != nullptr && *status == kPartialStatusValue ? active->id : -1;
    }();
    // The current partial set's id, updated as this run checkpoints: -1 until
    // this run writes one.
    std::int32_t partial_id = resumed_partial_id;

    // Checkpoint the maps finished so far into the chunk, then rethrow. Called
    // only on cancellation. A cancelled run that finished nothing leaves the
    // chunk untouched, so "cancel" on the first camera is still a no-op.
    //
    // WHAT A CANCEL COMMITS: depth maps, and nothing else. Every other product
    // (point clouds, models, DEMs, orthomosaics, earlier depth-map sets) is
    // left exactly as it was: a cancel is not a statement that those products
    // are stale, and destroying hours of unrelated work would make the Cancel
    // button dangerous. (A SUCCESSFUL run still drops the point clouds, because
    // it replaces the maps they were fused from; see the commit block below.)
    //
    // REPEATED CANCELS: the checkpoint merges into the set the run resumed
    // from, or into the set this run already wrote, and marks it "partial".
    // Without that, cancelling N times would leave N nearly-identical sets.
    const auto checkpoint_and_throw = [&](const std::string& message) {
        if (checkpoint) {
            checkpoint->flush();  // the cameras finished so far survive the cancel
        }
        if (use_disk) {
            // The raw store already holds every finished map (reused ones were
            // copied in up front); keep it as the chunk's set, marked partial. A
            // map whose search was interrupted has missing tiles and is searched
            // again by the next run.
            std::size_t finished = 0;
            for (const DepthMapInfo& info : raw_store->maps()) {
                finished += raw_store->is_complete(info.camera_id) ? 1U : 0U;
            }
            if (finished == 0) {
                throw CancelledError(message);
            }
            Chunk staged = std::move(*chunk);
            DepthMapsAsset* target = find_asset(staged.depth_map_sets(), partial_id);
            if (target == nullptr) {
                target = &staged.add_depth_maps(params.get_string("label"));
                partial_id = target->id;
            }
            target->data->clear();
            target->meta.set(kPartialStatusKey, kPartialStatusValue);
            const std::int32_t target_id = target->id;
            staged.set_active_depth_maps_id(target_id);
            staged.set_depth_map_store(raw_store);
            *chunk = std::move(staged);
            log(LogLevel::Info) << "BuildDepthMaps: cancelled with " << finished << " of "
                                << neighbourhoods.size() << " maps on disk, kept as asset "
                                << target_id << ", unfiltered. Re-run with reuse_depth to "
                                << "continue.";
            throw CancelledError(message);
        }
        if (built.empty()) {
            throw CancelledError(message);
        }
        Chunk staged = std::move(*chunk);
        // Union of the previous partial set (if any) and this run's maps, keyed
        // by camera. This run's copies win: a reused map came from that very
        // set, and a fresh search is newer than anything parked there.
        //
        // Only previous maps that are still CURRENT are carried over: a partial
        // set written before a re-alignment must not be merged back into a set
        // produced after it, or the cancel would resurrect maps the whole
        // fingerprint exists to invalidate.
        std::unordered_map<std::int32_t, DepthMap> merged;
        const DepthMapsAsset* previous = find_asset(staged.depth_map_sets(), partial_id);
        if (previous != nullptr && previous->data != nullptr) {
            for (const DepthMap& map : *previous->data) {
                if (still_current(map)) {
                    merged.emplace(map.camera_id, map);
                }
            }
        }
        for (const DepthMap& map : built) {
            merged[map.camera_id] = map;
        }
        std::vector<DepthMap> combined;
        combined.reserve(merged.size());
        for (auto& entry : merged) {
            combined.push_back(std::move(entry.second));
        }
        std::sort(combined.begin(), combined.end(), [](const DepthMap& a, const DepthMap& b) {
            return a.camera_id < b.camera_id;
        });

        DepthMapsAsset* target = find_asset(staged.depth_map_sets(), partial_id);
        if (target == nullptr) {
            target = &staged.add_depth_maps(params.get_string("label"));
            partial_id = target->id;
        }
        const std::size_t kept = combined.size();
        const std::string label = target->label;
        const std::int32_t target_id = target->id;
        *target->data = std::move(combined);
        target->meta.set(kPartialStatusKey, kPartialStatusValue);
        staged.set_active_depth_maps_id(target->id);
        staged.set_depth_map_store(nullptr);  // the in-memory set is the active one now
        *chunk = std::move(staged);
        // The reuse lookup of a LATER run reads the active set only, so this
        // partial set is exactly what it should continue from; earlier sets
        // stay in the chunk for inspection, as they do after a completed run.
        log(LogLevel::Info) << "BuildDepthMaps: cancelled after " << built.size() << " of "
                            << neighbourhoods.size() << " cameras; kept " << kept
                            << " map(s) as asset " << target_id << " (" << label
                            << "), unfiltered. Re-run with reuse_depth to continue.";
        throw CancelledError(message);
    };

    // Progress within one camera: the search reports 0..1 of ITSELF per sweep;
    // scale that into the camera's slice of the build stage and poll the cancel
    // flag on every tick, so Cancel takes effect inside one sweep rather than
    // after the current camera (which can be hours at downscale 2).
    //
    // The final 1.0 report is NOT a cancellation point even when the user has
    // already asked to stop: the search has finished at that moment, so throwing
    // here would discard a completed camera's map and send the caller into the
    // checkpoint with nothing new to keep. The poll right after the camera is
    // stored catches the same request one instant later and keeps the map.
    const double camera_count = static_cast<double>(neighbourhoods.size());
    std::size_t current_index = 0;
    const auto sweep_progress = [&](double fraction) {
        const double clamped = std::clamp(fraction, 0.0, 1.0);
        progress.update("buildDepthMaps",
                        (static_cast<double>(current_index) + clamped) / camera_count);
        if (clamped < 1.0 && progress.is_cancelled()) {
            throw CancelledError("BuildDepthMaps was cancelled");
        }
    };

    progress.update("buildDepthMaps", 0.0);
    std::size_t reused_count = 0;
    std::size_t searched_whole = 0;
    std::size_t searched_tiled = 0;
    for (std::size_t i = 0; i < neighbourhoods.size(); ++i) {
        current_index = i;
        const stereo::ViewNeighbourhood& hood = neighbourhoods[i];
        try {
            // Reuse an existing map built at this downscale from this geometry.
            // Its search is skipped; filtering still runs unless it was already
            // filtered with the requested mode, so a map checkpointed by an
            // earlier cancelled run gets the cross-view pass it never had.
            if (reuse_depth) {
                const auto kept = existing.find(hood.camera_id);
                if (kept != existing.end() && reusable(*kept->second)) {
                    ++reused_count;
                    if (!use_disk) {
                        built.push_back(*MapView(*existing_reader, hood.camera_id));
                    }
                    note_camera_done(hood.camera_id);
                    progress.update("buildDepthMaps",
                                    (static_cast<double>(i) + 1.0) / camera_count);
                    if (progress.is_cancelled()) {
                        // A reused map is still progress worth keeping.
                        checkpoint_and_throw("BuildDepthMaps was cancelled");
                    }
                    continue;
                }
                // Say WHY a stored map is being rebuilt. After a defaults change
                // (or a re-alignment) every map is rebuilt, which looks like the
                // reuse setting did nothing unless the cause is stated.
                if (kept != existing.end() && Log::enabled(LogLevel::Info)) {
                    const DepthMapInfo& old = *kept->second;
                    const char* reason =
                        old.downscale != downscale
                            ? "built at a different downscale"
                            : (old.alignment_fingerprint == 0
                                   ? "built without a fingerprint"
                                   : (old.alignment_fingerprint != fingerprint_of(hood.camera_id)
                                          ? "built from different settings, alignment or "
                                            "neighbourhood"
                                          : "filtered with a different mode"));
                    log(LogLevel::Info) << "BuildDepthMaps: camera " << hood.camera_id
                                        << ": rebuilding depth map (" << reason << ")";
                }
            }

            const LoadedImage& reference_image = load(hood.camera_id);
            NeighbourhoodViews neighbours = build_views(hood);

            stereo::PMView reference;
            reference.image = &reference_image.image;
            reference.calibration = reference_image.calibration;
            reference.masked = reference_image.masked.empty() ? nullptr : &reference_image.masked;
            reference.R = pose_R(camera_by_id.at(hood.camera_id)->pose);
            reference.t = pose_t(camera_by_id.at(hood.camera_id)->pose);

            stereo::PatchMatchOptions options;
            options.depth_min = neighbours.depth_min;
            options.depth_max = neighbours.depth_max;
            options.seed = seed_for_camera(hood.camera_id);
            options.pyramid_levels = kPyramidLevels;
            options.pyramid_min_size = kPyramidMinSize;
            options.cost_type = cost_type;
            options.max_cost = max_cost;
            options.best_k = best_k;
            options.cost_margin = cost_margin;
            options.min_texture_stddev = min_texture_stddev;
            options.on_sweep = sweep_progress;
            options.phase_times = &search_times;

            log_device_once();

            // Rejects a pixel when at least half of the samples that supported
            // its plane were masked. Needs the views' flags, so it is a
            // no-op for a run in which nothing is masked. Applied to a whole
            // result or to one tile's crop alike.
            const auto mask_filter = [&](const stereo::PMView& view,
                                         const std::vector<stereo::PMView>& view_neighbours,
                                         const stereo::PatchMatchOptions& view_options,
                                         stereo::PatchMatchResult& view_result) {
                bool any_mask = view.masked != nullptr;
                for (const stereo::PMView& nb : view_neighbours) {
                    any_mask = any_mask || nb.masked != nullptr;
                }
                if (!any_mask) {
                    return;
                }
                const std::vector<float> fraction = stereo::masked_support_fraction(
                    view, view_neighbours, view_result, view_options);
                for (std::size_t p = 0; p < fraction.size(); ++p) {
                    if (view_result.depth[p] > 0.0F && fraction[p] >= 0.5F) {
                        view_result.depth[p] = -1.0F;
                        view_result.normals[p * 3 + 0] = 0.0F;
                        view_result.normals[p * 3 + 1] = 0.0F;
                        view_result.normals[p * 3 + 2] = 0.0F;
                    }
                }
            };

            const int map_w = reference_image.image.width();
            const int map_h = reference_image.image.height();
            const bool tiled = tiled_search(hood.camera_id);
            const auto started = std::chrono::steady_clock::now();
            bool gpu_path = false;
            stereo::PatchMatchResult result;  // the whole map; empty when written tile by tile
            g_search_count.fetch_add(1);
            if (tiled) {
                // One tile at a time: the crop's state is all that is resident
                // besides the (shared) neighbour images. A pixel draws the same
                // hypotheses as in a whole-map search (tiled_patch_match.hpp).
                const std::vector<stereo::TileRect> rects =
                    stereo::plan_patch_match_tiles(map_w, map_h, tile_px);
                if (!use_disk) {
                    const std::size_t count = static_cast<std::size_t>(map_w) *
                                              static_cast<std::size_t>(map_h);
                    result.width = map_w;
                    result.height = map_h;
                    result.depth.assign(count, -1.0F);
                    result.normals.assign(count * 3U, 0.0F);
                    result.cost.assign(count, 2.0F);
                }
                // The perturbation radii of the whole map, so no tile derives one from
                // its own extent. The passes only need to stay cancellable.
                options.on_sweep = [&](double) {
                    if (progress.is_cancelled()) {
                        throw CancelledError("BuildDepthMaps was cancelled");
                    }
                };
                options.level_spans =
                    stereo::patch_match_tile_spans(reference, neighbours.views, options, rects);
                for (std::size_t t = 0; t < rects.size(); ++t) {
                    options.on_sweep = [&, t](double fraction) {
                        sweep_progress((static_cast<double>(t) + std::clamp(fraction, 0.0, 1.0)) /
                                       static_cast<double>(rects.size()));
                    };
                    const stereo::TileRect& rect = rects[t];
                    const stereo::PatchMatchTile tile(reference, rect, options);
                    stereo::PatchMatchOptions tile_options = tile.options(options);
                    // With the narrowed selection on, a tile searches only the
                    // neighbours that can see it (the camera-level set when too few
                    // can). Off, every tile uses the camera's whole set, as before.
                    std::vector<stereo::PMView> tile_neighbours;
                    if (prefilter_active) {
                        std::vector<stereo::TileViewGeometry> geometry;
                        geometry.reserve(neighbours.views.size());
                        for (const stereo::PMView& nb : neighbours.views) {
                            geometry.push_back({nb.calibration, nb.R, nb.t});
                        }
                        const std::vector<std::size_t> keep = stereo::neighbours_overlapping_tile(
                            {reference.calibration, reference.R, reference.t}, rect.x0, rect.y0,
                            rect.x1, rect.y1, options.depth_min, options.depth_max, geometry,
                            kMinTileNeighbours);
                        for (const std::size_t index : keep) {
                            tile_neighbours.push_back(neighbours.views[index]);
                        }
                        g_tile_neighbours_searched.fetch_add(keep.size());
                        g_tile_neighbours_pruned.fetch_add(neighbours.views.size() - keep.size());
                    }
                    const std::vector<stereo::PMView>& tile_views =
                        prefilter_active ? tile_neighbours : neighbours.views;
                    if (prefilter_active && best_k == 0) {
                        // The default best_k is half the neighbour count. A tile that
                        // dropped neighbours that could not see it must still average
                        // the same number of best costs the camera's full set would,
                        // not half of the smaller set: the dropped views were never
                        // among the best, so this keeps the tile's result what the
                        // whole set gives.
                        const std::size_t full = neighbours.views.size();
                        tile_options.best_k = static_cast<int>(
                            std::min((full + 1U) / 2U, tile_views.size()));
                    }
                    stereo::PatchMatchResult crop =
                        stereo::run_patch_match(tile.view(), tile_views, tile_options);
                    g_tile_count.fetch_add(1);
                    if (filter_mask) {
                        mask_filter(tile.view(), tile_views, tile_options, crop);
                    }
                    stereo::PatchMatchResult core = tile.extract_core(crop);
                    if (use_disk) {
                        const std::size_t pixels = static_cast<std::size_t>(core.width) *
                                                   static_cast<std::size_t>(core.height);
                        DepthTile out;
                        out.width = core.width;
                        out.height = core.height;
                        out.depth = std::move(core.depth);
                        out.normals = std::move(core.normals);
                        out.confidence.assign(pixels, 0.0F);
                        out.flags.assign(pixels, 0U);
                        raw_store->write_tile(hood.camera_id, rect.x0 / tile_px, rect.y0 / tile_px,
                                              out);
                        // A tile's buffers are the large short-lived allocations of
                        // this loop; hand them back so the process stays near what
                        // one tile needs.
                        platform::release_free_memory();
                    } else {
                        for (int y = 0; y < core.height; ++y) {
                            for (int x = 0; x < core.width; ++x) {
                                const std::size_t src = static_cast<std::size_t>(y) *
                                                            static_cast<std::size_t>(core.width) +
                                                        static_cast<std::size_t>(x);
                                const std::size_t dst =
                                    static_cast<std::size_t>(rect.y0 + y) *
                                        static_cast<std::size_t>(map_w) +
                                    static_cast<std::size_t>(rect.x0 + x);
                                result.depth[dst] = core.depth[src];
                                result.cost[dst] = core.cost[src];
                                for (std::size_t c = 0; c < 3; ++c) {
                                    result.normals[dst * 3U + c] = core.normals[src * 3U + c];
                                }
                            }
                        }
                    }
                }
                options.on_sweep = sweep_progress;
            } else {
                // GPU when available and enabled, CPU otherwise or after a device
                // failure (with_fallback logs and counts it once). The device is
                // recorded before the run, because a fallback mid-run is the only
                // case where the answer differs from patch_match_gpu_would_run.
                gpu_path = stereo::patch_match_gpu_would_run(reference, neighbours.views, options);
                result = stereo::run_patch_match_device(reference, neighbours.views, options);
                if (self_check_enabled() && !self_checked.exchange(true)) {
                    const stereo::PatchMatchResult cpu_result =
                        stereo::run_patch_match(reference, neighbours.views, options);
                    log_self_check(result, cpu_result);
                }
                if (filter_mask) {
                    mask_filter(reference, neighbours.views, options, result);
                }
            }
            const double seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            search_ms += seconds * 1000.0;
            if (tiled) {
                ++searched_tiled;
            } else {
                ++searched_whole;
            }

            DepthMap map;
            map.camera_id = hood.camera_id;
            map.width = map_w;
            map.height = map_h;
            map.downscale = downscale;
            if (!result.depth.empty()) {
                map.depths.assign(result.depth.begin(), result.depth.end());
                map.normals.assign(result.normals.begin(), result.normals.end());
            }
            map.alignment_fingerprint = fingerprint_of(hood.camera_id);
            // A PatchMatch result is not a final map: the cross-view filter is
            // still to run, so no mode is recorded yet.
            map.filter_mode = -1;
            if (Log::enabled(LogLevel::Info)) {
                log(LogLevel::Info) << "depth map " << (i + 1) << "/" << neighbourhoods.size()
                                    << ": camera " << hood.camera_id << ", " << map.width << "x"
                                    << map.height << ", "
                                    << (tiled ? "CPU tiles" : (gpu_path ? "GPU" : "CPU")) << ", "
                                    << seconds << " s";
            }
            if (use_disk) {
                if (!tiled) {
                    write_map_to_store(*raw_store, map);
                }
            } else {
                built.push_back(std::move(map));
            }
            note_camera_done(hood.camera_id);
        } catch (const CancelledError&) {
            // Keep what finished: those maps are valid and labelled with their
            // downscale and fingerprint, so a re-run skips them.
            checkpoint_and_throw("BuildDepthMaps was cancelled");
        } catch (const std::exception& e) {
            errors[i] = "camera " + std::to_string(hood.camera_id) + ": " + e.what();
        }
        progress.update("buildDepthMaps", (static_cast<double>(i) + 1.0) / camera_count);
        if (progress.is_cancelled()) {
            checkpoint_and_throw("BuildDepthMaps was cancelled");
        }
    }
    for (const std::string& error : errors) {
        if (!error.empty()) {
            throw Error("BuildDepthMaps: " + error);
        }
    }
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "BuildDepthMaps: searched " << searched_whole << " whole, "
                            << searched_tiled << " tiled, " << reused_count << " reused";
    }
    if (checkpoint) {
        checkpoint->flush();  // end of the camera-search stage
    }
    progress.update("buildDepthMaps", 1.0);

    // -- filter depth maps against their neighbourhoods ----------------------
    // Maps are looked up by camera id from the staging set (or the raw store on
    // the disk path), so a reference and its filtered neighbours never disagree
    // about the working resolution.
    std::unordered_map<std::int32_t, const DepthMap*> by_id;
    for (const DepthMap& map : built) {
        by_id[map.camera_id] = &map;
    }
    std::unordered_map<std::int32_t, const stereo::ViewNeighbourhood*> hood_by_id;
    for (const auto& hood : neighbourhoods) {
        hood_by_id[hood.camera_id] = &hood;
    }

    // One map through the cross-view filter and (optionally) the hole repair.
    // `neighbours` already holds the views of the map's neighbourhood.
    const auto filter_and_repair = [&](const DepthMap& map, const stereo::DepthView& reference,
                                       const std::vector<stereo::DepthView>& neighbours) {
        stereo::FilterOptions filter_options;
        filter_options.mode = filter_mode;

        const std::size_t before = valid_count(map);
        const auto filter_started = Clock::now();
        DepthMap result = stereo::filter_depth_map(reference, neighbours, filter_options);
        filter_ms += elapsed_ms(filter_started);
        // Post-process on the FILTERED map, in both the CPU and GPU depth paths:
        // both converge on one set of maps before this point, so there is one
        // repair site.
        //
        // Never repair with the filter disabled: the pass exists to undo holes
        // the cross-view filter opened inside a surface it had already judged
        // consistent. With no filter those holes are genuine no-data (the search
        // found nothing there), and synthesising depth for them would invent
        // surface rather than restore it.
        if (repair_holes && filter_mode != stereo::FilterMode::Disabled) {
            stereo::RepairOptions repair_options;
            repair_options.max_area = static_cast<int>(repair_max_area);
            stereo::RepairStats repair_stats;
            const auto repair_started = Clock::now();
            result = stereo::repair_depth_map(result, reference.calibration, repair_options,
                                              &repair_stats);
            repair_ms += elapsed_ms(repair_started);
            if (Log::enabled(LogLevel::Info) && repair_stats.components > 0) {
                log(LogLevel::Info) << "BuildDepthMaps: camera " << map.camera_id << ": repaired "
                                    << repair_stats.filled_pixels << " px in "
                                    << repair_stats.filled_components << " of "
                                    << repair_stats.components << " holes ("
                                    << repair_stats.rejected_area << " too large, "
                                    << repair_stats.rejected_boundary << " open, "
                                    << repair_stats.rejected_plane << " no plane)";
            }
        }
        if (Log::enabled(LogLevel::Info)) {
            const std::size_t after = valid_count(result);
            const double total = static_cast<double>(map.depths.size());
            log(LogLevel::Info) << "BuildDepthMaps: camera " << map.camera_id << ": "
                                << (total > 0.0 ? 100.0 * static_cast<double>(before) / total : 0.0)
                                << "% valid -> "
                                << (total > 0.0 ? 100.0 * static_cast<double>(after) / total : 0.0)
                                << "% after " << stereo::to_string(filter_mode) << " filtering";
        }
        return result;
    };
    const auto depth_view_of = [&](std::int32_t camera_id) {
        const Camera& camera = *camera_by_id.at(camera_id);
        stereo::DepthView view;
        view.calibration = scaled_calibration(
            sensor_pipeline_calibration(effective_sensor(*chunk, camera)), downscale);
        view.R = pose_R(camera.pose);
        view.t = pose_t(camera.pose);
        return view;
    };

    std::vector<DepthMap> filtered;
    std::shared_ptr<DepthMapStore> final_store;
    const std::size_t staged_count = use_disk ? neighbourhoods.size() : built.size();
    progress.update("filterDepthMaps", 0.0);
    if (use_disk) {
        // The filtered set goes to a second store with the raw one's geometry and
        // layout. The cross-view and speckle passes need the reference map whole
        // (the speckle pass labels connected regions), so one reference map is
        // resident at a time; its neighbours are read pixel by pixel from the raw
        // store, never held.
        std::vector<DepthMapInfo> final_infos = raw_store->maps();
        for (DepthMapInfo& info : final_infos) {
            info.filter_mode = requested_mode;
        }
        final_store = std::make_shared<DepthMapStore>(
            DepthMapStore::create(new_store_root(document), final_infos));
        final_store->take_ownership();
        const std::unique_ptr<DepthMapReader> raw_reader = DepthMapReader::for_store(*raw_store);
        for (std::size_t i = 0; i < neighbourhoods.size(); ++i) {
            const stereo::ViewNeighbourhood& hood = neighbourhoods[i];
            if (final_ids.count(hood.camera_id) != 0) {
                // Already filtered as requested; running the pass again would not
                // be idempotent.
                copy_map_tiles(*raw_store, *final_store, hood.camera_id);
            } else if (filter_mode == stereo::FilterMode::Disabled) {
                // With the filter disabled the pass is a per-pixel vote count (no
                // speckle or smoothing pass reaches across pixels), so it runs one
                // store tile at a time: the reference calibration is shifted to
                // the tile (the same camera looking through a smaller window), the
                // neighbours are the same store views, and no whole map is ever
                // resident.
                const DepthMapInfo& info = *raw_store->info(hood.camera_id);
                std::vector<stereo::DepthView> neighbours;
                for (const std::int32_t id : hood.neighbours) {
                    if (hood_by_id.find(id) == hood_by_id.end() ||
                        raw_store->info(id) == nullptr) {
                        continue;
                    }
                    stereo::DepthView view = depth_view_of(id);
                    view.store = raw_store.get();
                    view.store_camera = id;
                    neighbours.push_back(std::move(view));
                }
                for (int ty = 0; ty < info.tile_rows; ++ty) {
                    for (int tx = 0; tx < info.tile_cols; ++tx) {
                        DepthTile in;
                        if (!raw_store->read_tile(hood.camera_id, tx, ty, in)) {
                            continue;
                        }
                        DepthMap piece;
                        piece.camera_id = hood.camera_id;
                        piece.width = in.width;
                        piece.height = in.height;
                        piece.downscale = info.downscale;
                        piece.alignment_fingerprint = info.alignment_fingerprint;
                        piece.depths = std::move(in.depth);
                        piece.normals = std::move(in.normals);
                        stereo::DepthView reference = depth_view_of(hood.camera_id);
                        reference.map = &piece;
                        Calibration& calibration = reference.calibration;
                        calibration.cx += static_cast<double>(info.width) * 0.5 -
                                          static_cast<double>(tx * info.tile_size) -
                                          static_cast<double>(piece.width) * 0.5;
                        calibration.cy += static_cast<double>(info.height) * 0.5 -
                                          static_cast<double>(ty * info.tile_size) -
                                          static_cast<double>(piece.height) * 0.5;
                        calibration.width = piece.width;
                        calibration.height = piece.height;
                        stereo::FilterOptions filter_options;
                        filter_options.mode = filter_mode;
                        DepthMap result =
                            stereo::filter_depth_map(reference, neighbours, filter_options);
                        DepthTile out;
                        out.width = result.width;
                        out.height = result.height;
                        out.depth = std::move(result.depths);
                        out.normals = std::move(result.normals);
                        out.confidence = std::move(result.confidence);
                        out.flags.assign(out.depth.size(), 0U);
                        if (result.flags.size() == out.flags.size()) {
                            out.flags = std::move(result.flags);
                        }
                        final_store->write_tile(hood.camera_id, tx, ty, out);
                    }
                }
            } else {
                const DepthMap map = raw_reader->read_map(hood.camera_id);
                stereo::DepthView reference = depth_view_of(hood.camera_id);
                reference.map = &map;
                std::vector<stereo::DepthView> neighbours;
                for (const std::int32_t id : hood.neighbours) {
                    if (hood_by_id.find(id) == hood_by_id.end() ||
                        raw_store->info(id) == nullptr) {
                        continue;  // that neighbour produced no map
                    }
                    stereo::DepthView view = depth_view_of(id);
                    view.store = raw_store.get();
                    view.store_camera = id;
                    neighbours.push_back(std::move(view));
                }
                write_map_to_store(*final_store, filter_and_repair(map, reference, neighbours));
            }
            progress.update("filterDepthMaps",
                            static_cast<double>(i + 1) / static_cast<double>(staged_count));
            if (progress.is_cancelled()) {
                // The searches are all done; keep them (the raw store) for the
                // next run to filter.
                checkpoint_and_throw("BuildDepthMaps was cancelled");
            }
        }
    } else {
        filtered.reserve(built.size());
        for (std::size_t i = 0; i < built.size(); ++i) {
            const DepthMap& map = built[i];
            // A reused map already filtered with the mode this run asked for is
            // final: running the pass again is not idempotent (it erodes support
            // at the boundaries). Only a map checkpointed unfiltered (mode -1)
            // reaches this loop otherwise, and it is filtered now.
            if (map.filter_mode == requested_mode) {
                filtered.push_back(map);
                progress.update("filterDepthMaps",
                                (static_cast<double>(i) + 1.0) /
                                    static_cast<double>(staged_count));
                continue;
            }
            const auto hood_it = hood_by_id.find(map.camera_id);
            if (hood_it == hood_by_id.end()) {
                filtered.push_back(map);
                continue;
            }
            stereo::DepthView reference = depth_view_of(map.camera_id);
            reference.map = &map;
            std::vector<stereo::DepthView> neighbours;
            for (const std::int32_t id : hood_it->second->neighbours) {
                const auto nb = by_id.find(id);
                if (nb == by_id.end()) {
                    continue;  // that neighbour produced no map
                }
                stereo::DepthView view = depth_view_of(id);
                view.map = nb->second;
                neighbours.push_back(std::move(view));
            }
            filtered.push_back(filter_and_repair(map, reference, neighbours));
            progress.update("filterDepthMaps",
                            static_cast<double>(i + 1) / static_cast<double>(staged_count));
            if (progress.is_cancelled()) {
                // The searches are all done, which is the expensive part, so keep
                // them: `built` is the unfiltered set at this point, and the next
                // run filters it. (Filtering cannot be resumed in place: the pass
                // reads neighbour maps, so replacing one mid-loop would make later
                // maps filter against filtered neighbours.)
                checkpoint_and_throw("BuildDepthMaps was cancelled");
            }
        }
    }
    progress.update("filterDepthMaps", 1.0);

    // -- commit atomically ---------------------------------------------------
    const auto commit_started = Clock::now();
    progress.update("finalize", 0.0);
    Chunk staged = std::move(*chunk);
    std::string written_label;
    DepthMapsAsset* set = find_asset(staged.depth_map_sets(), partial_id);
    DepthMapsAsset* active_set =
        find_asset(staged.depth_map_sets(), staged.active_depth_maps_id());
    // Bookkeeping carried over when a set is completed or replaced in place.
    const DepthMapsAsset* revised = set != nullptr ? set : active_set;
    const DepthMapSetInfo previous_info =
        revised != nullptr ? depth_map_set_info(*revised) : DepthMapSetInfo{};
    const std::int64_t previous_revision = previous_info.revision;
    const std::string previous_created = previous_info.created;
    // FNV-1a over the parameters that shape the maps (not reuse_depth, label or
    // replace_active, which do not).
    std::string params_text;
    {
        const auto add = [&](const char* key, const std::string& value) {
            params_text += key;
            params_text += '=';
            params_text += value;
            params_text += ';';
        };
        const auto number = [](double v) {
            char buffer[40];
            std::snprintf(buffer, sizeof buffer, "%.17g", v);
            return std::string(buffer);
        };
        add("downscale", std::to_string(downscale));
        add("filter_mode", filter_mode_text);
        add("max_neighbors", std::to_string(max_neighbors));
        add("pyramid_levels", std::to_string(pyramid_levels_value));
        add("pyramid_min_size", std::to_string(pyramid_min_size));
        add("cost_type", cost_type_text);
        add("max_cost", number(max_cost_value));
        add("repair_holes", repair_holes ? "1" : "0");
        add("repair_max_area", std::to_string(repair_max_area));
        add("best_k", std::to_string(best_k_value));
        add("cost_margin", number(cost_margin_value));
        add("min_texture_stddev", number(min_texture_stddev_value));
        add("apply_masks", apply_masks ? "1" : "0");
        add("filter_mask", filter_mask ? "1" : "0");
    }
    const std::uint64_t params_hash = fnv1a64(params_text);
    if (set != nullptr) {
        // This run RESUMED from a partial set a cancelled run left behind. A
        // successful run completes that set rather than adding a second one
        // beside it: the partial set and its replacement describe the same
        // cameras, and keeping both would leave the tree with two overlapping
        // sets after a few cancels. The maps are replaced wholesale (the run
        // holds every camera the partial set had, now filtered), and the
        // partial marker is cleared so the set is no longer a resume target.
        set->data->clear();
        *set->data = std::move(filtered);
        set->meta.items.erase(
            std::remove_if(set->meta.items.begin(), set->meta.items.end(),
                           [](const auto& item) { return item.first == kPartialStatusKey; }),
            set->meta.items.end());
        staged.set_active_depth_maps_id(set->id);
        stamp_depth_map_set(*set, previous_revision + 1, params_hash, previous_created);
    } else if (replace_active && active_set != nullptr) {
        // replace_active: overwrite the active set in place. Its id and (unless
        // a label is given) its name stay, its revision moves on, and every
        // other set is untouched.
        active_set->data = std::make_shared<std::vector<DepthMap>>(std::move(filtered));
        if (!params.get_string("label").empty()) {
            active_set->label = params.get_string("label");
        }
        stamp_depth_map_set(*active_set, previous_revision + 1, params_hash, previous_created);
        set = active_set;
    } else {
        // No partial set to complete: append a NEW depth-map set; earlier sets
        // are kept.
        DepthMapsAsset& added = staged.add_depth_maps(params.get_string("label"));
        *added.data = std::move(filtered);
        stamp_depth_map_set(added, 1, params_hash);
        set = &added;
    }
    written_label = set->label;
    // Every point cloud is derived from depth maps, so the ones already in the
    // chunk no longer describe the active maps. Drop them rather than leave a
    // cloud that looks current but was fused from different maps. (This is
    // SUCCESS-only: a cancelled run keeps them, see checkpoint_and_throw.)
    staged.point_clouds().clear();
    staged.set_active_point_cloud_id(-1);
    // The set's maps live in the store (disk path) or in the asset (memory path);
    // a store left from an earlier run would shadow an in-memory set, so it is
    // replaced or dropped either way.
    if (use_disk) {
        final_store->flush();
        staged.set_depth_map_store(final_store);
    } else {
        staged.set_depth_map_store(nullptr);
    }
    *chunk = std::move(staged);
    if (checkpoint) {
        // Finished: nothing is left to resume, so the folder goes with the file.
        checkpoint->finish();
        resume_scratch->discard();
    }
    progress.update("finalize", 1.0);

    if (Log::enabled(LogLevel::Debug)) {
        const auto ms = [](const std::atomic<std::int64_t>& ns) {
            return static_cast<double>(ns.load()) / 1.0e6;
        };
        const stereo::PatchMatchPhaseTimes& pm = search_times;
        log(LogLevel::Debug) << "BuildDepthMaps timing: stage select " << select_ms << " ms";
        log(LogLevel::Debug) << "BuildDepthMaps timing: stage decode " << decode_ms << " ms";
        log(LogLevel::Debug) << "BuildDepthMaps timing: stage search " << search_ms << " ms";
        log(LogLevel::Debug) << "BuildDepthMaps timing: stage filter " << filter_ms << " ms";
        log(LogLevel::Debug) << "BuildDepthMaps timing: stage repair " << repair_ms << " ms";
        log(LogLevel::Debug) << "BuildDepthMaps timing: stage commit " << elapsed_ms(commit_started)
                             << " ms";
        log(LogLevel::Debug) << "BuildDepthMaps timing: stage total " << elapsed_ms(apply_started)
                             << " ms";
        log(LogLevel::Debug) << "BuildDepthMaps timing: cpu search wall: total " << ms(pm.total_ns)
                             << " ms, setup " << ms(pm.setup_ns) << " ms, init " << ms(pm.init_ns)
                             << " ms, sweeps " << ms(pm.sweeps_ns) << " ms, finalise "
                             << ms(pm.finalise_ns) << " ms; candidates costed "
                             << pm.evaluated.load() << ", equal to the incumbent "
                             << pm.skipped_incumbent.load() << ", repeated "
                             << pm.skipped_repeat.load() << ", kernel "
                             << stereo::detail::cost_isa_name(stereo::detail::cost_active_isa());
    }

    if (Log::enabled(LogLevel::Info)) {
        const std::size_t map_count =
            use_disk ? neighbourhoods.size() : chunk->depth_maps().size();
        log(LogLevel::Info) << "BuildDepthMaps: " << map_count << " of "
                            << chunk->cameras().size() << " cameras at downscale " << downscale
                            << ", filter " << stereo::to_string(filter_mode) << ", "
                            << max_neighbors << " neighbours, " << reused_count << " reused"
                            << " -> asset " << chunk->active_depth_maps_id() << " '"
                            << written_label << "'";
    }
}

}  // namespace alphashape
