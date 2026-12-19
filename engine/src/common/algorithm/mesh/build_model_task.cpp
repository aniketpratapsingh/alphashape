// BuildModel: turn the chunk's reconstruction into a triangle mesh (milestone 7).
//
// The adapter between the chunk's data model and the meshing stages. Depending
// on `source_data` it builds a scalar volume either by TV-L1 range-image fusion
// of the depth maps (tv_fusion.hpp) or by screened Poisson reconstruction from
// the dense point cloud (poisson.hpp), extracts the iso-surface (marching
// tetrahedra), cleans it up (component removal, quadric decimation) and — when
// depth maps exist — colours its vertices from the source images.
//
// Everything is computed into a local Mesh, which is then installed in a NEW
// model asset (appended and made active), so an error anywhere leaves the chunk
// untouched and an earlier model keeps its own mesh and texture pages.

#include "common/algorithm/mesh/build_model_task.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/mesh/adaptive_cubes.hpp"
#include "common/algorithm/mesh/block_model.hpp"
#include "common/algorithm/mesh/graph_cuts_source.hpp"
#include "common/algorithm/mesh/height_field.hpp"
#include "common/algorithm/mesh/out_of_core_mesher.hpp"
#include "common/algorithm/mesh/poisson.hpp"
#include "common/algorithm/mesh/tgv_functional.hpp"
#include "common/algorithm/mesh/tv_fusion_gpu.hpp"
#include "common/algorithm/mesh/volumetric_masks.hpp"
#include "common/algorithm/mesh/volume.hpp"
#include "common/algorithm/stereo/depth_map_reader.hpp"
#include "common/core/assets.hpp"
#include "common/core/memory_budget.hpp"
#include "common/core/frame.hpp"
#include "common/io/camera_image.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "model/camera/calibration.hpp"
#include "model/cloud/normals.hpp"
#include "model/mesh/decimate.hpp"
#include "model/mesh/marching_tetrahedra.hpp"
#include "model/mesh/mesh_ops.hpp"

#if defined(ALPHASHAPE_HAVE_OPENMP)
#include <omp.h>
#endif

namespace alphashape {
namespace {

// -- tuning constants (ours) ------

/// Per-axis bounding box taken from the 2nd..98th percentile of the input
/// points, so a handful of stragglers cannot blow the volume up.
constexpr double kBboxPercentileLow = 0.02;
constexpr double kBboxPercentileHigh = 0.98;
/// The percentile box is grown by this fraction of the extent on every side,
/// leaving a margin of unmeasured space around the surface.
constexpr double kBboxMarginFraction = 0.10;
/// Fewer input points than this cannot define a volume at all.
constexpr std::size_t kBboxMinPoints = 10;

/// "enabled" interpolation grows the observed mask by this many 6-neighbourhood
/// iterations before extraction, so the surface may close small unmeasured
/// gaps; "disabled" uses the raw mask and "extrapolated" none.
constexpr int kInterpolationDilateVoxels = 4;

/// Components smaller than this fraction of the largest one's face count are
/// discarded after extraction.
constexpr double kRemoveSmallFraction = 0.01;

/// A depth-map sample colours a vertex only when the vertex's camera-frame
/// distance agrees with the measured depth to within this relative tolerance
/// (occlusion / silhouette guard).
constexpr double kColourDepthTolerance = 0.02;
/// Guard against projecting a point on the image plane itself.
constexpr double kProjectZEpsilon = 1e-9;
/// Colour stored for a vertex no view could sample.
constexpr std::uint8_t kUnseenColour = 128;

/// volume_resolution bounds (the longest bounding-box axis is divided into this
/// many voxels).
constexpr std::int64_t kVolumeResolutionMin = 16;
constexpr std::int64_t kVolumeResolutionMax = 512;

/// Automatic volume_resolution (volume_resolution = 0). The voxel edge targets
/// kAutoVoxelFootprints median depth-map pixel footprints (depth / focal at the
/// map's own downscale): a TV-L1 voxel much finer than that adds no detail, one
/// much coarser (the old fixed 128 over a block hundreds of metres wide) loses
/// the relief. The result never drops below kAutoResolutionFloor, so a small
/// scene keeps the classic 128, and is capped by a dense-grid memory budget and
/// by kAutoResolutionCeiling (solver time grows with the voxel count).
constexpr double kAutoVoxelFootprints = 8.0;
constexpr int kAutoResolutionFloor = 128;
constexpr int kAutoResolutionCeiling = 1024;
/// Dense working set per voxel of the TV-L1 / screened Poisson solvers (8-bin
/// histogram counts and weights, the field, its dual and the masks), rounded up.
constexpr double kBytesPerVoxel = 200.0;
constexpr double kVolumeMemoryBudget = 1.5e9;
/// At most this many pixels per depth map are sampled for its footprint.
constexpr int kFootprintSamplesPerMap = 4096;

/// face_count presets: the decimation target as a fraction of the extracted
/// face count (low / medium / high), plus the default for "custom".
constexpr double kFaceCountLow = 1.0 / 20.0;
constexpr double kFaceCountMedium = 1.0 / 5.0;
constexpr double kFaceCountHigh = 1.0 / 2.0;
constexpr std::int64_t kFaceCountCustomDefault = 200000;

Eigen::Matrix3d pose_R(const Transform& pose) { return pose.block<3, 3>(0, 0); }
Eigen::Vector3d pose_t(const Transform& pose) { return pose.block<3, 1>(0, 3); }

/// Linear-interpolated percentile of an ASCENDING-sorted vector.
double percentile(const std::vector<double>& sorted, double fraction) {
    if (sorted.empty()) {
        return 0.0;
    }
    const double idx = fraction * static_cast<double>(sorted.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(idx);
    const std::size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double weight = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - weight) + sorted[hi] * weight;
}

/// Axis-aligned box over `points`: the per-axis 2nd..98th percentile range
/// grown by kBboxMarginFraction of the extent on each side. Throws ValueError
/// when there are too few points to bound anything.
std::pair<Eigen::Vector3d, Eigen::Vector3d> compute_bbox(std::vector<Eigen::Vector3d> points) {
    if (points.size() < kBboxMinPoints) {
        throw ValueError("BuildModel: too few points (" + std::to_string(points.size()) +
                         ") to bound the reconstruction volume");
    }
    Eigen::Vector3d lo = Eigen::Vector3d::Zero();
    Eigen::Vector3d hi = Eigen::Vector3d::Zero();
    std::vector<double> axis_values;
    axis_values.reserve(points.size());
    for (int axis = 0; axis < 3; ++axis) {
        axis_values.clear();
        for (const Eigen::Vector3d& p : points) {
            axis_values.push_back(p[axis]);
        }
        std::sort(axis_values.begin(), axis_values.end());
        const double a = percentile(axis_values, kBboxPercentileLow);
        const double b = percentile(axis_values, kBboxPercentileHigh);
        const double margin = kBboxMarginFraction * (b - a);
        lo[axis] = a - margin;
        hi[axis] = b + margin;
    }
    return {lo, hi};
}

/// Grow a voxel mask by kInterpolationDilateVoxels 6-neighbourhood iterations.
std::vector<std::uint8_t> dilate_observed(const std::vector<std::uint8_t>& mask,
                                          const GridSpec& grid) {
    std::vector<std::uint8_t> current = mask;
    std::vector<std::uint8_t> next = mask;
    for (int iteration = 0; iteration < kInterpolationDilateVoxels; ++iteration) {
        bool changed = false;
        for (int z = 0; z < grid.nz; ++z) {
            for (int y = 0; y < grid.ny; ++y) {
                for (int x = 0; x < grid.nx; ++x) {
                    const std::size_t index = grid.index(x, y, z);
                    if (current[index] != 0U) {
                        next[index] = 1U;
                        continue;
                    }
                    const int neighbours[6][3] = {{x - 1, y, z}, {x + 1, y, z}, {x, y - 1, z},
                                                  {x, y + 1, z}, {x, y, z - 1}, {x, y, z + 1}};
                    bool touches = false;
                    for (const auto& n : neighbours) {
                        if (grid.contains(n[0], n[1], n[2]) &&
                            current[grid.index(n[0], n[1], n[2])] != 0U) {
                            touches = true;
                            break;
                        }
                    }
                    next[index] = touches ? 1U : 0U;
                    changed = changed || touches;
                }
            }
        }
        current.swap(next);
        if (!changed) {
            break;  // the mask stopped growing: further sweeps are no-ops
        }
    }
    return current;
}

}  // namespace

int choose_auto_volume_resolution(const Eigen::Vector3d& extent, double pixel_footprint) {
    const double longest = extent.maxCoeff();
    if (!(pixel_footprint > 0.0) || !std::isfinite(pixel_footprint) || !(longest > 0.0) ||
        !std::isfinite(longest)) {
        return kAutoResolutionFloor;
    }
    const double wanted = std::ceil(longest / (kAutoVoxelFootprints * pixel_footprint));
    int resolution = static_cast<int>(
        std::min(static_cast<double>(kAutoResolutionCeiling), std::max(wanted, 1.0)));
    // Voxel count the grid make_grid builds at `n` voxels on the longest axis.
    const auto bytes_at = [&](int n) {
        const double voxel = longest / static_cast<double>(n);
        double count = 1.0;
        for (int axis = 0; axis < 3; ++axis) {
            count *= std::max(1.0, std::ceil(extent[axis] / voxel));
        }
        return count * kBytesPerVoxel;
    };
    while (resolution > kAutoResolutionFloor && bytes_at(resolution) > kVolumeMemoryBudget) {
        resolution = std::max(kAutoResolutionFloor, static_cast<int>(resolution * 0.95));
    }
    return std::max(resolution, kAutoResolutionFloor);
}

std::pair<Eigen::Vector3d, Eigen::Vector3d> build_model_bbox(const Chunk& chunk,
                                                             const std::string& source_data) {
    std::vector<Eigen::Vector3d> points;
    if (source_data == "point_cloud") {
        points = chunk.point_cloud().points;
        // "tie_points" and "depth_maps" both bound the volume by the tracks.
    } else {
        for (const Track& track : chunk.tie_points().tracks) {
            if (track.point.has_value()) {
                points.push_back(*track.point);
            }
        }
    }
    return compute_bbox(std::move(points));
}

// -- validated parameter bundle ----------------------------------------------

namespace {

/// The validated choice of `interpolation`.
enum class Interpolation { Disabled, Enabled, Extrapolated };

/// The validated choice of `source_data`.
enum class SourceData { DepthMaps, PointCloud, TiePoints };

/// Everything apply() needs, resolved once so the stage helpers take plain
/// values rather than the raw Params.
struct ResolvedOptions {
    SourceData source = SourceData::DepthMaps;
    Interpolation interpolation = Interpolation::Enabled;
    std::int64_t volume_resolution = 0;  ///< 0 = automatic
    std::string face_count = "medium";
    std::int64_t face_count_custom = kFaceCountCustomDefault;
    bool vertex_colors = true;
    bool vertex_confidence = true;
    bool height_field = false;
    double height_field_resolution = 0.0;
    double max_height_spread = 0.5;
    /// ooc_functional: "tv" keeps the TV-L1 histogram fusion; the others run the
    /// quadratic-data functional solver on the fused median field.
    bool alternative_functional = false;
    meshing::FunctionalOptions functional;
    bool graph_cuts = false;  ///< algorithm "graph_cuts" (opt-in)
    meshing::GraphCutsOptions graph_cuts_options;
    bool volumetric_masks = false;
    std::int64_t mask_carve_dilation = 0;
    std::int64_t min_carve_votes = 2;
    /// out_of_core: "auto", "off" or "on" -- the brick-streamed TV-L1 path.
    std::string out_of_core = "auto";
    bool ooc_tgv_mesh = false;  ///< extract with adaptive_cubes (opt-in)
    std::int64_t ooc_tgv_level = 0;
    std::int64_t ooc_block_voxels = 64;
    /// resume: keep the out-of-core volumes in a resumable folder (see Checkpoint).
    bool resume = false;
    std::uint64_t params_hash = 0;  ///< params_fingerprint of the run, for the folder name
};

/// The depth maps whose camera exists and is enabled, together with the pose
/// and scaled calibration each contributes. Shared by the volume builder and
/// the vertex colourizer so both see exactly the same views.
struct FusionViewSet {
    std::vector<meshing::FusionView> views;      ///< for tv_l1_fusion
    /// The set the views were collected from (borrowed; outlives this struct).
    const DepthMapReader* reader = nullptr;
    /// Camera id of each view's map, parallel to views. A map is fetched from
    /// `reader` one at a time through MapView, so a store-backed set is never
    /// held whole.
    std::vector<std::int32_t> camera_ids;
    /// Each view's map when the reader holds it in memory (no copy), else null.
    /// The TV-L1 sweep needs every map resident at once, so it needs these.
    std::vector<const DepthMap*> maps;           ///< parallel to views
    std::vector<Calibration> calibrations;       ///< parallel to views (scaled)
    std::vector<Eigen::Matrix3d> rotations;      ///< parallel to views
    std::vector<Eigen::Vector3d> translations;   ///< parallel to views
};

/// Collect every depth map whose camera exists and is enabled (the same filter
/// BuildDepthMaps / BuildPointCloud apply), resolving the mesh-volume pose and
/// the scaled calibration for each.
FusionViewSet collect_fusion_views(const Chunk& chunk, const DepthMapReader& reader) {
    std::unordered_map<std::int32_t, const Camera*> camera_by_id;
    for (const Camera& camera : chunk.cameras()) {
        camera_by_id[camera.id] = &camera;
    }
    FusionViewSet set;
    set.reader = &reader;
    for (const DepthMapInfo& map : reader.maps()) {
        const auto it = camera_by_id.find(map.camera_id);
        if (it == camera_by_id.end() || !it->second->enabled) {
            continue;  // camera gone, or not aligned: its map is stale
        }
        const Camera& camera = *it->second;
        if (camera.sensor_id < 0 ||
            camera.sensor_id >= static_cast<std::int32_t>(chunk.sensors().size())) {
            throw ValueError("BuildModel: camera " + std::to_string(map.camera_id) +
                             " has no sensor");
        }
        const Calibration calibration = scaled_calibration(
            sensor_pipeline_calibration(effective_sensor(chunk, camera)),
            map.downscale);

        meshing::FusionView view;
        view.map = reader.borrow_map(map.camera_id);
        view.calibration = calibration;
        view.R = pose_R(camera.pose);
        view.t = pose_t(camera.pose);

        set.maps.push_back(view.map);
        set.camera_ids.push_back(map.camera_id);
        set.calibrations.push_back(calibration);
        set.rotations.push_back(view.R);
        set.translations.push_back(view.t);
        set.views.push_back(std::move(view));
    }
    return set;
}

/// Carve the masked objects out of the fused volume (volumetric_masks).
void carve_volume_with_masks(const Chunk& chunk, const FusionViewSet& set,
                             meshing::VolumeResult& volume, const ResolvedOptions& resolved,
                             const Progress& progress) {
    std::vector<meshing::MaskedView> views;
    views.reserve(set.views.size());
    std::size_t masked_views = 0;
    for (std::size_t v = 0; v < set.views.size(); ++v) {
        meshing::MaskedView view;
        view.map = set.maps[v];
        view.calibration = set.calibrations[v];
        view.R = set.rotations[v];
        view.t = set.translations[v];
        view.mask = chunk.find_mask(set.camera_ids[v]);
        if (view.mask != nullptr) {
            ++masked_views;
        }
        views.push_back(std::move(view));
    }
    if (masked_views == 0) {
        log(LogLevel::Info) << "BuildModel: volumetric_masks is set but no camera has a mask";
        return;
    }
    meshing::VolumetricMaskOptions options;
    options.dilation = static_cast<int>(resolved.mask_carve_dilation);
    options.min_votes = static_cast<int>(resolved.min_carve_votes);
    const meshing::VolumetricMaskResult carved = meshing::carve_masked_volume(
        volume, views, options, [&](double fraction) { progress.update("build_volume", fraction); });
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "BuildModel: volumetric masks carved " << carved.carved
                            << " voxels (" << carved.kept_by_support
                            << " kept by measured support) from " << masked_views << " masks";
    }
}

/// The grid resolution to build with: the explicit volume_resolution, or (0)
/// the automatic choice for this box and depth-map footprint.
std::int64_t resolve_volume_resolution(const ResolvedOptions& resolved,
                                       const Eigen::Vector3d& bbox_min,
                                       const Eigen::Vector3d& bbox_max, double footprint) {
    if (resolved.volume_resolution > 0) {
        return resolved.volume_resolution;
    }
    const int chosen = choose_auto_volume_resolution(bbox_max - bbox_min, footprint);
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "BuildModel: automatic volume_resolution " << chosen
                            << " (median pixel footprint " << footprint << ")";
    }
    return chosen;
}

/// The median over the usable maps of (median valid depth / focal length): the
/// world-space footprint of one depth-map pixel. 0 when no map yields one.
double median_pixel_footprint(const FusionViewSet& set) {
    std::vector<double> per_map;
    for (std::size_t i = 0; i < set.camera_ids.size(); ++i) {
        const MapView view(*set.reader, set.camera_ids[i]);
        const DepthMap& map = *view;
        const double focal = set.calibrations[i].f;
        if (!(focal > 0.0) || map.depths.empty()) {
            continue;
        }
        const std::size_t stride =
            std::max<std::size_t>(1, map.depths.size() / kFootprintSamplesPerMap);
        std::vector<double> depths;
        for (std::size_t p = 0; p < map.depths.size(); p += stride) {
            const double depth = static_cast<double>(map.depths[p]);
            if (depth > 0.0 && std::isfinite(depth)) {
                depths.push_back(depth);
            }
        }
        if (depths.empty()) {
            continue;
        }
        std::sort(depths.begin(), depths.end());
        per_map.push_back(percentile(depths, 0.5) / focal);
    }
    if (per_map.empty()) {
        return 0.0;
    }
    std::sort(per_map.begin(), per_map.end());
    return percentile(per_map, 0.5);
}

/// Bytes a depth map of the given size occupies in memory: depth (4), normals
/// (12), confidence (4) and the provenance byte.
std::uint64_t resident_map_bytes(int width, int height) {
    return static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height) * 21ULL;
}

/// Holds the budget reservation for materialised depth maps for as long as the
/// maps live, and releases it with them.
struct ResidentMaps {
    std::vector<DepthMap> maps;
    core::BudgetPermit permit;
};

/// Reads every map of `set` that the reader does not hold in memory (a
/// store-backed set) into memory and points the set's views at the copies. The
/// bytes are reserved first; when the reservation cannot be made the call throws
/// a BudgetError that names the size and the alternatives.
ResidentMaps materialise_stored_maps_impl(FusionViewSet& set, const Progress& progress) {
    ResidentMaps out;
    std::uint64_t bytes = 0;
    std::size_t missing = 0;
    for (std::size_t i = 0; i < set.maps.size(); ++i) {
        if (set.maps[i] != nullptr) {
            continue;
        }
        const DepthMapInfo* info = set.reader->info(set.camera_ids[i]);
        if (info == nullptr) {
            throw ValueError("BuildModel: depth map for camera " +
                             std::to_string(set.camera_ids[i]) + " is missing");
        }
        bytes += resident_map_bytes(info->width, info->height);
        ++missing;
    }
    if (missing == 0) {
        return out;
    }
    core::MemoryBudget* budget = core::current_budget();
    if (budget == nullptr) {
        budget = &core::MemoryBudget::global();
    }
    try {
        out.permit = budget->reserve(bytes, progress, std::chrono::seconds(10));
    } catch (const core::BudgetError& e) {
        const double mib = static_cast<double>(bytes) / (1024.0 * 1024.0);
        throw core::BudgetError(
            "BuildModel: TV-L1 depth-map fusion needs all " + std::to_string(missing) +
            " depth maps in memory (about " + std::to_string(static_cast<std::uint64_t>(mib)) +
            " MiB), but they are stored on disk and the memory limit does not allow loading "
            "them (" + e.what() + "). Rebuild the depth maps with depth_storage \"memory\" and "
            "a larger memory limit, or build the model from the point cloud or as a height "
            "field instead.",
            bytes, budget->limit());
    }
    out.maps.reserve(missing);
    for (std::size_t i = 0; i < set.maps.size(); ++i) {
        if (set.maps[i] != nullptr) {
            continue;
        }
        out.maps.push_back(set.reader->read_map(set.camera_ids[i]));
        set.maps[i] = &out.maps.back();
        set.views[i].map = &out.maps.back();
    }
    return out;
}

/// Build the volume from the depth maps by TV-L1 fusion.
meshing::VolumeResult build_volume_from_depth_maps(const Chunk& chunk,
                                                   const Eigen::Vector3d& bbox_min,
                                                   const Eigen::Vector3d& bbox_max,
                                                   const ResolvedOptions& resolved,
                                                   const Progress& progress,
                                                   std::int64_t resolution) {
    const std::unique_ptr<DepthMapReader> reader = DepthMapReader::for_chunk(chunk);
    FusionViewSet set = collect_fusion_views(chunk, *reader);
    if (set.views.empty()) {
        throw ValueError("No depth maps");
    }
    // The TV-L1 sweep revisits every map for every voxel block, so it needs all
    // of them resident at once. A set kept on disk is therefore read into memory
    // for the duration of the fusion, under a reservation from the memory budget
    // so a set that does not fit is refused with a clear message rather than
    // allowed to exhaust the machine.
    const ResidentMaps resident = materialise_stored_maps_impl(set, progress);
    (void)resident;  // owns the maps (and the reservation) the views now point into
    meshing::TvFusionOptions options;
    options.max_resolution = static_cast<int>(resolution);
    // Device path with an automatic per-build CPU fallback (M10). The GPU run
    // differs from the CPU only in arithmetic precision (float32 vs double) and
    // in stopping at a settle threshold; see LIMITATIONS.md. The alternative
    // functionals (ooc_functional other than "tv") run on the CPU.
    meshing::VolumeResult volume =
        resolved.alternative_functional
            ? meshing::functional_fusion(set.views, bbox_min, bbox_max, options,
                                         resolved.functional)
            : meshing::tv_l1_fusion_device(set.views, bbox_min, bbox_max, options);
    if (resolved.volumetric_masks) {
        carve_volume_with_masks(chunk, set, volume, resolved, progress);
    }
    return volume;
}

/// The decimation target for a surface of `extracted_faces` faces.
std::size_t face_target(const ResolvedOptions& resolved, std::size_t extracted_faces) {
    if (resolved.face_count == "low") {
        return static_cast<std::size_t>(static_cast<double>(extracted_faces) * kFaceCountLow);
    }
    if (resolved.face_count == "medium") {
        return static_cast<std::size_t>(static_cast<double>(extracted_faces) * kFaceCountMedium);
    }
    if (resolved.face_count == "high") {
        return static_cast<std::size_t>(static_cast<double>(extracted_faces) * kFaceCountHigh);
    }
    return static_cast<std::size_t>(resolved.face_count_custom);  // "custom"
}

std::atomic<std::uint64_t> g_out_of_core_runs{0};

/// How the depth-map volume will be built.
struct DepthFusionPlan {
    bool out_of_core = false;
    std::int64_t resolution = 0;
    std::string reason;
};

/// Share of the memory budget the in-memory volume may predict to before
/// out_of_core "auto" switches to the brick-streamed path.
constexpr double kAutoOutOfCoreShare = 0.25;

/// Choose the resolution and the path (in-memory or brick-streamed) for the
/// depth-map volume.
DepthFusionPlan plan_depth_fusion(const Chunk& chunk, const DepthMapReader& reader,
                                  const Eigen::Vector3d& bbox_min,
                                  const Eigen::Vector3d& bbox_max,
                                  const ResolvedOptions& resolved) {
    const FusionViewSet set = collect_fusion_views(chunk, reader);
    if (set.views.empty()) {
        throw ValueError("No depth maps");
    }
    DepthFusionPlan plan;
    plan.resolution = resolve_volume_resolution(resolved, bbox_min, bbox_max,
                                                median_pixel_footprint(set));
    const bool eligible = !resolved.alternative_functional && !resolved.volumetric_masks &&
                          !resolved.ooc_tgv_mesh;
    if (resolved.out_of_core == "off" || !eligible) {
        plan.reason = resolved.out_of_core == "off" ? "out_of_core is off"
                                                    : "the options need the in-memory volume";
        return plan;
    }
    if (resolved.out_of_core == "on") {
        plan.out_of_core = true;
        plan.reason = "out_of_core is on";
        return plan;
    }
    // auto: the in-memory estimate against a quarter of the active budget.
    core::MemoryBudget* budget = core::current_budget();
    if (budget == nullptr) {
        budget = &core::MemoryBudget::global();
    }
    const GridSpec grid = make_grid(bbox_min, bbox_max, static_cast<int>(plan.resolution));
    double estimate = static_cast<double>(grid.size()) * kBytesPerVoxel;
    for (std::size_t i = 0; i < set.maps.size(); ++i) {
        if (set.maps[i] != nullptr) {
            continue;
        }
        const DepthMapInfo* info = reader.info(set.camera_ids[i]);
        if (info != nullptr) {
            estimate += static_cast<double>(resident_map_bytes(info->width, info->height));
        }
    }
    const std::uint64_t limit = budget->limit();
    if (limit != 0 && estimate > kAutoOutOfCoreShare * static_cast<double>(limit)) {
        plan.out_of_core = true;
        plan.reason = "the in-memory estimate of " +
                      std::to_string(static_cast<std::uint64_t>(estimate / (1024.0 * 1024.0))) +
                      " MiB exceeds a quarter of the " +
                      std::to_string(limit / (1024ULL * 1024ULL)) + " MiB memory budget";
    } else {
        plan.reason = "the in-memory estimate fits the memory budget";
    }
    return plan;
}

/// The mesh of the depth maps by brick-streamed TV-L1 fusion and extraction.
Mesh build_mesh_out_of_core(const Document& document, const Chunk& chunk,
                            const DepthMapReader& reader, const Eigen::Vector3d& bbox_min,
                            const Eigen::Vector3d& bbox_max, std::int64_t resolution,
                            const ResolvedOptions& resolved, const Progress& progress) {
    const FusionViewSet set = collect_fusion_views(chunk, reader);
    std::vector<meshing::BrickCamera> cameras;
    cameras.reserve(set.views.size());
    for (std::size_t i = 0; i < set.views.size(); ++i) {
        meshing::BrickCamera camera;
        camera.camera_id = set.camera_ids[i];
        camera.calibration = set.calibrations[i];
        camera.R = set.rotations[i];
        camera.t = set.translations[i];
        cameras.push_back(std::move(camera));
    }
    const meshing::TvFusionOptions defaults;
    meshing::OocFusionOptions options;
    options.resolution = static_cast<int>(resolution);
    options.truncation_voxels = defaults.truncation_voxels;
    options.front_band = defaults.front_band;
    options.pixel_step = defaults.pixel_step;
    options.lambda = defaults.lambda;
    options.iterations = defaults.iterations;
    switch (resolved.interpolation) {
        case Interpolation::Disabled:
            options.mask_radius = 1;
            break;
        case Interpolation::Enabled:
            options.mask_radius = 1 + kInterpolationDilateVoxels;
            break;
        case Interpolation::Extrapolated:
        default:
            options.mask_radius = -1;
            break;
    }
    options.project_path = document.path();
    // A resumable run keeps its volumes in a folder of its own and records the
    // finished phases in a progress file there; both go when the surface exists.
    std::optional<ScratchDir> resume_scratch;
    std::optional<Checkpoint> checkpoint;
    if (resolved.resume) {
        resume_scratch.emplace(open_resume_scratch(document.path(), "BuildModel",
                                                   resolved.params_hash, chunk.id()));
        checkpoint.emplace(resume_scratch->path(), "BuildModel", resolved.params_hash,
                           chunk_input_hash(chunk));
        options.checkpoint = &*checkpoint;
        options.resume_root = resume_scratch->path();
        if (checkpoint->resumed()) {
            log(LogLevel::Info) << "BuildModel: resuming an interrupted out-of-core run ("
                                << checkpoint->unit_count() << " recorded step(s))";
        }
    }
    core::MemoryBudget* budget = core::current_budget();
    if (budget == nullptr) {
        budget = &core::MemoryBudget::global();
    }
    g_out_of_core_runs.fetch_add(1);
    meshing::OocSurface surface =
        meshing::fuse_out_of_core(reader, cameras, bbox_min, bbox_max, options, *budget, progress);
    if (checkpoint) {
        checkpoint->finish();
        resume_scratch->discard();
    }
    progress.update("build_volume", 1.0);
    progress.update("extract_surface", 0.5);

    meshing::OocFinishOptions finish;
    finish.small_component_fraction = kRemoveSmallFraction;
    finish.memory_bytes = budget->limit() == 0 ? 0 : budget->available_bytes();
    const std::size_t extracted = surface.mesh.faces.size();
    meshing::OocMeshStats stats;
    Mesh mesh = meshing::finish_out_of_core_surface(
        std::move(surface),
        [&](std::size_t faces) { return face_target(resolved, faces); }, finish, &stats);
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "BuildModel: out-of-core extraction visited " << stats.bricks
                            << " bricks, " << extracted << " faces extracted, "
                            << (stats.per_brick_decimation ? "decimated brick by brick"
                                                           : "decimated as one mesh");
    }
    if (mesh.empty()) {
        throw ValueError("BuildModel: the reconstruction volume produced no surface; "
                         "try a larger volume_resolution or a different source_data");
    }
    return mesh;
}

/// The triangulated tie points as a point cloud with outward normals: a plane
/// fit per point, oriented towards the first camera that observed it. Feeds the
/// same screened Poisson stage as the dense cloud.
PointCloud tie_point_cloud(const Chunk& chunk) {
    std::unordered_map<std::int32_t, Eigen::Vector3d> centres;
    for (const Camera& camera : chunk.cameras()) {
        if (camera.enabled) {
            centres[camera.id] = -pose_R(camera.pose).transpose() * pose_t(camera.pose);
        }
    }
    PointCloud cloud;
    for (const Track& track : chunk.tie_points().tracks) {
        if (!track.point.has_value()) {
            continue;
        }
        cloud.points.push_back(*track.point);
        std::int32_t camera_id = -1;
        for (const Observation& observation : track.observations) {
            if (centres.count(observation.camera_id) != 0) {
                camera_id = observation.camera_id;
                break;
            }
        }
        cloud.source_camera.push_back(camera_id);
    }
    cloud::NormalOptions options;
    options.camera_centres = std::move(centres);
    cloud::calculate_normals(cloud, options);
    return cloud;
}

/// Build the volume from a point cloud by screened Poisson reconstruction; the
/// cloud must carry outward normals.
meshing::VolumeResult build_volume_from_point_cloud(const PointCloud& cloud,
                                                    const Eigen::Vector3d& bbox_min,
                                                    const Eigen::Vector3d& bbox_max,
                                                    const ResolvedOptions& resolved,
                                                    double footprint) {
    if (cloud.points.empty()) {
        throw ValueError("No point cloud");
    }
    if (cloud.normals.size() != cloud.points.size()) {
        throw ValueError("BuildModel: the point cloud has no normals; screened Poisson "
                         "reconstruction needs them (run BuildPointCloud first)");
    }
    meshing::PoissonOptions options;
    options.max_resolution = static_cast<int>(
        resolve_volume_resolution(resolved, bbox_min, bbox_max, footprint));
    return meshing::screened_poisson(cloud, bbox_min, bbox_max, options);
}

/// Resolve the mask handed to marching tetrahedra from the interpolation mode.
/// Returns a pointer to storage that outlives the call (or nullptr for
/// "extrapolated", which keeps every extracted face).
const std::vector<std::uint8_t>* resolve_mask(const meshing::VolumeResult& volume,
                                              Interpolation interpolation,
                                              std::vector<std::uint8_t>& scratch) {
    switch (interpolation) {
        case Interpolation::Disabled:
            return &volume.observed;
        case Interpolation::Enabled:
            scratch = dilate_observed(volume.observed, volume.field.spec);
            return &scratch;
        case Interpolation::Extrapolated:
        default:
            return nullptr;
    }
}

/// Extract the surface, drop small components, decimate to the face target and
/// compact the vertex arrays. Returns the cleaned mesh.
/// Drop small components, decimate to the face target and compact the vertex
/// arrays of an extracted surface (shared by every meshing algorithm).
void clean_extracted(Mesh& mesh, const ResolvedOptions& resolved) {
    remove_small_components(mesh, kRemoveSmallFraction);

    const std::size_t target = face_target(resolved, mesh.faces.size());

    // Never decimate up: a target above the extracted count is already met.
    if (target < mesh.faces.size()) {
        DecimateOptions options;
        options.target_faces = target;
        options.preserve_boundary = true;
        decimate_quadric(mesh, options);
    }
    remove_unreferenced_vertices(mesh);
}

Mesh extract_and_clean(const meshing::VolumeResult& volume, const ResolvedOptions& resolved) {
    std::vector<std::uint8_t> scratch;
    const std::vector<std::uint8_t>* mask = resolve_mask(volume, resolved.interpolation, scratch);

    Mesh mesh;
    if (resolved.ooc_tgv_mesh) {
        meshing::AdaptiveCubesOptions cubes;
        cubes.iso = volume.iso;
        cubes.level = static_cast<int>(resolved.ooc_tgv_level);
        cubes.block_cubes = static_cast<int>(resolved.ooc_block_voxels);
        mesh = meshing::adaptive_cubes_extract(volume.field, mask, cubes);
    } else {
        mesh = extract_isosurface(volume.field, volume.iso, mask);
    }
    if (mesh.empty()) {
        throw ValueError("BuildModel: the reconstruction volume produced no surface; "
                         "try a larger volume_resolution or a different source_data");
    }
    clean_extracted(mesh, resolved);
    return mesh;
}

/// Pack a calibration's kCalibrationParamCount doubles in the order
/// try_project_point expects.
void pack_calibration(const Calibration& calibration, double* params) {
    params[0] = calibration.f;
    params[1] = calibration.cx;
    params[2] = calibration.cy;
    params[3] = calibration.b1;
    params[4] = calibration.b2;
    params[5] = calibration.k1;
    params[6] = calibration.k2;
    params[7] = calibration.k3;
    params[8] = calibration.k4;
    params[9] = calibration.p1;
    params[10] = calibration.p2;
    params[11] = calibration.p3;
    params[12] = calibration.p4;
}

/// Colour every vertex from the source images and count its supporting views.
///
/// A view supports a vertex when the vertex projects inside the depth map, the
/// map has a valid depth there, and the vertex's camera-frame distance agrees
/// with that depth to within kColourDepthTolerance (the occlusion / silhouette
/// guard). The colour is sampled from the FULL-RESOLUTION image. Vertices no
/// view supports get kUnseenColour and zero confidence.
void colour_vertices(const Document& document, const Chunk& chunk, const FusionViewSet& set,
                     Mesh& mesh) {
    const std::size_t vertex_count = mesh.vertices.size();
    if (vertex_count == 0 || set.views.empty()) {
        return;
    }

    // Pre-pack each view's calibration parameters for the inner loop.
    std::vector<std::array<double, kCalibrationParamCount>> params(set.views.size());
    for (std::size_t v = 0; v < set.views.size(); ++v) {
        pack_calibration(set.calibrations[v], params[v].data());
    }

    std::vector<Eigen::Vector3d> accum(vertex_count, Eigen::Vector3d::Zero());
    std::vector<std::uint32_t> support(vertex_count, 0U);

    const std::size_t view_count = set.views.size();
    const Eigen::Vector3d* vertices = mesh.vertices.data();

    // View-outer: each view's full-resolution photo is decoded, sampled for
    // every vertex and released before the next is loaded, so one photo (not
    // every camera's) is resident. Per vertex the integer-valued channel sums
    // and the support count accumulate over views in the same view order as a
    // vertex-outer loop, so the result is identical.
    for (std::size_t v = 0; v < view_count; ++v) {
        const std::int32_t camera_id = set.camera_ids[v];
        const Camera* camera = nullptr;
        for (const Camera& candidate : chunk.cameras()) {
            if (candidate.id == camera_id) {
                camera = &candidate;
                break;
            }
        }
        if (camera == nullptr) {
            throw ValueError("BuildModel: camera " + std::to_string(camera_id) +
                             " has no linked frame to colour from");
        }
        const Image image = load_camera_image(document, chunk, *camera);
        const MapView map_view(*set.reader, camera_id);
        const DepthMap& map = *map_view;
        const int ds = map.downscale;
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (std::int64_t vi = 0; vi < static_cast<std::int64_t>(vertex_count); ++vi) {
            const std::size_t index = static_cast<std::size_t>(vi);
            const Eigen::Vector3d& world = vertices[index];
            const Eigen::Vector3d cam = set.rotations[v] * world + set.translations[v];
            if (!(cam.z() > kProjectZEpsilon)) {
                continue;  // at or behind the image plane for a Frame sensor
            }
            const double p_cam[3] = {cam.x(), cam.y(), cam.z()};
            double pixel[2] = {0.0, 0.0};
            if (!try_project_point<double>(set.calibrations[v].type, map.width, map.height,
                                           params[v].data(), p_cam, pixel)) {
                continue;
            }
            const double u = pixel[0];
            const double w = pixel[1];
            if (u < 0.0 || w < 0.0 || u >= static_cast<double>(map.width) ||
                w >= static_cast<double>(map.height)) {
                continue;  // projects outside this depth map
            }
            const int mu = static_cast<int>(std::floor(u));
            const int mv = static_cast<int>(std::floor(w));
            const double depth =
                static_cast<double>(map.depths[static_cast<std::size_t>(mv) *
                                                    static_cast<std::size_t>(map.width) +
                                                static_cast<std::size_t>(mu)]);
            if (!(depth > 0.0)) {
                continue;  // no depth here
            }
            const double distance = cam.norm();
            if (std::abs(distance - depth) / depth >= kColourDepthTolerance) {
                continue;  // occluded, or a silhouette mismatch
            }

            // Full-resolution pixel: the depth-map pixel (mu, mv) covers the
            // full-res block starting at (mu * ds, mv * ds) (calibration comment:
            // full-res u = depth-map u' * ds).
            const int fx = mu * ds;
            const int fy = mv * ds;
            if (fx < 0 || fy < 0 || fx >= image.width() || fy >= image.height()) {
                continue;
            }
            accum[index].x() += static_cast<double>(image.at(fx, fy, 0));
            accum[index].y() += static_cast<double>(image.at(fx, fy, image.channels() > 1 ? 1 : 0));
            accum[index].z() += static_cast<double>(image.at(fx, fy, image.channels() > 2 ? 2 : 0));
            ++support[index];
        }
    }

    // The extraction / decimation stages leave the attribute vectors empty, so
    // they are sized here before the accumulate loop writes into them.
    mesh.colours.assign(vertex_count * 3, kUnseenColour);
    mesh.confidence.assign(vertex_count, 0.0F);
    for (std::size_t i = 0; i < vertex_count; ++i) {
        const std::uint32_t seen = support[i];
        if (seen == 0U) {
            continue;  // leave the unseen colour / zero confidence in place
        }
        const double inverse = 1.0 / static_cast<double>(seen);
        mesh.colours[i * 3 + 0] = static_cast<std::uint8_t>(
            std::lround(accum[i].x() * inverse));
        mesh.colours[i * 3 + 1] = static_cast<std::uint8_t>(
            std::lround(accum[i].y() * inverse));
        mesh.colours[i * 3 + 2] = static_cast<std::uint8_t>(
            std::lround(accum[i].z() * inverse));
        mesh.confidence[i] = static_cast<float>(seen);
    }
}

}  // namespace

void BuildModelTask::declare_params(Params& params) const {
    // Names follow Metashape's public Python API; the value sets and
    // presets are ours.
    ParamSpec source_data{"source_data", ParamType::String, std::string("depth_maps"),
                          "Source: \"depth_maps\" (TV-L1 fusion), \"point_cloud\" (screened "
                          "Poisson, needs cloud normals) or \"tie_points\" (screened Poisson "
                          "on the triangulated tie points)."};
    source_data.choices = {"depth_maps", "point_cloud", "tie_points"};
    params.declare(source_data);

    ParamSpec surface_type{"surface_type", ParamType::String, std::string("arbitrary"),
                           "Surface class: \"arbitrary\" (general) or \"height_field\" (one "
                           "height per grid cell; ignores volume_resolution, interpolation "
                           "and face_count)."};
    surface_type.choices = {"arbitrary", "height_field"};
    params.declare(surface_type);

    ParamSpec height_field_resolution{
        "height_field_resolution", ParamType::Float, 0.0,
        "Grid cell size of a height field in plane units; 0 derives it from the source "
        "spacing."};
    height_field_resolution.minimum = 0.0;
    params.declare(height_field_resolution);

    ParamSpec algorithm{"algorithm", ParamType::String, std::string("auto"),
                        "Meshing algorithm: \"auto\" (depth maps: TV-L1 fusion; point cloud and "
                        "tie points: screened Poisson), \"poisson\" (point_cloud or "
                        "tie_points), \"tvg\" (depth_maps) or \"graph_cuts\" (Delaunay "
                        "tetrahedralisation labelled by a visibility min-cut; needs a "
                        "point_cloud or tie_points source with normals)."};
    algorithm.choices = {"auto", "poisson", "tvg", "graph_cuts"};
    params.declare(algorithm);

    ParamSpec graph_cuts_max_points{
        "graph_cuts_max_points", ParamType::Int, std::int64_t{2000000},
        "Graph cuts: more points than this are subsampled uniformly."};
    graph_cuts_max_points.minimum = 4;
    params.declare(graph_cuts_max_points);

    ParamSpec graph_cuts_smoothness{
        "graph_cuts_smoothness", ParamType::Float, 0.05,
        "Graph cuts: per-facet surface-area cost, in units of one visibility ray."};
    graph_cuts_smoothness.minimum = 0.0;
    params.declare(graph_cuts_smoothness);

    ParamSpec graph_cuts_weak_support{
        "graph_cuts_weak_support", ParamType::Float, 0.05,
        "Graph cuts: inside prior of cells no ray crossed (keeps weakly supported "
        "surfaces), in units of one visibility ray."};
    graph_cuts_weak_support.minimum = 0.0;
    params.declare(graph_cuts_weak_support);

    ParamSpec max_height_spread{
        "max_height_spread", ParamType::Float, 0.5,
        "Height field: a cell whose samples span more than this takes its highest "
        "sample (an overhang or a wall)."};
    max_height_spread.minimum = 0.0;
    params.declare(max_height_spread);

    ParamSpec ooc_functional{
        "ooc_functional", ParamType::String, std::string("tv"),
        "Regulariser of the depth-map volume: \"tv\" (TV-L1 histogram fusion, the default), "
        "\"tikhonov\" or \"tgv\" (second-order total generalised variation) on the fused "
        "median field."};
    ooc_functional.choices = {"tikhonov", "tv", "tgv"};
    params.declare(ooc_functional);

    ParamSpec lambda_data{"functional_lambda_data", ParamType::Float, 1.0,
                          "Data-term weight of the tikhonov / tgv functional."};
    lambda_data.minimum = 0.0;
    params.declare(lambda_data);
    ParamSpec lambda_tv{"functional_lambda_tv", ParamType::Float, 0.1,
                        "Regularisation weight of the tikhonov functional."};
    lambda_tv.minimum = 0.0;
    params.declare(lambda_tv);
    ParamSpec lambda_tgv{"functional_lambda_tgv", ParamType::Float, 0.2,
                         "First-order weight alpha1 of the tgv functional (alpha0 is twice it)."};
    lambda_tgv.minimum = 0.0;
    params.declare(lambda_tgv);
    ParamSpec functional_sigma{"functional_sigma", ParamType::Float, 1.0,
                               "Noise scale of the fused field; the data weight is "
                               "functional_lambda_data / sigma^2."};
    functional_sigma.minimum = 0.0;
    params.declare(functional_sigma);

    ParamSpec interpolation{"interpolation", ParamType::String, std::string("enabled"),
                            "How far the surface may bridge unmeasured space: \"disabled\", "
                            "\"enabled\" or \"extrapolated\"."};
    interpolation.choices = {"disabled", "enabled", "extrapolated"};
    params.declare(interpolation);

    ParamSpec face_count{"face_count", ParamType::String, std::string("medium"),
                         "Decimation target: \"low\", \"medium\", \"high\" or \"custom\"."};
    face_count.choices = {"low", "medium", "high", "custom"};
    params.declare(face_count);

    ParamSpec face_count_custom{"face_count_custom", ParamType::Int, kFaceCountCustomDefault,
                                "Face target used when face_count is \"custom\"."};
    face_count_custom.minimum = std::int64_t{1};
    params.declare(face_count_custom);

    params.declare({"volumetric_masks", ParamType::Bool, false,
                    "Depth maps only: carve voxels seen through masked pixels (and not "
                    "measured by an unmasked view) out as free space, so masked objects "
                    "leave no surface. Needs masks on the cameras."});
    ParamSpec mask_carve_dilation{"mask_carve_dilation", ParamType::Int, std::int64_t{0},
                                  "volumetric_masks: grow every mask by this many "
                                  "depth-map pixels before carving."};
    mask_carve_dilation.minimum = std::int64_t{0};
    params.declare(mask_carve_dilation);
    ParamSpec min_carve_votes{"min_carve_votes", ParamType::Int, std::int64_t{2},
                              "volumetric_masks: masked rays that must pass through a voxel "
                              "before it is carved."};
    min_carve_votes.minimum = std::int64_t{1};
    params.declare(min_carve_votes);
    params.declare({"ooc_tgv_mesh", ParamType::Bool, false,
                    "Extract the volume's surface with block-streamed marching cubes "
                    "(shared-edge vertices, only blocks that cross the surface are "
                    "visited) instead of marching tetrahedra. Opt-in."});
    ParamSpec ooc_tgv_level{"ooc_tgv_level", ParamType::Int, std::int64_t{0},
                            "ooc_tgv_mesh: cube size is 2^level voxels (0 = finest)."};
    ooc_tgv_level.minimum = std::int64_t{0};
    ooc_tgv_level.maximum = std::int64_t{12};
    params.declare(ooc_tgv_level);
    ParamSpec ooc_block_voxels{"ooc_block_voxels", ParamType::Int, std::int64_t{64},
                               "ooc_tgv_mesh: cubes per block edge held in memory at once."};
    ooc_block_voxels.minimum = std::int64_t{1};
    ooc_block_voxels.maximum = std::int64_t{1024};
    params.declare(ooc_block_voxels);
    ParamSpec out_of_core{
        "out_of_core", ParamType::String, std::string("auto"),
        "Depth maps with the TV-L1 fusion: \"off\" builds the volume in memory, \"on\" "
        "streams it brick by brick through scratch files (so a volume and a depth-map set "
        "larger than memory can be meshed), and \"auto\" (the default) switches on only "
        "when the in-memory volume would exceed a quarter of the memory budget. The "
        "out-of-core path needs ooc_functional \"tv\" and no volumetric_masks or "
        "ooc_tgv_mesh; \"on\" refuses them and \"auto\" stays in memory."};
    out_of_core.choices = {"auto", "off", "on"};
    params.declare(out_of_core);
    params.declare({"resume", ParamType::Bool, false,
                    "Make an interrupted out-of-core run resumable. The histogram and solver "
                    "volumes are kept in a scratch folder named after the project, the task "
                    "and these settings, with a progress file; a cancelled or killed run "
                    "leaves them, and a later run with resume on skips the finished phases "
                    "and continues the sweeps from the last recorded block (the histogram "
                    "volume is kept until the surface is extracted, so the run uses more "
                    "scratch space). Only the out-of-core path resumes; an in-memory run "
                    "starts over. A successful run removes the folder. Off by default."});
    params.declare({"vertex_colors", ParamType::Bool, true,
                    "Colour the mesh vertices from the source images."});
    params.declare({"vertex_confidence", ParamType::Bool, true,
                    "Store a per-vertex confidence (the number of supporting views)."});

    ParamSpec volume_resolution{
        "volume_resolution", ParamType::Int, std::int64_t{0},
        "Voxels along the longest bounding-box axis. 0 = automatic: the voxel edge is about "
        "eight median depth-map pixel footprints, never fewer than 128 voxels, capped by a "
        "1.5 GB working-set budget. Explicit values are used as given."};
    volume_resolution.minimum = std::int64_t{0};
    volume_resolution.maximum = kVolumeResolutionMax;
    params.declare(volume_resolution);

    params.declare({"split_in_blocks", ParamType::Bool, false,
                    "Cut the surface into a grid of block models in the XY plane. Each "
                    "block is its own model asset, all collected in one model group."});
    ParamSpec blocks_width{"blocks_width", ParamType::Int, std::int64_t{0},
                           "Blocks along X; 0 derives the count from block_size."};
    blocks_width.minimum = std::int64_t{0};
    params.declare(blocks_width);
    ParamSpec blocks_height{"blocks_height", ParamType::Int, std::int64_t{0},
                            "Blocks along Y; 0 derives the count from block_size."};
    blocks_height.minimum = std::int64_t{0};
    params.declare(blocks_height);
    ParamSpec block_size{"block_size", ParamType::Float, 100.0,
                         "Target block edge in chunk units for an axis whose block count is 0."};
    block_size.minimum = 0.0;
    params.declare(block_size);
    ParamSpec block_overlap{"block_overlap", ParamType::Float, 0.0,
                            "Extra geometry kept beyond each block's cell. 0 makes an exact "
                            "partition whose neighbours share their boundary vertices."};
    block_overlap.minimum = 0.0;
    params.declare(block_overlap);
    params.declare({"clip_to_boundary", ParamType::Bool, false,
                    "Clip the model to the chunk's boundary shapes (accepted; has no effect "
                    "while the chunk has none)."});
    ParamSpec trimming_softness{
        "trimming_softness", ParamType::Float, 0.0,
        "0 to 1. Relaxes the open edge of the surface (vertices on its boundary move toward "
        "their neighbours' midpoint), removing a stair-stepped trim edge. 0 changes nothing."};
    trimming_softness.minimum = 0.0;
    trimming_softness.maximum = 1.0;
    params.declare(trimming_softness);

    params.declare({"label", ParamType::String, std::string{},
                    "Label for the new model asset. Empty selects \"Model <n>\". Each run "
                    "creates a new asset; the previous model keeps its own textures."});
}

std::vector<Stage> BuildModelTask::stages() const {
    return {Stage{"initialize", 0}, Stage{"build_volume", 0}, Stage{"extract_surface", 0},
            Stage{"finalize", 0}};
}

void BuildModelTask::apply(Document& document, Params& params, const Progress& progress) {
    // -- resolve and validate every parameter before touching the chunk ------
    progress.update("initialize", 0.0);
    const ResolvedOptions resolved = [&] {
        ResolvedOptions r;
        r.source = [&] {
            const std::string value = params.get_string("source_data");
            if (value == "depth_maps") {
                return SourceData::DepthMaps;
            }
            if (value == "point_cloud") {
                return SourceData::PointCloud;
            }
            if (value == "tie_points") {
                return SourceData::TiePoints;
            }
            throw ValueError("BuildModel: source_data must be one of \"depth_maps\", "
                             "\"point_cloud\", \"tie_points\" (got \"" +
                             value + "\")");
        }();
        const std::string functional = params.get_string("ooc_functional");
        if (functional == "tikhonov") {
            r.functional.kind = meshing::FunctionalKind::Tikhonov;
        } else if (functional == "tgv") {
            r.functional.kind = meshing::FunctionalKind::Tgv;
        } else if (functional != "tv") {
            throw ValueError("BuildModel: ooc_functional must be one of \"tikhonov\", \"tv\", "
                             "\"tgv\" (got \"" +
                             functional + "\")");
        }
        r.alternative_functional = functional != "tv";
        r.functional.lambda_data = params.get_float("functional_lambda_data");
        r.functional.lambda_tv = params.get_float("functional_lambda_tv");
        r.functional.lambda_tgv = params.get_float("functional_lambda_tgv");
        r.functional.sigma = params.get_float("functional_sigma");
        for (const double weight : {r.functional.lambda_data, r.functional.lambda_tv,
                                    r.functional.lambda_tgv, r.functional.sigma}) {
            if (!(weight > 0.0) || !std::isfinite(weight)) {
                throw ValueError("BuildModel: the functional_* weights must be positive");
            }
        }
        const std::string surface = params.get_string("surface_type");
        r.height_field = surface == "height_field";
        if (!r.height_field && surface != "arbitrary") {
            throw ValueError("BuildModel: surface_type must be \"arbitrary\" or \"height_field\" "
                             "(got \"" +
                             surface + "\")");
        }
        const std::string interpolation = params.get_string("interpolation");
        if (interpolation == "disabled") {
            r.interpolation = Interpolation::Disabled;
        } else if (interpolation == "enabled") {
            r.interpolation = Interpolation::Enabled;
        } else if (interpolation == "extrapolated") {
            r.interpolation = Interpolation::Extrapolated;
        } else {
            throw ValueError("BuildModel: interpolation must be one of \"disabled\", "
                             "\"enabled\", \"extrapolated\" (got \"" +
                             interpolation + "\")");
        }
        const std::string face_count = params.get_string("face_count");
        if (face_count != "low" && face_count != "medium" && face_count != "high" &&
            face_count != "custom") {
            throw ValueError("BuildModel: face_count must be one of \"low\", \"medium\", "
                             "\"high\", \"custom\" (got \"" +
                             face_count + "\")");
        }
        r.face_count = face_count;
        r.face_count_custom = params.get_int("face_count_custom");
        if (r.face_count_custom < 1) {
            throw ValueError("BuildModel: face_count_custom must be at least 1");
        }
        r.volume_resolution = params.get_int("volume_resolution");
        if ((r.volume_resolution != 0 && r.volume_resolution < kVolumeResolutionMin) ||
            r.volume_resolution > kVolumeResolutionMax) {
            throw ValueError("BuildModel: volume_resolution must be 0 (automatic) or between " +
                             std::to_string(kVolumeResolutionMin) + " and " +
                             std::to_string(kVolumeResolutionMax));
        }
        r.height_field_resolution = params.get_float("height_field_resolution");
        r.max_height_spread = params.get_float("max_height_spread");
        if (!(r.height_field_resolution >= 0.0) || !std::isfinite(r.height_field_resolution)) {
            throw ValueError("BuildModel: height_field_resolution must be zero or positive");
        }
        if (!(r.max_height_spread > 0.0) || !std::isfinite(r.max_height_spread)) {
            throw ValueError("BuildModel: max_height_spread must be positive");
        }
        const std::string algorithm = params.get_string("algorithm");
        if (algorithm != "auto" && algorithm != "poisson" && algorithm != "tvg" &&
            algorithm != "graph_cuts") {
            throw ValueError("BuildModel: algorithm must be one of \"auto\", \"poisson\", "
                             "\"tvg\", \"graph_cuts\" (got \"" +
                             algorithm + "\")");
        }
        if (algorithm == "poisson" && r.source == SourceData::DepthMaps) {
            throw ValueError("BuildModel: algorithm \"poisson\" needs source_data "
                             "\"point_cloud\" or \"tie_points\" (depth_maps use \"tvg\")");
        }
        if (algorithm == "tvg" && r.source != SourceData::DepthMaps) {
            throw ValueError("BuildModel: algorithm \"tvg\" needs source_data \"depth_maps\" "
                             "(point_cloud and tie_points use \"poisson\" or \"graph_cuts\")");
        }
        r.graph_cuts = algorithm == "graph_cuts";
        if (r.graph_cuts) {
            if (r.height_field) {
                throw ValueError("BuildModel: algorithm \"graph_cuts\" cannot build a height "
                                 "field; use surface_type \"arbitrary\"");
            }
            if (r.source == SourceData::DepthMaps) {
                throw ValueError("BuildModel: algorithm \"graph_cuts\" needs source_data "
                                 "\"point_cloud\" or \"tie_points\"");
            }
            const std::int64_t max_points = params.get_int("graph_cuts_max_points");
            if (max_points < 4) {
                throw ValueError("BuildModel: graph_cuts_max_points must be at least 4");
            }
            r.graph_cuts_options.max_points = static_cast<std::size_t>(max_points);
            r.graph_cuts_options.smoothness = params.get_float("graph_cuts_smoothness");
            r.graph_cuts_options.weak_support = params.get_float("graph_cuts_weak_support");
            if (!(r.graph_cuts_options.smoothness >= 0.0) ||
                !(r.graph_cuts_options.weak_support >= 0.0)) {
                throw ValueError("BuildModel: graph_cuts_smoothness and graph_cuts_weak_support "
                                 "must not be negative");
            }
        }
        r.volumetric_masks = params.get_bool("volumetric_masks");
        r.mask_carve_dilation = params.get_int("mask_carve_dilation");
        r.min_carve_votes = params.get_int("min_carve_votes");
        if (r.mask_carve_dilation < 0) {
            throw ValueError("BuildModel: mask_carve_dilation must not be negative");
        }
        if (r.min_carve_votes < 1) {
            throw ValueError("BuildModel: min_carve_votes must be at least 1");
        }
        if (r.volumetric_masks && (r.source != SourceData::DepthMaps || r.height_field)) {
            throw ValueError("BuildModel: volumetric_masks needs source_data \"depth_maps\" "
                             "and surface_type \"arbitrary\"");
        }
        r.ooc_tgv_mesh = params.get_bool("ooc_tgv_mesh");
        r.ooc_tgv_level = params.get_int("ooc_tgv_level");
        r.ooc_block_voxels = params.get_int("ooc_block_voxels");
        if (r.ooc_tgv_level < 0 || r.ooc_tgv_level > 12) {
            throw ValueError("BuildModel: ooc_tgv_level must be between 0 and 12");
        }
        if (r.ooc_block_voxels < 1 || r.ooc_block_voxels > 1024) {
            throw ValueError("BuildModel: ooc_block_voxels must be between 1 and 1024");
        }
        if (r.ooc_tgv_mesh && (r.height_field || r.graph_cuts)) {
            throw ValueError("BuildModel: ooc_tgv_mesh extracts a volume; it cannot be "
                             "combined with surface_type \"height_field\" or algorithm "
                             "\"graph_cuts\"");
        }
        r.out_of_core = params.get_string("out_of_core");
        if (r.out_of_core != "auto" && r.out_of_core != "off" && r.out_of_core != "on") {
            throw ValueError("BuildModel: out_of_core must be \"auto\", \"off\" or \"on\" "
                             "(got \"" +
                             r.out_of_core + "\")");
        }
        if (r.out_of_core == "on") {
            if (r.source != SourceData::DepthMaps || r.height_field || r.graph_cuts) {
                throw ValueError("BuildModel: out_of_core=\"on\" streams the TV-L1 fusion of "
                                 "depth maps; it needs source_data \"depth_maps\" and "
                                 "surface_type \"arbitrary\"");
            }
            if (r.alternative_functional || r.volumetric_masks || r.ooc_tgv_mesh) {
                throw ValueError("BuildModel: out_of_core=\"on\" does not support "
                                 "ooc_functional other than \"tv\", volumetric_masks or "
                                 "ooc_tgv_mesh; use out_of_core=\"off\"");
            }
        }
        r.resume = params.get_bool("resume");
        r.params_hash = params_fingerprint(params);
        r.vertex_colors = params.get_bool("vertex_colors");
        r.vertex_confidence = params.get_bool("vertex_confidence");
        return r;
    }();

    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("BuildModel needs an active chunk");
    }
    // Read through a CONST view throughout: the non-const legacy accessors lazily
    // create an empty asset, so a rejected run would otherwise leave a phantom
    // depth-map set or point cloud behind.
    const Chunk& source_chunk = *chunk;
    std::size_t tie_point_count = 0;
    for (const Track& track : source_chunk.tie_points().tracks) {
        if (track.point.has_value()) {
            ++tie_point_count;
        }
    }
    // Every depth-map read below goes through this reader (in-memory sets are
    // read in place; a store-backed one a map at a time).
    const std::unique_ptr<DepthMapReader> depth_reader = DepthMapReader::for_chunk(source_chunk);
    if (resolved.source == SourceData::TiePoints) {
        if (tie_point_count == 0) {
            throw ValueError("No tie points");
        }
    } else if (resolved.height_field) {
        // A height field needs only samples, not normals or a second camera.
        if (resolved.source == SourceData::DepthMaps && depth_reader->maps().empty()) {
            throw ValueError("No depth maps");
        }
        if (resolved.source == SourceData::PointCloud &&
            source_chunk.point_cloud().points.empty()) {
            throw ValueError("No point cloud");
        }
    } else if (resolved.source == SourceData::DepthMaps) {
        if (depth_reader->maps().empty()) {
            throw ValueError("No depth maps");
        }
        // The fusion needs at least two aligned cameras to bound the volume.
        std::size_t enabled = 0;
        for (const Camera& camera : chunk->cameras()) {
            if (camera.enabled) {
                ++enabled;
            }
        }
        if (enabled < 2) {
            throw ValueError("BuildModel: source_data \"depth_maps\" needs at least two "
                             "aligned cameras");
        }
    } else {
        if (source_chunk.point_cloud().points.empty()) {
            throw ValueError("No point cloud");
        }
        if (source_chunk.point_cloud().normals.size() !=
            source_chunk.point_cloud().points.size()) {
            throw ValueError("BuildModel: the point cloud has no normals; screened Poisson "
                             "reconstruction needs them (run BuildPointCloud first)");
        }
    }

    Mesh mesh;
    std::size_t extracted_faces = 0;
    if (resolved.height_field) {
        progress.update("initialize", 1.0);
        progress.update("build_volume", 0.0);
        meshing::HeightFieldOptions field_options;
        field_options.source = params.get_string("source_data");
        field_options.resolution = resolved.height_field_resolution;
        field_options.max_height_spread = resolved.max_height_spread;
        meshing::HeightFieldResult field = meshing::build_height_field(*chunk, field_options);
        mesh = std::move(field.mesh);
        extracted_faces = mesh.faces.size();
        progress.update("build_volume", 1.0);
        progress.update("extract_surface", 0.0);
        progress.update("extract_surface", 1.0);
    } else if (resolved.graph_cuts) {
        progress.update("initialize", 1.0);
        progress.update("build_volume", 0.0);
        PointCloud tie_cloud;
        const PointCloud* cloud = &source_chunk.point_cloud();
        if (resolved.source == SourceData::TiePoints) {
            tie_cloud = tie_point_cloud(source_chunk);
            cloud = &tie_cloud;
        }
        const meshing::GraphCutsInput gc_input =
            meshing::graph_cuts_input_from_cloud(source_chunk, *cloud);
        meshing::GraphCutsResult gc = meshing::graph_cuts_mesh(gc_input, resolved.graph_cuts_options);
        mesh = std::move(gc.mesh);
        progress.update("build_volume", 1.0);
        progress.update("extract_surface", 0.0);
        extracted_faces = mesh.faces.size();
        clean_extracted(mesh, resolved);
        progress.update("extract_surface", 1.0);
    } else {
        // -- bounding box: per-axis percentile of the source points ----------
        const std::pair<Eigen::Vector3d, Eigen::Vector3d> box =
            build_model_bbox(*chunk, resolved.source == SourceData::PointCloud ? "point_cloud"
                                                                               : "depth_maps");
        progress.update("initialize", 1.0);

        // -- build the volume ------------------------------------------------
        progress.update("build_volume", 0.0);
        meshing::VolumeResult volume;
        bool streamed = false;
        if (resolved.source == SourceData::DepthMaps) {
            const DepthFusionPlan plan =
                plan_depth_fusion(*chunk, *depth_reader, box.first, box.second, resolved);
            if (Log::enabled(LogLevel::Info)) {
                log(LogLevel::Info) << "BuildModel: TV-L1 fusion path "
                                    << (plan.out_of_core ? "out-of-core" : "in-memory") << " ("
                                    << plan.reason << ")";
            }
            if (plan.out_of_core) {
                mesh = build_mesh_out_of_core(document, *chunk, *depth_reader, box.first,
                                              box.second, plan.resolution, resolved, progress);
                streamed = true;
            } else {
                volume = build_volume_from_depth_maps(*chunk, box.first, box.second, resolved,
                                                      progress, plan.resolution);
            }
        } else if (resolved.source == SourceData::PointCloud) {
            // The cloud has no footprint of its own; use the depth maps' when
            // the chunk still has them (otherwise the automatic choice is 128).
            double footprint = 0.0;
            if (resolved.volume_resolution == 0 && !depth_reader->maps().empty()) {
                try {
                    footprint = median_pixel_footprint(
                        collect_fusion_views(source_chunk, *depth_reader));
                } catch (const ValueError&) {
                    footprint = 0.0;
                }
            }
            volume = build_volume_from_point_cloud(source_chunk.point_cloud(), box.first,
                                                   box.second, resolved, footprint);
        } else {
            volume = build_volume_from_point_cloud(tie_point_cloud(source_chunk), box.first,
                                                   box.second, resolved, 0.0);
        }
        progress.update("build_volume", 1.0);

        // -- extract, clean up, decimate -------------------------------------
        progress.update("extract_surface", 0.0);
        if (!streamed) {
            mesh = extract_and_clean(volume, resolved);
        }
        extracted_faces = mesh.faces.size();
        progress.update("extract_surface", 1.0);
    }

    // -- soften the trim edge (opt-in; 0 leaves the mesh untouched) ---------
    const double trimming_softness = params.get_float("trimming_softness");
    if (!(trimming_softness >= 0.0 && trimming_softness <= 1.0)) {
        throw ValueError("BuildModel: trimming_softness must be between 0 and 1");
    }
    meshing::soften_trim_boundary(mesh, trimming_softness);

    // -- colour + confidence -------------------------------------------------
    progress.update("finalize", 0.0);
    const bool has_depth_maps = !depth_reader->maps().empty();
    const bool want_attributes = resolved.vertex_colors || resolved.vertex_confidence;
    if (want_attributes && has_depth_maps) {
        const FusionViewSet set = collect_fusion_views(*chunk, *depth_reader);
        if (!set.views.empty()) {
            colour_vertices(document, *chunk, set, mesh);
        }
    }
    if (!resolved.vertex_colors) {
        mesh.colours.clear();
    }
    if (!resolved.vertex_confidence) {
        mesh.confidence.clear();
    }

    if (params.get_bool("split_in_blocks") && !mesh.faces.empty()) {
        meshing::BlockGridOptions grid;
        grid.blocks_width = static_cast<int>(params.get_int("blocks_width"));
        grid.blocks_height = static_cast<int>(params.get_int("blocks_height"));
        grid.block_size = params.get_float("block_size");
        grid.overlap = params.get_float("block_overlap");
        const std::size_t total_faces = mesh.faces.size();
        meshing::BlockSplit split = meshing::split_mesh_into_blocks(mesh, grid);
        const std::size_t block_count = split.blocks.size();
        const std::vector<std::int32_t> ids =
            meshing::install_block_model(*chunk, std::move(split), params.get_string("label"));
        progress.update("finalize", 1.0);
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "BuildModel: " << total_faces << " faces cut into "
                                << block_count << " blocks (" << ids.size() << " assets)";
        }
        return;
    }

    const std::size_t vertex_count = mesh.vertices.size();
    const std::size_t face_count = mesh.faces.size();
    // A new model asset per run: an earlier model (and the texture pages that
    // address ITS uv layout) is kept untouched.
    ModelAsset& asset = chunk->add_model(params.get_string("label"));
    *asset.data = std::move(mesh);
    progress.update("finalize", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "BuildModel: " << face_count << " faces, " << vertex_count
                            << " vertices from "
                            << params.get_string("source_data")
                            << (resolved.height_field ? " (height field)" : "")
                            << " (extracted " << extracted_faces << " faces, face_count "
                            << resolved.face_count << ") -> asset " << asset.id << " '"
                            << asset.label << "'";
    }
}

std::uint64_t build_model_out_of_core_runs() { return g_out_of_core_runs.load(); }

void reset_build_model_out_of_core_runs() { g_out_of_core_runs.store(0); }

}  // namespace alphashape

