#include "common/algorithm/elevation/dem_builder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "base/io/scratch_dir.hpp"
#include "common/algorithm/elevation/cell_fusion.hpp"
#include "common/algorithm/elevation/dem_sample_spool.hpp"
#include "common/algorithm/elevation/dem_sources.hpp"
#include "common/algorithm/elevation/tgv_tiled.hpp"
#include "common/algorithm/elevation/step_edges.hpp"
#include "common/algorithm/elevation/tgv_gpu.hpp"
#include "common/algorithm/stereo/depth_map_reader.hpp"
#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/core/budget_tile_gate.hpp"
#include "common/core/out_of_core_policy.hpp"
#include "common/tasks/checkpoint.hpp"
#include "common/io/camera_image.hpp"
#include "model/camera/calibration.hpp"
#include "model/raster/tiled_raster_store.hpp"

namespace alphashape::elevation {
namespace {

TgvOptions make_dem_smoothing_options() {
    TgvOptions options;
    options.alpha1 = 0.2;
    options.alpha0 = 0.4;  // keep the piecewise-affine ratio alpha0/alpha1 = 2
    options.lambda = 1.0;
    options.data_term = TgvDataTerm::L1;
    return options;
}

/// The validated choice of `source`.
enum class Source { DepthMaps, PointCloud, Model, TiePoints };

/// The validated choice of `interpolation`.
enum class Interpolation { Disabled, Enabled, Extrapolated };

/// The automatic-resolution rule: three significant figures, so the cell size is
/// a round-looking number derived from the sample spacing (e.g. 0.101 -> 0.101,
/// 1.2334 -> 1.23).
constexpr int kAutoResolutionDigits = 3;

Source parse_source(const std::string& value) {
    if (value == "depth_maps") {
        return Source::DepthMaps;
    }
    if (value == "point_cloud") {
        return Source::PointCloud;
    }
    if (value == "model") {
        return Source::Model;
    }
    if (value == "tie_points") {
        return Source::TiePoints;
    }
    throw ValueError("build_dem: source must be one of \"depth_maps\", \"point_cloud\", "
                     "\"model\", \"tie_points\" (got \"" +
                     value + "\")");
}

Interpolation parse_interpolation(const std::string& value) {
    if (value == "disabled") {
        return Interpolation::Disabled;
    }
    if (value == "enabled") {
        return Interpolation::Enabled;
    }
    if (value == "extrapolated") {
        return Interpolation::Extrapolated;
    }
    throw ValueError("build_dem: interpolation must be one of \"disabled\", \"enabled\", "
                     "\"extrapolated\" (got \"" +
                     value + "\")");
}

/// Weight a cell whose only samples are repaired depth pixels contributes to
/// the TGV data term, before the per-cell confidence normalisation. It is the
/// floating-point epsilon above zero: the smallest weight the solver's data term
/// still accepts, so such a cell is data but can never outweigh a cell fed by a
/// measurement (whose summed confidence is at least 1 for a measured pixel).
constexpr float kRepairedSampleConfidence = 1e-6F;

/// Upper bound on a repaired-only cell's normalised TGV weight, so it can never
/// reach the weight a measured cell carries after the median-1 normalisation
/// (measured cells normalise to about 1; this is a tenth of that). It still
/// carries data, so the solver anchors the cell instead of letting the
/// regulariser invent it.
constexpr float kRepairedCellWeightCap = 0.1F;

/// The per-map automatic-resolution signal: the ground sample distance of one
/// depth map, depth * downscale / focal, summarised by its median over the valid
/// pixels. Empty when the map has no valid pixel or a degenerate focal length.
struct DepthSamples {
    std::vector<double> per_map_gsd;  ///< one entry per map with valid pixels
};

double median_of(std::vector<double>& values) {
    if (values.empty()) {
        return 0.0;
    }
    const std::size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid),
                     values.end());
    const double hi = values[mid];
    if (values.size() % 2 == 1) {
        return hi;
    }
    const double lo =
        *std::max_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (lo + hi);
}

/// Round to `digits` significant figures (the auto-resolution contract).
double round_sig(double v, int digits) {
    if (!(v > 0.0) || !std::isfinite(v)) {
        return v;
    }
    const double magnitude = std::floor(std::log10(v));
    const double scale = std::pow(10.0, static_cast<double>(digits - 1) - magnitude);
    return std::round(v * scale) / scale;
}

Eigen::Matrix3d pose_rotation(const Transform& pose) { return pose.block<3, 3>(0, 0); }
Eigen::Vector3d pose_translation(const Transform& pose) { return pose.block<3, 1>(0, 3); }

/// Map every dense-cloud point into the plane frame, carrying its confidence
/// (1 when the cloud has no confidence vector).
void collect_point_cloud_samples(const Chunk& chunk, const SurfaceFrame& frame,
                                 SampleSpool& samples,
                                 const std::vector<std::uint8_t>& keep = {}) {
    const PointCloud& cloud = chunk.point_cloud();
    const bool has_confidence = cloud.confidence.size() == cloud.points.size();
    for (std::size_t i = 0; i < cloud.points.size(); ++i) {
        if (!keep.empty() && keep[i] == 0U) {
            continue;
        }
        const Eigen::Vector3d plane = frame.to_plane(cloud.points[i]);
        if (!std::isfinite(plane.x()) || !std::isfinite(plane.y()) || !std::isfinite(plane.z())) {
            continue;
        }
        PlaneSample s;
        s.p = Eigen::Vector2d(plane.x(), plane.y());
        s.h = plane.z();
        s.confidence = has_confidence ? cloud.confidence[i] : 1.0F;
        samples.push(s);
    }
}

/// Map every triangulated tie point into the plane frame (unit confidence).
void collect_tie_point_samples(const Chunk& chunk, const SurfaceFrame& frame,
                               SampleSpool& samples) {
    for (const Track& track : chunk.tie_points().tracks) {
        if (!track.point.has_value()) {
            continue;
        }
        const Eigen::Vector3d plane = frame.to_plane(*track.point);
        if (!std::isfinite(plane.x()) || !std::isfinite(plane.y()) || !std::isfinite(plane.z())) {
            continue;
        }
        PlaneSample s;
        s.p = Eigen::Vector2d(plane.x(), plane.y());
        s.h = plane.z();
        samples.push(s);
    }
}

/// Back-project every valid depth pixel into chunk-local space exactly as
/// stereo/fusion.cpp does (p_chunk = R^T (depth * ray - t)) and map it into the
/// plane frame. Only cameras that exist and are enabled contribute.
DepthSamples collect_depth_map_samples(const Chunk& chunk, const DepthMapReader& reader,
                                       const SurfaceFrame& frame, SampleSpool& samples) {
    DepthSamples result;
    std::unordered_map<std::int32_t, const Camera*> camera_by_id;
    for (const Camera& camera : chunk.cameras()) {
        camera_by_id[camera.id] = &camera;
    }
    for (const DepthMapInfo& info : reader.maps()) {
        const auto it = camera_by_id.find(info.camera_id);
        if (it == camera_by_id.end() || !it->second->enabled) {
            continue;  // camera gone, or not aligned: its map is stale
        }
        const Camera& camera = *it->second;
        if (camera.sensor_id < 0 ||
            camera.sensor_id >= static_cast<std::int32_t>(chunk.sensors().size())) {
            throw ValueError("build_dem: camera " + std::to_string(info.camera_id) +
                             " has no sensor");
        }
        if (info.width <= 0 || info.height <= 0 || info.downscale < 1) {
            throw ValueError("build_dem: depth map for camera " + std::to_string(info.camera_id) +
                             " has invalid dimensions");
        }
        // One map at a time: a store-backed set is assembled here and released
        // at the end of the iteration; an in-memory one is read in place.
        const MapView map_view(reader, info.camera_id);
        const DepthMap& map = *map_view;
        const std::size_t pixels =
            static_cast<std::size_t>(map.width) * static_cast<std::size_t>(map.height);
        if (map.depths.size() != pixels) {
            throw ValueError("build_dem: depth map for camera " +
                             std::to_string(map.camera_id) + " has a mismatched depth buffer");
        }
        if (!map.flags.empty() && map.flags.size() != pixels) {
            throw ValueError("build_dem: depth map for camera " +
                             std::to_string(map.camera_id) +
                             " has a mismatched provenance buffer");
        }
        const Calibration calibration = scaled_calibration(
            sensor_pipeline_calibration(effective_sensor(chunk, camera)),
            map.downscale);

        const Eigen::Matrix3d rt = pose_rotation(camera.pose).transpose();
        const Eigen::Vector3d t = pose_translation(camera.pose);
        // The full-resolution focal length in pixels: the calibration below is
        // scaled to this map's resolution, so undo the downscale. depth *
        // downscale / focal_px (the full-res focal) is the pixel's size
        // PERPENDICULAR to the optical axis; the ground footprint is that
        // divided by cos(incidence), the same rule the orthomosaic's automatic
        // resolution uses (ortho::median_ground_sample_distance). Without the
        // cosine an oblique flight is over-sampled by 1/cos(i): a 60-degree
        // camera asks for twice the cells its photographs resolve.
        const double full_focal = calibration.f * static_cast<double>(map.downscale);
        std::vector<double> footprints;
        footprints.reserve(pixels);
        for (int j = 0; j < map.height; ++j) {
            for (int i = 0; i < map.width; ++i) {
                const std::size_t idx = static_cast<std::size_t>(j) *
                                            static_cast<std::size_t>(map.width) +
                                        static_cast<std::size_t>(i);
                const float depth = map.depths[idx];
                if (!(depth > 0.0F)) {
                    continue;  // -1 sentinel and 0 both mean "no depth"
                }
                const Eigen::Vector2d centre(static_cast<double>(i) + 0.5,
                                             static_cast<double>(j) + 0.5);
                const Eigen::Vector3d ray = calibration.unproject(centre);
                const Eigen::Vector3d p_cam = static_cast<double>(depth) * ray;
                const Eigen::Vector3d local = rt * (p_cam - t);
                const Eigen::Vector3d plane = frame.to_plane(local);
                if (!std::isfinite(plane.x()) || !std::isfinite(plane.y()) ||
                    !std::isfinite(plane.z())) {
                    continue;
                }
                PlaneSample s;
                s.p = Eigen::Vector2d(plane.x(), plane.y());
                s.h = plane.z();
                s.confidence = map.confidence.empty() ? 1.0F : map.confidence[idx];
                s.repaired = !map.flags.empty() && (map.flags[idx] & kDepthRepairedFlag) != 0;
                samples.push(s);
                if (full_focal > 1e-12) {
                    // Incidence against the plane frame's up (the vertical, the
                    // normal a terrain model is written against), per pixel
                    // rather than per camera, so the ray's own tilt is included.
                    // A grazing ray loses incidence in the same 0.15 floor the
                    // ortho rule uses rather than exploding the cell.
                    const double cos_incidence = std::abs((rt * ray).z());
                    if (cos_incidence > 0.15) {
                        footprints.push_back(static_cast<double>(depth) *
                                             static_cast<double>(map.downscale) /
                                             (full_focal * cos_incidence));
                    }
                }
            }
        }
        if (!footprints.empty()) {
            result.per_map_gsd.push_back(median_of(footprints));
        }
    }
    return result;
}

/// The plane-frame triangle soup of the model source, plus its vertices.
struct ModelSamples {
    std::vector<Eigen::Vector3d> plane_vertices;  ///< parallel to chunk vertices
    std::vector<Eigen::Vector3i> faces;
};

ModelSamples collect_model_samples(const Chunk& chunk, const SurfaceFrame& frame) {
    const Mesh& mesh = chunk.model();
    ModelSamples out;
    out.plane_vertices.reserve(mesh.vertices.size());
    for (const Eigen::Vector3d& v : mesh.vertices) {
        out.plane_vertices.push_back(frame.to_plane(v));
    }
    out.faces = mesh.faces;
    return out;
}

/// The plane-frame bounding box of every sample.
struct PlaneBox {
    Eigen::Vector2d min = Eigen::Vector2d::Zero();
    Eigen::Vector2d max = Eigen::Vector2d::Zero();
};

/// The plane-frame bounding box of the samples, made robust against outliers.
///
/// A raw min/max is wrong here: depth-map back-projection produces a tail of
/// far samples (a mismatched far stereo point, a sky-keyed patch that fused at
/// the infinity clamp, an oblique camera's grazing depth), and ONE of them at
/// 10 km sets the grid extent. At the DEM's auto cell that is a grid of
/// billions of cells -- the "bad allocation" an 8 GB laptop hits on a small
/// block long before any ortho exists.
///
/// The test is a comparison, not a blind trim, so a genuine extent is never
/// narrowed:
///
///   1. the exact box (min/max) and the 0.5th-99.5th percentile box (the
///      "core", which a handful of far samples cannot move);
///   2. if the exact extent on an axis is at most kOutlierExtentRatio times the
///      core extent, there are no outliers worth handling and the EXACT bound
///      is kept -- an ordinary lattice therefore produces exactly the grid it
///      always did;
///   3. otherwise the axis is clipped to the core plus kOutlierMarginFraction
///      of the core extent on each side. On a real block the clipped box still
///      contains the whole surveyed area (the discarded samples lie beyond it
///      by construction), and the grid stays a modest multiple of the real
///      extent instead of growing to the outlier's distance.
///
/// Small sample sets skip the analysis entirely: a percentile is meaningless
/// below kMinSamplesForRobustBox, and a set that small cannot move the extent
/// far anyway. The threshold is deliberately low: the outlier tail is what
/// breaks a small block, and a 200-sample block is already enough for a 0.5th
/// percentile to be a real observation rather than a single sample.
constexpr std::size_t kMinSamplesForRobustBox = 200;
/// One-sided tail fraction used to define the inlier core.
constexpr double kExtentTailFraction = 0.005;
/// Exact extent / core extent above which an axis is treated as outlier-poisoned.
constexpr double kOutlierExtentRatio = 2.0;
/// Margin added outside the core when clipping, as a fraction of the core extent.
constexpr double kOutlierMarginFraction = 0.03;

/// The `fraction` quantile of `values` (0..1), by nth_element. `values` is
/// reordered.
double quantile(std::vector<double>& values, double fraction) {
    if (values.empty()) {
        return 0.0;
    }
    const double clamped = std::clamp(fraction, 0.0, 1.0);
    const std::size_t k = std::min(
        values.size() - 1, static_cast<std::size_t>(clamped * static_cast<double>(values.size())));
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(k),
                     values.end());
    return values[k];
}

/// What a robust box did to one axis, so the caller can tell the user.
struct ClipReport {
    bool x_clipped = false;
    bool y_clipped = false;
    double x_low = 0.0, x_high = 0.0;  ///< the exact (pre-clip) extent
    double y_low = 0.0, y_high = 0.0;
    std::size_t far_samples_x = 0;  ///< samples outside the clipped x range
    std::size_t far_samples_y = 0;
};

/// Clamp one axis of `box` to its core when the exact extent is outlier-poisoned.
/// Returns true when it clipped, and reports the pre-clip extent.
bool clip_axis(double core_lo, double core_hi, double* lo, double* hi) {
    const double core = core_hi - core_lo;
    if (!(core > 0.0) || !std::isfinite(core)) {
        return false;  // a degenerate core says nothing; leave the exact bound alone
    }
    const double margin = kOutlierMarginFraction * core;
    bool clipped = false;
    if (*lo < core_lo) {
        // Only engage when the low tail is more than "a bit" outside the core.
        if ((core_hi - *lo) > kOutlierExtentRatio * core) {
            *lo = core_lo - margin;
            clipped = true;
        }
    }
    if (*hi > core_hi) {
        if ((*hi - core_lo) > kOutlierExtentRatio * core) {
            *hi = core_hi + margin;
            clipped = true;
        }
    }
    return clipped;
}

PlaneBox samples_box(const std::vector<PlaneSample>& samples, ClipReport* report = nullptr) {
    PlaneBox box;
    box.min = samples.front().p;
    box.max = samples.front().p;
    for (const PlaneSample& s : samples) {
        box.min = box.min.cwiseMin(s.p);
        box.max = box.max.cwiseMax(s.p);
    }
    if (samples.size() < kMinSamplesForRobustBox) {
        return box;
    }

    ClipReport local;
    // Record the exact extent before clipping, for the log line.
    local.x_low = box.min.x();
    local.x_high = box.max.x();
    local.y_low = box.min.y();
    local.y_high = box.max.y();

    std::vector<double> xs;
    std::vector<double> ys;
    xs.reserve(samples.size());
    ys.reserve(samples.size());
    for (const PlaneSample& s : samples) {
        xs.push_back(s.p.x());
        ys.push_back(s.p.y());
    }
    const double x_lo = quantile(xs, kExtentTailFraction);
    const double x_hi = quantile(xs, 1.0 - kExtentTailFraction);
    const double y_lo = quantile(ys, kExtentTailFraction);
    const double y_hi = quantile(ys, 1.0 - kExtentTailFraction);

    local.x_clipped = clip_axis(x_lo, x_hi, &box.min.x(), &box.max.x());
    local.y_clipped = clip_axis(y_lo, y_hi, &box.min.y(), &box.max.y());

    // A clipped box must still be non-empty; an all-collinear cloud can make the
    // core degenerate and that has already been rejected above, but guard the
    // final result anyway so the grid can never come out inverted.
    if (!(box.max.x() > box.min.x()) || !(box.max.y() > box.min.y())) {
        return box;
    }
    if (report != nullptr && (local.x_clipped || local.y_clipped)) {
        // How many samples the clip actually discarded, per axis.
        for (const PlaneSample& s : samples) {
            local.far_samples_x += (s.p.x() < box.min.x() || s.p.x() > box.max.x()) ? 1U : 0U;
            local.far_samples_y += (s.p.y() < box.min.y() || s.p.y() > box.max.y()) ? 1U : 0U;
        }
        *report = local;
    }
    return box;
}

/// The k-th smallest (0-based) of the `axis` coordinates of every sample in
/// `spool`, found without holding the values: repeated histogram passes narrow
/// the value range to the bin that holds rank k until few enough values remain
/// to collect and select exactly. The result is the exact order statistic that
/// quantile() returns on the whole vector.
double spool_order_statistic(const SampleSpool& spool, int axis, std::size_t k, double lo,
                             double hi) {
    constexpr std::size_t kBins = 1U << 16;
    constexpr std::size_t kCollectMax = 1U << 20;
    std::size_t below = 0;  // values strictly under the current range
    for (int round = 0; round < 64; ++round) {
        if (!(hi > lo)) {
            return lo;
        }
        std::vector<std::size_t> counts(kBins, 0);
        std::vector<double> bin_min(kBins, std::numeric_limits<double>::infinity());
        std::vector<double> bin_max(kBins, -std::numeric_limits<double>::infinity());
        const double scale = static_cast<double>(kBins) / (hi - lo);
        const auto bin_of = [&](double v) {
            return std::min(kBins - 1, static_cast<std::size_t>((v - lo) * scale));
        };
        spool.for_each_chunk([&](const PlaneSample* begin, const PlaneSample* end) {
            for (const PlaneSample* it = begin; it != end; ++it) {
                const double v = it->p[axis];
                if (v < lo || v > hi) {
                    continue;
                }
                const std::size_t b = bin_of(v);
                ++counts[b];
                bin_min[b] = std::min(bin_min[b], v);
                bin_max[b] = std::max(bin_max[b], v);
            }
        });
        std::size_t target = 0;
        std::size_t before_bin = below;
        for (; target < kBins; ++target) {
            if (before_bin + counts[target] > k) {
                break;
            }
            before_bin += counts[target];
        }
        if (target >= kBins) {
            return hi;  // k beyond the data: cannot happen for k < n
        }
        if (bin_min[target] == bin_max[target]) {
            return bin_min[target];
        }
        if (counts[target] <= kCollectMax) {
            std::vector<double> values;
            values.reserve(counts[target]);
            spool.for_each_chunk([&](const PlaneSample* begin, const PlaneSample* end) {
                for (const PlaneSample* it = begin; it != end; ++it) {
                    const double v = it->p[axis];
                    if (v >= lo && v <= hi && bin_of(v) == target) {
                        values.push_back(v);
                    }
                }
            });
            std::nth_element(values.begin(),
                             values.begin() + static_cast<std::ptrdiff_t>(k - before_bin),
                             values.end());
            return values[k - before_bin];
        }
        below = before_bin;
        lo = bin_min[target];
        hi = bin_max[target];
    }
    return lo;
}

/// samples_box() for a spool: the same robust extent, computed from streamed
/// passes so no whole-cloud coordinate vector is built.
PlaneBox spool_box(const SampleSpool& spool, ClipReport* report = nullptr) {
    PlaneBox box;
    bool first = true;
    spool.for_each_chunk([&](const PlaneSample* begin, const PlaneSample* end) {
        for (const PlaneSample* it = begin; it != end; ++it) {
            if (first) {
                box.min = it->p;
                box.max = it->p;
                first = false;
            }
            box.min = box.min.cwiseMin(it->p);
            box.max = box.max.cwiseMax(it->p);
        }
    });
    const std::size_t n = spool.size();
    if (n < kMinSamplesForRobustBox) {
        return box;
    }
    ClipReport local;
    local.x_low = box.min.x();
    local.x_high = box.max.x();
    local.y_low = box.min.y();
    local.y_high = box.max.y();
    const auto rank = [n](double fraction) {
        return std::min(n - 1, static_cast<std::size_t>(std::clamp(fraction, 0.0, 1.0) *
                                                         static_cast<double>(n)));
    };
    const double x_lo = spool_order_statistic(spool, 0, rank(kExtentTailFraction),
                                              box.min.x(), box.max.x());
    const double x_hi = spool_order_statistic(spool, 0, rank(1.0 - kExtentTailFraction),
                                              box.min.x(), box.max.x());
    const double y_lo = spool_order_statistic(spool, 1, rank(kExtentTailFraction),
                                              box.min.y(), box.max.y());
    const double y_hi = spool_order_statistic(spool, 1, rank(1.0 - kExtentTailFraction),
                                              box.min.y(), box.max.y());
    local.x_clipped = clip_axis(x_lo, x_hi, &box.min.x(), &box.max.x());
    local.y_clipped = clip_axis(y_lo, y_hi, &box.min.y(), &box.max.y());
    if (!(box.max.x() > box.min.x()) || !(box.max.y() > box.min.y())) {
        return box;
    }
    if (report != nullptr && (local.x_clipped || local.y_clipped)) {
        spool.for_each_chunk([&](const PlaneSample* begin, const PlaneSample* end) {
            for (const PlaneSample* it = begin; it != end; ++it) {
                local.far_samples_x +=
                    (it->p.x() < box.min.x() || it->p.x() > box.max.x()) ? 1U : 0U;
                local.far_samples_y +=
                    (it->p.y() < box.min.y() || it->p.y() > box.max.y()) ? 1U : 0U;
            }
        });
        *report = local;
    }
    return box;
}

PlaneBox vertices_box(const std::vector<Eigen::Vector3d>& vertices) {
    PlaneBox box;
    box.min = vertices.front().head<2>();
    box.max = vertices.front().head<2>();
    for (const Eigen::Vector3d& v : vertices) {
        box.min = box.min.cwiseMin(v.head<2>());
        box.max = box.max.cwiseMax(v.head<2>());
    }
    return box;
}

/// Automatic resolution for the point-cloud / depth-map sources: the median
/// depth-map ground sample distance, or sqrt(footprint area / N) when only
/// points are available. Rounded to kAutoResolutionDigits significant figures.
double auto_resolution(const std::vector<PlaneSample>& samples,
                       const std::vector<double>& per_map_gsd) {
    if (!per_map_gsd.empty()) {
        std::vector<double> copy = per_map_gsd;
        return round_sig(median_of(copy), kAutoResolutionDigits);
    }
    const PlaneBox box = samples_box(samples);
    const double area = std::abs((box.max.x() - box.min.x()) * (box.max.y() - box.min.y()));
    const double spacing = std::sqrt(area / static_cast<double>(samples.size()));
    return round_sig(spacing, kAutoResolutionDigits);
}

/// Automatic resolution for the model source: the median edge length in the
/// plane frame. Non-finite / degenerate edges are skipped.
double auto_resolution_model(const ModelSamples& model) {
    std::vector<double> edges;
    edges.reserve(model.faces.size() * 3);
    for (const Eigen::Vector3i& face : model.faces) {
        for (int e = 0; e < 3; ++e) {
            const Eigen::Vector3d& a = model.plane_vertices[static_cast<std::size_t>(face[e])];
            const Eigen::Vector3d& b =
                model.plane_vertices[static_cast<std::size_t>(face[(e + 1) % 3])];
            const double length = (b.head<2>() - a.head<2>()).norm();
            if (length > 0.0 && std::isfinite(length)) {
                edges.push_back(length);
            }
        }
    }
    return round_sig(median_of(edges), kAutoResolutionDigits);
}

/// The north-up grid covering `box`, its origin snapped outward to multiples of
/// `resolution` (row 0 is the northernmost row).
RasterGrid frame_grid(const PlaneBox& box, double resolution) {
    RasterGrid grid;
    grid.pixel_size_x = resolution;
    grid.pixel_size_y = resolution;
    grid.origin_x = std::floor(box.min.x() / resolution) * resolution;
    grid.origin_y = std::ceil(box.max.y() / resolution) * resolution;
    grid.width = std::max(
        1, static_cast<int>(std::ceil((box.max.x() - grid.origin_x) / resolution)));
    grid.height = std::max(
        1, static_cast<int>(std::ceil((grid.origin_y - box.min.y()) / resolution)));
    return grid;
}

}  // namespace

double cap_cell_size_for_budget(double extent_x, double extent_y, double cell,
                                std::size_t max_cells) {
    if (max_cells == 0 || !(cell > 0.0) || !(extent_x > 0.0) || !(extent_y > 0.0) ||
        !std::isfinite(cell) || !std::isfinite(extent_x) || !std::isfinite(extent_y)) {
        return cell;
    }
    const auto cells_at = [&](double c) {
        return std::ceil(extent_x / c) * std::ceil(extent_y / c);
    };
    const double budget = static_cast<double>(max_cells);
    if (cells_at(cell) <= budget) {
        return cell;
    }
    double coarse = cell * std::sqrt(extent_x / cell * (extent_y / cell) / budget);
    // The row/column round-up can leave the count a hair over the budget.
    for (int guard = 0; guard < 64 && cells_at(coarse) > budget; ++guard) {
        coarse *= 1.001;
    }
    return coarse;
}

namespace {

/// The cell a sample falls in, or (-1, -1) when it lies outside the grid.
Eigen::Vector2i cell_of(const RasterGrid& grid, const Eigen::Vector2d& p) {
    const double col = std::floor((p.x() - grid.origin_x) / grid.pixel_size_x);
    const double row = std::floor((grid.origin_y - p.y()) / grid.pixel_size_y);
    if (!(col >= 0.0) || !(row >= 0.0) || col >= static_cast<double>(grid.width) ||
        row >= static_cast<double>(grid.height)) {
        return Eigen::Vector2i(-1, -1);
    }
    return Eigen::Vector2i(static_cast<int>(col), static_cast<int>(row));
}

/// Per-cell accumulator for the point-cloud / depth-map sources: the heights of
/// the MEASURED samples that landed in the cell, the heights of the REPAIRED
/// ones, and the summed confidence. The two lists are kept apart because a
/// repaired height is a plane's guess: it may break a tie but must never
/// outvote a measurement.
struct CellAccumulator {
    std::vector<HeightObservation> measured;  ///< height plus per-sample confidence
    std::vector<double> repaired;             ///< synthesised by the repair pass
    double confidence = 0.0;                  ///< summed measured confidence
};

/// Rasterise point / depth-map samples into per-cell accumulators (an unordered
/// map keyed by linear cell index), measured and repaired heights separate, so
/// the median rule sees every sample and can tell the two apart. Takes a range
/// so the store-backed path can hand it one tile's contiguous slice of the
/// in-place tile-sorted sample vector without copying.
std::unordered_map<std::size_t, CellAccumulator> rasterise_samples(
    const RasterGrid& grid, const PlaneSample* begin, const PlaneSample* end) {
    std::unordered_map<std::size_t, CellAccumulator> cells;
    for (const PlaneSample* it = begin; it != end; ++it) {
        const PlaneSample& s = *it;
        const Eigen::Vector2i cell = cell_of(grid, s.p);
        if (cell.x() < 0) {
            continue;
        }
        const std::size_t index =
            static_cast<std::size_t>(cell.y()) * static_cast<std::size_t>(grid.width) +
            static_cast<std::size_t>(cell.x());
        CellAccumulator& acc = cells[index];
        if (s.repaired) {
            acc.repaired.push_back(s.h);
        } else {
            acc.measured.push_back(
                HeightObservation{s.h, static_cast<double>(s.confidence)});
            acc.confidence += static_cast<double>(s.confidence);
        }
    }
    return cells;
}

/// Rasterise the model top-down: every cell whose centre is inside a triangle
/// takes the interpolated height, keeping the MAXIMUM across triangles (the
/// visible top surface). Returns the height field (nodata where uncovered).
std::vector<float> rasterise_model(const RasterGrid& grid, const ModelSamples& model) {
    const std::size_t count = static_cast<std::size_t>(grid.width) *
                              static_cast<std::size_t>(grid.height);
    std::vector<float> heights(count, std::numeric_limits<float>::quiet_NaN());
    for (const Eigen::Vector3i& face : model.faces) {
        const Eigen::Vector3d& a = model.plane_vertices[static_cast<std::size_t>(face[0])];
        const Eigen::Vector3d& b = model.plane_vertices[static_cast<std::size_t>(face[1])];
        const Eigen::Vector3d& c = model.plane_vertices[static_cast<std::size_t>(face[2])];
        const double area = (b.x() - a.x()) * (c.y() - a.y()) - (c.x() - a.x()) * (b.y() - a.y());
        if (std::abs(area) < 1e-18) {
            continue;  // degenerate in the plane: no cell centre is meaningfully inside
        }
        const double min_x = std::min({a.x(), b.x(), c.x()});
        const double max_x = std::max({a.x(), b.x(), c.x()});
        const double min_y = std::min({a.y(), b.y(), c.y()});
        const double max_y = std::max({a.y(), b.y(), c.y()});
        const Eigen::Vector2d lo = grid.to_pixel(min_x, max_y);
        const Eigen::Vector2d hi = grid.to_pixel(max_x, min_y);
        const int col0 = std::max(0, static_cast<int>(std::floor(lo.x() - 0.5)));
        const int col1 = std::min(grid.width - 1, static_cast<int>(std::ceil(hi.x() - 0.5)));
        const int row0 = std::max(0, static_cast<int>(std::floor(lo.y() - 0.5)));
        const int row1 = std::min(grid.height - 1, static_cast<int>(std::ceil(hi.y() - 0.5)));
        for (int row = row0; row <= row1; ++row) {
            for (int col = col0; col <= col1; ++col) {
                const Eigen::Vector2d centre = grid.pixel_center(col, row);
                const double w0 = ((b.x() - centre.x()) * (c.y() - centre.y()) -
                                   (c.x() - centre.x()) * (b.y() - centre.y())) /
                                  area;
                const double w1 = ((c.x() - centre.x()) * (a.y() - centre.y()) -
                                   (a.x() - centre.x()) * (c.y() - centre.y())) /
                                  area;
                const double w2 = 1.0 - w0 - w1;
                constexpr double kInsideEpsilon = -1e-9;
                if (w0 < kInsideEpsilon || w1 < kInsideEpsilon || w2 < kInsideEpsilon) {
                    continue;  // centre outside this triangle
                }
                const double h = w0 * a.z() + w1 * b.z() + w2 * c.z();
                const std::size_t index =
                    static_cast<std::size_t>(row) * static_cast<std::size_t>(grid.width) +
                    static_cast<std::size_t>(col);
                float& slot = heights[index];
                if (!std::isfinite(slot) || h > static_cast<double>(slot)) {
                    slot = static_cast<float>(h);
                }
            }
        }
    }
    return heights;
}

// -- camera ground footprints -------------------------------------------------
//
// `interpolation = "enabled"` fills the holes inside the area the survey
// actually sees. "Inside" is the union of the cameras' ground footprints, not
// the convex hull of them: a block flown as two strips with a gap between them
// must leave that gap nodata, and a hull would invent surface there. Nor is the
// raster border a useful test: the outside-hull nodata rim surrounds the data,
// so almost every real hole is border-connected (see fill_holes/region).

/// Number of border samples per image edge when tracing a footprint. A frame
/// lens is rectilinear, so the footprint of a horizontal plane is a quadrilateral
/// and the samples land on its edges; the extra points only matter for a
/// distorted border, which the samples then bracket.
constexpr int kFootprintSamplesPerEdge = 8;

/// The height (plane frame) of the observed surface at plane (x, y), or NaN when
/// the cell is unobserved. Used to trace a footprint onto the terrain; a flat
/// plane at the median height would shift the border rays by ~height/camera
/// height on a slope, which is tens of percent on a real block.
using SurfaceHeightFn = std::function<double(double, double)>;

/// The ring of plane-frame points a camera sees on the surface, starting from the
/// horizontal plane at `ground_local_z` (a CHUNK-LOCAL height, because the pose
/// lives in that frame) and refining each border ray onto `surface_height` (a few
/// fixed-point iterations; the ray/height map is a contraction at the incidence
/// angles a footprint has). Empty when the camera has no usable sensor, sits at a
/// degenerate pose, or sees nothing in front of it. The ring is ordered around the
/// image border.
std::vector<Eigen::Vector2d> camera_ground_ring(const Camera& camera, const Sensor& sensor,
                                                const SurfaceFrame& frame,
                                                double ground_local_z,
                                                const SurfaceHeightFn& surface_height) {
    std::vector<Eigen::Vector2d> ring;
    const Calibration calibration = sensor_pipeline_calibration(sensor);
    if (calibration.width <= 0 || calibration.height <= 0 || calibration.f <= 0.0) {
        return ring;
    }
    const Eigen::Matrix3d rt = pose_rotation(camera.pose).transpose();
    const Eigen::Vector3d centre = -rt * pose_translation(camera.pose);
    if (!centre.allFinite() || !std::isfinite(ground_local_z)) {
        return ring;
    }
    const double iw = static_cast<double>(calibration.width);
    const double ih = static_cast<double>(calibration.height);
    constexpr int kRefineIterations = 3;
    ring.reserve(4 * kFootprintSamplesPerEdge);
    for (int edge = 0; edge < 4; ++edge) {
        for (int k = 0; k < kFootprintSamplesPerEdge; ++k) {
            const double f =
                static_cast<double>(k) / static_cast<double>(kFootprintSamplesPerEdge - 1);
            double u = 0.0;
            double v = 0.0;
            switch (edge) {
                case 0:  // top
                    u = f * iw;
                    break;
                case 1:  // right
                    u = iw;
                    v = f * ih;
                    break;
                case 2:  // bottom
                    u = f * iw;
                    v = ih;
                    break;
                default:  // left
                    v = f * ih;
                    break;
            }
            const Eigen::Vector3d d_cam = calibration.unproject(Eigen::Vector2d(u, v));
            if (!d_cam.allFinite()) {
                return std::vector<Eigen::Vector2d>();
            }
            const Eigen::Vector3d direction = rt * d_cam;
            if (!(std::abs(direction.z()) > 1e-9)) {
                continue;  // parallel to the ground: no bounded intersection
            }
            double local_z = ground_local_z;
            Eigen::Vector3d plane = Eigen::Vector3d::Zero();
            bool hit = false;
            for (int iteration = 0; iteration < kRefineIterations; ++iteration) {
                const double t_hit = (local_z - centre.z()) / direction.z();
                if (!(t_hit > 0.0) || !std::isfinite(t_hit)) {
                    break;  // the surface is behind the camera
                }
                plane = frame.to_plane(centre + t_hit * direction);
                if (!std::isfinite(plane.x()) || !std::isfinite(plane.y())) {
                    break;
                }
                hit = true;
                const double sampled =
                    surface_height ? surface_height(plane.x(), plane.y()) : plane.z();
                if (!std::isfinite(sampled)) {
                    break;  // unobserved: keep the estimate that got us here
                }
                local_z = frame.to_local(Eigen::Vector3d(plane.x(), plane.y(), sampled)).z();
                if (!std::isfinite(local_z)) {
                    break;
                }
            }
            if (!hit) {
                continue;
            }
            ring.emplace_back(plane.x(), plane.y());
        }
    }
    return ring;
}

}  // namespace

// -- orchestration -----------------------------------------------------------

TgvOptions dem_smoothing_options() { return make_dem_smoothing_options(); }

namespace {

/// Everything the assemble step needs: the observations, their validity, the
/// per-cell confidence and the frame's nodata bookkeeping.
struct AssembledSurface {
    std::vector<float> values;      ///< observations / filled heights
    std::vector<std::uint8_t> valid;
    std::vector<float> confidence;  ///< per cell, 0 where unobserved
};

/// Monotone-chain convex hull of `points` (Andrew 1979), counter-clockwise,
/// without a repeated first point. A camera's footprint on a horizontal plane is
/// the projective image of a rectangle, which is convex; taken per camera, the
/// hull is the footprint, while the hull of ALL cameras would also cover the
/// concave gaps between flight strips.
std::vector<Eigen::Vector2d> convex_hull(std::vector<Eigen::Vector2d> points) {
    if (points.size() < 3) {
        return points;
    }
    std::sort(points.begin(), points.end(),
              [](const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
                  return a.x() < b.x() || (a.x() == b.x() && a.y() < b.y());
              });
    const auto cross = [](const Eigen::Vector2d& o, const Eigen::Vector2d& a,
                          const Eigen::Vector2d& b) {
        return (a.x() - o.x()) * (b.y() - o.y()) - (a.y() - o.y()) * (b.x() - o.x());
    };
    std::vector<Eigen::Vector2d> hull(2 * points.size());
    std::size_t k = 0;
    for (const Eigen::Vector2d& p : points) {  // lower hull
        while (k >= 2 && cross(hull[k - 2], hull[k - 1], p) <= 0.0) {
            --k;
        }
        hull[k++] = p;
    }
    const std::size_t lower = k + 1;
    for (std::size_t i = points.size() - 1; i-- > 0;) {  // upper hull
        const Eigen::Vector2d& p = points[i];
        while (k >= lower && cross(hull[k - 2], hull[k - 1], p) <= 0.0) {
            --k;
        }
        hull[k++] = p;
    }
    hull.resize(k > 0 ? k - 1 : 0);  // the last point repeats the first
    return hull;
}

/// True when `p` lies inside (or on the boundary of) the convex polygon `hull`,
/// whose vertices may be in either orientation. A degenerate hull (fewer than
/// three vertices) contains nothing. The test is the sign of the cross product
/// of every edge with the point: inside means every edge puts the point on the
/// same side (zero counts as inside, so a boundary point is supported).
bool point_in_convex_polygon(const std::vector<Eigen::Vector2d>& hull,
                             const Eigen::Vector2d& p) {
    if (hull.size() < 3) {
        return false;
    }
    bool any_positive = false;
    bool any_negative = false;
    for (std::size_t i = 0; i < hull.size(); ++i) {
        const Eigen::Vector2d& a = hull[i];
        const Eigen::Vector2d& b = hull[(i + 1) % hull.size()];
        const double cross =
            (b.x() - a.x()) * (p.y() - a.y()) - (b.y() - a.y()) * (p.x() - a.x());
        if (cross > 0.0) {
            any_positive = true;
        } else if (cross < 0.0) {
            any_negative = true;
        }
        if (any_positive && any_negative) {
            return false;
        }
    }
    return true;
}

/// The fill region of `interpolation = "enabled"`: every grid cell whose centre
/// lies inside at least one enabled camera's ground footprint. Each footprint is
/// traced by intersecting the camera's border rays with the observed surface
/// (`ground_local_z` is the starting horizontal plane, refined per ray), so the
/// footprint follows the terrain instead of a single flat height.
///
/// An empty region (`any == false`) means no camera yielded a usable footprint;
/// the caller then keeps the old interior-only rule.
struct FootprintRegion {
    std::vector<std::uint8_t> cells;  ///< 1 where a camera sees the cell
    bool any = false;
};

FootprintRegion build_footprint_region(const Chunk& chunk, const SurfaceFrame& frame,
                                       const RasterGrid& grid, double ground_local_z,
                                       const SurfaceHeightFn& surface_height) {
    FootprintRegion region;
    const std::size_t count =
        static_cast<std::size_t>(grid.width) * static_cast<std::size_t>(grid.height);
    region.cells.assign(count, 0U);
    if (grid.width <= 0 || grid.height <= 0 || !std::isfinite(ground_local_z)) {
        return region;
    }
    const double px = grid.pixel_size_x;
    const double py = grid.pixel_size_y;
    const double west = grid.origin_x;
    const double north = grid.origin_y;
    // The footprint is the ground a camera's pixels see, so it follows the
    // EFFECTIVE (master) sensor's normalised calibration, not the slave's.
    const auto sensor_of = [&chunk](const Camera& camera) -> const Sensor* {
        return find_effective_sensor(chunk, camera);
    };
    for (const Camera& camera : chunk.cameras()) {
        if (!camera.enabled) {
            continue;
        }
        const Sensor* sensor = sensor_of(camera);
        if (sensor == nullptr) {
            continue;
        }
        const std::vector<Eigen::Vector2d> ring = camera_ground_ring(
            camera, *sensor, frame, ground_local_z, surface_height);
        const std::vector<Eigen::Vector2d> hull = convex_hull(ring);
        if (hull.size() < 3) {
            continue;
        }
        double min_x = hull[0].x(), max_x = hull[0].x();
        double min_y = hull[0].y(), max_y = hull[0].y();
        for (const Eigen::Vector2d& p : hull) {
            min_x = std::min(min_x, p.x());
            max_x = std::max(max_x, p.x());
            min_y = std::min(min_y, p.y());
            max_y = std::max(max_y, p.y());
        }
        const int row0 = std::max(
            0, static_cast<int>(std::floor((north - max_y) / py - 0.5)) - 1);
        const int row1 = std::min(
            grid.height - 1, static_cast<int>(std::ceil((north - min_y) / py - 0.5)) + 1);
        std::vector<double> xs;
        for (int row = row0; row <= row1; ++row) {
            const double y = north - (static_cast<double>(row) + 0.5) * py;
            xs.clear();
            for (std::size_t i = 0; i < hull.size(); ++i) {
                const Eigen::Vector2d& a = hull[i];
                const Eigen::Vector2d& b = hull[(i + 1) % hull.size()];
                if ((a.y() <= y) == (b.y() <= y)) {
                    continue;  // the horizontal line does not cross this edge
                }
                xs.push_back(a.x() + (y - a.y()) * (b.x() - a.x()) / (b.y() - a.y()));
            }
            if (xs.size() < 2) {
                continue;
            }
            std::sort(xs.begin(), xs.end());
            for (std::size_t i = 0; i + 1 < xs.size(); i += 2) {
                const int col0 = std::max(
                    0, static_cast<int>(std::ceil((xs[i] - west) / px - 0.5)));
                const int col1 = std::min(
                    grid.width - 1,
                    static_cast<int>(std::floor((xs[i + 1] - west) / px - 0.5)));
                const std::size_t base =
                    static_cast<std::size_t>(row) * static_cast<std::size_t>(grid.width);
                for (int col = col0; col <= col1; ++col) {
                    region.cells[base + static_cast<std::size_t>(col)] = 1U;
                }
                region.any = col0 <= col1 || region.any;
            }
        }
    }
    return region;
}

}  // namespace

namespace {

/// The estimated whole-grid working set, in bytes, of the in-memory path: the
/// DEM heights, the validity/confidence/weights fields and the TGV solver's
/// double-precision state. Used to decide whether "auto" selects the
/// store-backed path. A deliberately generous estimate: the in-memory path
/// holds several float fields of the grid plus the solver's dozen double fields
/// per tile, so a grid whose float fields alone exceed a quarter of the budget
/// is a safe candidate for the store.
std::uint64_t estimated_working_set_bytes(std::size_t cells) {
    // Per cell: heights, valid, confidence, repaired flag, filled, filled_valid,
    // f, u, weights (9 float fields) plus the TGV solver's per-tile double state
    // (about 12 doubles per cell of one tile, but the whole-grid path holds the
    // full grid's worth). Count 9 floats + 12 doubles per cell.
    return core::dem_working_set_bytes(cells);
}

/// Whether the store-backed path should run for a grid of `cells` cells.
///
/// `refine_edges` is a whole-grid operator (it region-grows aligned gradient
/// evidence and fits one line per segment across the whole grid), so it cannot
/// run per tile without breaking segments at tile borders. Under "auto" the
/// store path therefore steps aside and the in-memory path runs, which applies
/// the refinement exactly as before; an explicit "on" still runs the store path
/// and applies the refinement by materialising the grid for that one pass (see
/// build_dem_out_of_core).
bool choose_out_of_core(const DemOptions& options, std::size_t cells) {
    const std::string& mode = options.out_of_core;
    if (mode == "off") {
        return false;
    }
    if (mode == "on") {
        return true;
    }
    if (mode != "auto") {
        throw ValueError("build_dem: out_of_core must be \"auto\", \"off\" or \"on\" (got \"" +
                         mode + "\")");
    }
    if (options.refine_edges) {
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "BuildDem: refine_edges needs the whole grid, so the "
                                   "out-of-core path is skipped and the in-memory path runs";
        }
        return false;
    }
    const std::uint64_t limit = core::active_budget().limit();
    if (limit == 0) {
        return false;  // no budget: keep the in-memory path
    }
    return core::exceeds_quarter_budget(estimated_working_set_bytes(cells), limit);
}

/// Bytes of plane-frame samples build_dem keeps in memory before spilling the
/// rest to a scratch file: an explicit option, else a small share of the active
/// memory limit (about 2%, between 16 and 256 MiB), else unlimited when no limit
/// is set (the ordinary in-memory behaviour).
std::uint64_t sample_memory_bytes(const DemOptions& options) {
    if (options.sample_memory_bytes > 0) {
        return options.sample_memory_bytes;
    }
    const std::uint64_t limit = core::active_budget().limit();
    if (limit == 0) {
        return 0;
    }
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    return std::clamp<std::uint64_t>(limit / 48, 16 * kMiB, 256 * kMiB);
}

/// The per-cell fusion of one tile's accumulators, shared by the in-memory and
/// store-backed paths so both apply the same median / robust / wide-cell rule.
/// `global_index` is the cell's row-major index in the whole grid, used to flag
/// a wide cell in `options.spread_flags`. `weight` receives the cell's data
/// weight (the summed measured confidence, the robust fused weight, or the
/// repaired-only epsilon) exactly as the in-memory path records it.
float fuse_cell_value(const CellAccumulator& acc, const DemOptions& options,
                      double fusion_cell_size, std::size_t global_index,
                      bool* repaired_only, double* weight) {
    *repaired_only = acc.measured.empty();
    if (*repaired_only) {
        std::vector<double> repaired = acc.repaired;
        *weight = static_cast<double>(kRepairedSampleConfidence);
        return static_cast<float>(median_of(repaired));
    }
    if (options.fusion == "robust") {
        std::vector<HeightObservation> observations = acc.measured;
        const FusedCell fused =
            fuse_cell(observations, kFusionScaleFloorFactor * fusion_cell_size);
        *weight = fused.weight;
        return static_cast<float>(fused.value);
    }
    std::vector<double> heights;
    heights.reserve(acc.measured.size());
    for (const HeightObservation& observation : acc.measured) {
        heights.push_back(observation.height);
    }
    if (options.cell_spread_max > 0.0 && options.spread_flags != nullptr) {
        const auto [lo, hi] = std::minmax_element(heights.begin(), heights.end());
        if (*hi - *lo > options.cell_spread_max) {
            // Wide cell (an overhang or a roof edge): keep the top surface, as a
            // DSM does, and flag the cell.
            (*options.spread_flags)[global_index] = std::uint8_t{1};
            heights.assign(1, *hi);
        }
    }
    *weight = acc.confidence;
    return static_cast<float>(median_of(heights));
}

}  // namespace

namespace {

/// The measured-cell hull the support mask is built from: the convex hull of
/// each row's leftmost and rightmost measured cell centres. Those extremes have
/// the same hull as every measured centre but cost O(rows) points instead of
/// O(cells). `observed` is the whole-grid measured mask (1 = a real sample).
std::vector<Eigen::Vector2d> measured_hull_from_mask(const RasterGrid& grid,
                                                     const std::vector<std::uint8_t>& observed) {
    std::vector<Eigen::Vector2d> measured_extremes;
    measured_extremes.reserve(static_cast<std::size_t>(grid.height) * 2U);
    for (int row = 0; row < grid.height; ++row) {
        const std::size_t base =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(grid.width);
        int first = -1;
        int last = -1;
        for (int col = 0; col < grid.width; ++col) {
            if (observed[base + static_cast<std::size_t>(col)] != 0U) {
                if (first < 0) {
                    first = col;
                }
                last = col;
            }
        }
        if (first >= 0) {
            measured_extremes.push_back(grid.pixel_center(first, row));
            if (last != first) {
                measured_extremes.push_back(grid.pixel_center(last, row));
            }
        }
    }
    return convex_hull(measured_extremes);
}

/// The support mask of the whole grid, from the measured mask and the final
/// validity mask: 1 where the cell is measured or was interpolated INSIDE the
/// measured hull, 0 where the surface was extrapolated beyond it. Returns an
/// empty vector when no valid cell is unsupported (the "every valid cell
/// supported" default), so a DEM whose fill is entirely inside the measured
/// area keeps an empty mask and its bytes are unchanged. Shared by the
/// in-memory and store-backed paths so both write the same mask.
std::vector<std::uint8_t> build_support_mask(const RasterGrid& grid,
                                             const std::vector<std::uint8_t>& observed,
                                             const std::vector<std::uint8_t>& final_valid) {
    const std::size_t count =
        static_cast<std::size_t>(grid.width) * static_cast<std::size_t>(grid.height);
    const std::vector<Eigen::Vector2d> measured_hull =
        measured_hull_from_mask(grid, observed);
    bool any_unsupported = false;
    for (std::size_t i = 0; i < count; ++i) {
        if (final_valid[i] != 0U && observed[i] == 0U) {
            const int col = static_cast<int>(i % static_cast<std::size_t>(grid.width));
            const int row = static_cast<int>(i / static_cast<std::size_t>(grid.width));
            if (!point_in_convex_polygon(measured_hull, grid.pixel_center(col, row))) {
                any_unsupported = true;
                break;
            }
        }
    }
    if (!any_unsupported) {
        return {};
    }
    std::vector<std::uint8_t> support(count, 0U);
    for (std::size_t i = 0; i < count; ++i) {
        if (observed[i] != 0U) {
            support[i] = std::uint8_t{1};
            continue;
        }
        if (final_valid[i] == 0U) {
            continue;  // nodata: unsupported
        }
        const int col = static_cast<int>(i % static_cast<std::size_t>(grid.width));
        const int row = static_cast<int>(i / static_cast<std::size_t>(grid.width));
        support[i] = point_in_convex_polygon(measured_hull, grid.pixel_center(col, row))
                         ? std::uint8_t{1}
                         : std::uint8_t{0};
    }
    return support;
}

/// Bits of the per-cell kind store the out-of-core build keeps beside the
/// heights: a real sample landed in the cell, and the cell's samples were all
/// repaired depth pixels.
constexpr std::uint8_t kCellMeasured = 1U;
constexpr std::uint8_t kCellRepairedOnly = 2U;

/// The exact median of a stream of values, without holding the stream in
/// memory. `for_each(sink)` must call `sink(v)` for every value, and must be
/// callable repeatedly (each call replays the same values). The median is found
/// by narrowing a value range with histogram passes until one bin holds few
/// enough values to select from directly, so the working set is a fixed
/// histogram plus at most `kSelectLimit` values, whatever the stream length.
/// Returns NaN for an empty stream. Non-finite values are ignored.
using ValueSink = std::function<void(double)>;
using ValueStream = std::function<void(const ValueSink&)>;

double streaming_median(const ValueStream& for_each) {
    constexpr int kBins = 4096;
    constexpr std::uint64_t kSelectLimit = 1ULL << 21;
    std::uint64_t n = 0;
    double lo = std::numeric_limits<double>::infinity();
    double hi = -std::numeric_limits<double>::infinity();
    for_each([&](double v) {
        if (!std::isfinite(v)) {
            return;
        }
        ++n;
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    });
    if (n == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    // The k-th smallest value (0-based).
    const auto select = [&](std::uint64_t k) -> double {
        double a = lo;
        double b = hi;
        std::uint64_t below = 0;  // values strictly below `a`
        while (true) {
            if (!(b > a)) {
                return a;
            }
            const auto bin_of = [&](double v) {
                const double t = (v - a) / (b - a) * static_cast<double>(kBins);
                return std::clamp(static_cast<int>(t), 0, kBins - 1);
            };
            std::vector<std::uint64_t> hist(static_cast<std::size_t>(kBins), 0U);
            for_each([&](double v) {
                if (std::isfinite(v) && v >= a && v <= b) {
                    ++hist[static_cast<std::size_t>(bin_of(v))];
                }
            });
            std::uint64_t cum = below;
            int target = 0;
            while (target < kBins - 1 &&
                   k >= cum + hist[static_cast<std::size_t>(target)]) {
                cum += hist[static_cast<std::size_t>(target)];
                ++target;
            }
            if (hist[static_cast<std::size_t>(target)] <= kSelectLimit) {
                std::vector<double> bin_values;
                bin_values.reserve(static_cast<std::size_t>(hist[static_cast<std::size_t>(target)]));
                for_each([&](double v) {
                    if (std::isfinite(v) && v >= a && v <= b && bin_of(v) == target) {
                        bin_values.push_back(v);
                    }
                });
                if (bin_values.empty()) {
                    return a;
                }
                const std::size_t rank = static_cast<std::size_t>(
                    std::min<std::uint64_t>(k - cum, bin_values.size() - 1));
                std::nth_element(bin_values.begin(),
                                 bin_values.begin() + static_cast<std::ptrdiff_t>(rank),
                                 bin_values.end());
                return bin_values[rank];
            }
            // Too many values in the bin: narrow to the bin's actual extent.
            double na = std::numeric_limits<double>::infinity();
            double nb = -std::numeric_limits<double>::infinity();
            for_each([&](double v) {
                if (std::isfinite(v) && v >= a && v <= b && bin_of(v) == target) {
                    na = std::min(na, v);
                    nb = std::max(nb, v);
                }
            });
            below = cum;
            a = na;
            b = nb;
        }
    };
    const std::uint64_t upper = n / 2;
    if (n % 2 == 1) {
        return select(upper);
    }
    return 0.5 * (select(upper - 1) + select(upper));
}

/// The hull of the measured cell centres from each row's leftmost / rightmost
/// measured column (-1 = the row has none). The same extremes
/// measured_hull_from_mask collects, so both paths build the same hull.
std::vector<Eigen::Vector2d> measured_hull_from_extremes(const RasterGrid& grid,
                                                         const std::vector<int>& row_first,
                                                         const std::vector<int>& row_last) {
    std::vector<Eigen::Vector2d> measured_extremes;
    measured_extremes.reserve(static_cast<std::size_t>(grid.height) * 2U);
    for (int row = 0; row < grid.height; ++row) {
        const int first = row_first[static_cast<std::size_t>(row)];
        const int last = row_last[static_cast<std::size_t>(row)];
        if (first >= 0) {
            measured_extremes.push_back(grid.pixel_center(first, row));
            if (last != first) {
                measured_extremes.push_back(grid.pixel_center(last, row));
            }
        }
    }
    return convex_hull(measured_extremes);
}

/// The region / boundary selection, kept as the inputs rather than a whole-grid
/// mask so the store-backed path can rasterise it one tile at a time. `active`
/// is false when no region or boundary was requested (every cell is kept).
struct KeepRegion {
    bool active = false;
    std::optional<PlaneRect> region;  ///< the requested rectangle, if any
    bool clip_to_boundary = false;
    std::vector<Ring> rings;  ///< boundary polygons (plane frame)
};

/// The keep mask of one tile's sub-grid (1 = keep), or an empty vector when the
/// selection keeps every cell. Mirrors the in-memory rule: the region rectangle
/// (or all ones when only a boundary was given) intersected with the boundary
/// polygons under the even-odd rule. `sub` is the tile's grid (its origin set to
/// the tile's top-left corner), so the same rasterisers run per tile.
std::vector<std::uint8_t> tile_keep_mask(const RasterGrid& sub, const KeepRegion& keep) {
    if (!keep.active) {
        return {};
    }
    const std::size_t count =
        static_cast<std::size_t>(sub.width) * static_cast<std::size_t>(sub.height);
    std::vector<std::uint8_t> mask =
        keep.region.has_value() ? rasterise_rect(sub, *keep.region)
                                : std::vector<std::uint8_t>(count, 1U);
    if (keep.clip_to_boundary) {
        const std::vector<std::uint8_t> inside = rasterise_rings_even_odd(sub, keep.rings);
        for (std::size_t i = 0; i < count; ++i) {
            mask[i] = static_cast<std::uint8_t>(mask[i] & inside[i]);
        }
    }
    return mask;
}

}  // namespace

namespace {

/// The fine-cell block edge of the coarse hole-fill grid: at least 2 cells,
/// raised so the coarse grid never exceeds 512 x 512 cells.
int coarse_hole_block(const RasterGrid& grid) {
    int block = 2;
    while ((grid.width + block - 1) / block > 512 || (grid.height + block - 1) / block > 512) {
        block <<= 1;
    }
    return block;
}

/// Coarse cells (of `coarse_hole_block`) that belong to a hole too wide for a
/// per-tile fill to see its whole boundary (more than 64 fine cells from the
/// nearest measured cell). Built from the measured-cell kind store alone, so it
/// costs O((grid/block)^2) bytes, and dilated one coarse cell so the hole's
/// mixed rim blocks are included too.
struct LargeHoleMask {
    int block = 0;
    int cols = 0;
    int rows = 0;
    std::vector<std::uint8_t> cells;

    bool contains(int x, int y) const {
        if (cells.empty() || block <= 0) {
            return false;
        }
        const int cx = std::min(cols - 1, x / block);
        const int cy = std::min(rows - 1, y / block);
        return cells[static_cast<std::size_t>(cy) * static_cast<std::size_t>(cols) +
                     static_cast<std::size_t>(cx)] != 0U;
    }
};

LargeHoleMask build_large_hole_mask(const TiledRasterStore<std::uint8_t>& kind_store,
                                    const RasterGrid& grid, int tile) {
    LargeHoleMask result;
    const int block = coarse_hole_block(grid);
    const int cw = (grid.width + block - 1) / block;
    const int ch = (grid.height + block - 1) / block;
    if (cw < 2 || ch < 2) {
        return result;
    }
    std::vector<std::uint8_t> measured(static_cast<std::size_t>(cw) *
                                           static_cast<std::size_t>(ch),
                                       0U);
    // One tile-width strip of one coarse block row at a time: the band is at
    // most tile x block fine cells, independent of the grid width.
    const int strip = std::max(1, std::min(tile, grid.width));
    std::vector<std::uint8_t> band(static_cast<std::size_t>(strip) *
                                       static_cast<std::size_t>(block),
                                   0U);
    for (int cy = 0; cy < ch; ++cy) {
        const int fy0 = cy * block;
        const int fh = std::min(block, grid.height - fy0);
        for (int sx0 = 0; sx0 < grid.width; sx0 += strip) {
            const int sw = std::min(strip, grid.width - sx0);
            kind_store.read_window(sx0, fy0, sw, fh, std::uint8_t{0}, band.data());
            for (int y = 0; y < fh; ++y) {
                for (int x = 0; x < sw; ++x) {
                    if ((band[static_cast<std::size_t>(y) * static_cast<std::size_t>(sw) +
                               static_cast<std::size_t>(x)] &
                         kCellMeasured) == 0U) {
                        continue;
                    }
                    const int cx = std::min(cw - 1, (sx0 + x) / block);
                    measured[static_cast<std::size_t>(cy) * static_cast<std::size_t>(cw) +
                             static_cast<std::size_t>(cx)] = 1U;
                }
            }
        }
    }
    const NearestSites edt = nearest_sites(cw, ch, measured);
    std::vector<std::uint8_t> visited(measured.size(), 0U);
    std::vector<std::uint8_t> large(measured.size(), 0U);
    std::vector<std::size_t> component;
    std::vector<std::size_t> stack;
    const std::size_t cells = measured.size();
    for (std::size_t seed = 0; seed < cells; ++seed) {
        if (measured[seed] != 0U || visited[seed] != 0U) {
            continue;
        }
        component.clear();
        stack.clear();
        stack.push_back(seed);
        visited[seed] = 1U;
        std::size_t edge = 0;
        while (edge < stack.size()) {
            const std::size_t i = stack[edge++];
            component.push_back(i);
            const int x = static_cast<int>(i % static_cast<std::size_t>(cw));
            const int y = static_cast<int>(i / static_cast<std::size_t>(cw));
            const int nx[4] = {x - 1, x + 1, x, x};
            const int ny[4] = {y, y, y - 1, y + 1};
            for (int k = 0; k < 4; ++k) {
                if (nx[k] < 0 || ny[k] < 0 || nx[k] >= cw || ny[k] >= ch) {
                    continue;
                }
                const std::size_t ni = static_cast<std::size_t>(ny[k]) *
                                           static_cast<std::size_t>(cw) +
                                       static_cast<std::size_t>(nx[k]);
                if (measured[ni] == 0U && visited[ni] == 0U) {
                    visited[ni] = 1U;
                    stack.push_back(ni);
                }
            }
        }
        bool big = false;
        const double radius_threshold = 64.0 / static_cast<double>(block);
        for (const std::size_t i : component) {
            if (static_cast<double>(edt.distance[i]) > radius_threshold) {
                big = true;
                break;
            }
        }
        if (big) {
            for (const std::size_t i : component) {
                large[i] = 1U;
            }
        }
    }
    // Dilate one coarse cell so the hole's rim blocks (which also hold measured
    // cells and so are not part of the invalid component) skip per-tile fill as
    // well; the coarse pass then fills the whole hole.
    std::vector<std::uint8_t> dilated = large;
    for (std::size_t i = 0; i < cells; ++i) {
        if (large[i] == 0U) {
            continue;
        }
        const int x = static_cast<int>(i % static_cast<std::size_t>(cw));
        const int y = static_cast<int>(i / static_cast<std::size_t>(cw));
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int nx = x + dx;
                const int ny = y + dy;
                if (nx < 0 || ny < 0 || nx >= cw || ny >= ch) {
                    continue;
                }
                dilated[static_cast<std::size_t>(ny) * static_cast<std::size_t>(cw) +
                        static_cast<std::size_t>(nx)] = 1U;
            }
        }
    }
    result.block = block;
    result.cols = cw;
    result.rows = ch;
    result.cells = std::move(dilated);
    return result;
}

/// Fill the holes a per-tile pass leaves: a hole cell whose nearest valid cell
/// inside its tile's halo is farther than the halo cannot be filled from that
/// window alone, so the per-tile pass leaves it nodata.
/// This pass builds a downsampled copy of the whole grid from the MEASURED cells
/// in the store (not from values the per-tile fill already wrote, so a partial
/// rim fill cannot contaminate it), fills the holes on that coarse grid -- where
/// a hole wider than a tile is only a few cells wide and the whole grid's data
/// is in reach -- and upsamples the filled coarse values back into the
/// still-nodata cells of the fine grid. The coarse fill uses the same method and
/// the same global interior region as the fine pass, so a large interior hole is
/// filled from the whole grid's measured data rather than from a tile's rim.
///
/// `store` is the fine height store (read and written in place); `kind_store`
/// carries the measured-cell bits; `global_region` is the fill region (empty
/// when the caller is not using the interior-only rule); `fill_options` carries
/// the method and max distance. The block size is at least 2 fine cells (so the
/// coarse sample resolves the relief a tile-sized block average would erase) and
/// is raised as needed to keep the coarse grid at most 512 x 512 cells. The
/// working fine bands are one tile-width strip of one coarse block row, so the
/// pass holds O(tile x block) fine values beside the coarse grid and region,
/// never a whole-grid-width band.
void fill_large_holes(TiledRasterStore<float>& store, const RasterGrid& grid,
                      const TiledRasterStore<std::uint8_t>& kind_store,
                      const std::vector<std::uint8_t>& global_region,
                      const HoleFillOptions& fill_options) {
    const int block = coarse_hole_block(grid);
    const int coarse_w = (grid.width + block - 1) / block;
    const int coarse_h = (grid.height + block - 1) / block;
    if (coarse_w < 2 || coarse_h < 2) {
        return;  // the grid is already about one block: the per-tile pass covers it
    }
    // Downsample level 0 into the coarse grid by a block x block average of the
    // MEASURED cells, reading the fine store in strips of at most one tile's
    // width (a multiple of `block` when the tile is wide enough, so each coarse
    // cell stays in one strip and its sample order is unchanged) for one coarse
    // block row at a time. The working set is one strip band, O(tile x block)
    // fine cells, not one grid-width band. Values written by the per-tile fill
    // are not data: they are approximations this pass exists to replace where
    // the window could not see the whole hole.
    const int tile = std::max(1, store.tile_size());
    const int strip = tile >= block ? std::max(block, (tile / block) * block) : tile;
    std::vector<float> coarse(static_cast<std::size_t>(coarse_w) *
                                  static_cast<std::size_t>(coarse_h),
                              std::numeric_limits<float>::quiet_NaN());
    std::vector<float> band(static_cast<std::size_t>(strip) * static_cast<std::size_t>(block),
                            std::numeric_limits<float>::quiet_NaN());
    std::vector<std::uint8_t> kind_band(
        static_cast<std::size_t>(strip) * static_cast<std::size_t>(block), 0U);
    std::vector<double> row_sum(static_cast<std::size_t>(coarse_w), 0.0);
    std::vector<int> row_count(static_cast<std::size_t>(coarse_w), 0);
    for (int cy = 0; cy < coarse_h; ++cy) {
        const int fy0 = cy * block;
        const int fh = std::min(block, grid.height - fy0);
        std::fill(row_sum.begin(), row_sum.end(), 0.0);
        std::fill(row_count.begin(), row_count.end(), 0);
        for (int sx0 = 0; sx0 < grid.width; sx0 += strip) {
            const int sw = std::min(strip, grid.width - sx0);
            store.read_window(sx0, fy0, sw, fh, std::numeric_limits<float>::quiet_NaN(),
                              band.data());
            kind_store.read_window(sx0, fy0, sw, fh, std::uint8_t{0}, kind_band.data());
            for (int y = 0; y < fh; ++y) {
                for (int x = 0; x < sw; ++x) {
                    const std::size_t bi =
                        static_cast<std::size_t>(y) * static_cast<std::size_t>(sw) +
                        static_cast<std::size_t>(x);
                    if ((kind_band[bi] & kCellMeasured) == 0U) {
                        continue;
                    }
                    const float v = band[bi];
                    if (!std::isfinite(v)) {
                        continue;
                    }
                    const std::size_t cx =
                        static_cast<std::size_t>((sx0 + x) / block);
                    row_sum[cx] += static_cast<double>(v);
                    ++row_count[cx];
                }
            }
        }
        for (int cx = 0; cx < coarse_w; ++cx) {
            if (row_count[static_cast<std::size_t>(cx)] > 0) {
                coarse[static_cast<std::size_t>(cy) * static_cast<std::size_t>(coarse_w) +
                       static_cast<std::size_t>(cx)] = static_cast<float>(
                    row_sum[static_cast<std::size_t>(cx)] /
                    static_cast<double>(row_count[static_cast<std::size_t>(cx)]));
            }
        }
    }
    // Fill the coarse grid's holes. The coarse validity is "the block had any
    // valid fine cell"; the coarse interior region is the coarse cell whose
    // block held any interior fine cell.
    std::vector<std::uint8_t> coarse_valid(coarse.size(), 0U);
    for (std::size_t i = 0; i < coarse.size(); ++i) {
        coarse_valid[i] = std::isfinite(coarse[i]) ? std::uint8_t{1} : std::uint8_t{0};
    }
    HoleFillOptions coarse_options = fill_options;
    // max_distance is in fine cells; the coarse grid's cells are `block` times
    // larger, so the same physical distance is max_distance / block coarse cells.
    if (std::isfinite(coarse_options.max_distance)) {
        coarse_options.max_distance /= static_cast<double>(block);
    }
    if (!global_region.empty()) {
        coarse_options.interior_only = false;
        coarse_options.region.assign(coarse.size(), 0U);
        for (int cy = 0; cy < coarse_h; ++cy) {
            for (int cx = 0; cx < coarse_w; ++cx) {
                const int fx0 = cx * block;
                const int fy0 = cy * block;
                const int fw = std::min(block, grid.width - fx0);
                const int fh = std::min(block, grid.height - fy0);
                bool any = false;
                for (int y = 0; y < fh && !any; ++y) {
                    for (int x = 0; x < fw; ++x) {
                        const std::size_t gi =
                            static_cast<std::size_t>(fy0 + y) *
                                static_cast<std::size_t>(grid.width) +
                            static_cast<std::size_t>(fx0 + x);
                        if (global_region[gi] != 0U) {
                            any = true;
                            break;
                        }
                    }
                }
                coarse_options.region[static_cast<std::size_t>(cy) *
                                          static_cast<std::size_t>(coarse_w) +
                                      static_cast<std::size_t>(cx)] =
                    any ? std::uint8_t{1} : std::uint8_t{0};
            }
        }
    }
    fill_holes(coarse_w, coarse_h, coarse, coarse_valid, coarse_options);
    // Upsample: every fine cell that is still nodata AND fillable takes the
    // bilinear value of the filled coarse grid (nodata-aware), so a large hole
    // gets the coarse surface the whole grid's data implies. Only nodata cells
    // are written, so the per-tile fill's values are never disturbed, and the
    // same fill region gates the upsample as the per-tile pass: a cell outside
    // the region (the nodata rim, a corner wedge) stays nodata exactly as the
    // in-memory path leaves it.
    for (int ty = 0; ty < store.tile_rows(); ++ty) {
        for (int tx = 0; tx < store.tile_cols(); ++tx) {
            const int tw = store.tile_width(tx);
            const int th = store.tile_height(ty);
            const int x0 = tx * store.tile_size();
            const int y0 = ty * store.tile_size();
            std::vector<float> tile_data(static_cast<std::size_t>(tw) *
                                         static_cast<std::size_t>(th));
            store.read_tile(tx, ty, tile_data.data());
            bool changed = false;
            for (int y = 0; y < th; ++y) {
                for (int x = 0; x < tw; ++x) {
                    const std::size_t ti =
                        static_cast<std::size_t>(y) * static_cast<std::size_t>(tw) +
                        static_cast<std::size_t>(x);
                    if (std::isfinite(tile_data[ti])) {
                        continue;  // already filled by the per-tile pass
                    }
                    const int gx = x0 + x;
                    const int gy = y0 + y;
                    if (!global_region.empty()) {
                        const std::size_t gi =
                            static_cast<std::size_t>(gy) *
                                static_cast<std::size_t>(grid.width) +
                            static_cast<std::size_t>(gx);
                        if (global_region[gi] == 0U) {
                            continue;  // outside the fill region: stays nodata
                        }
                    }
                    // Coarse pixel coordinates (centre-aligned).
                    const double cu = (static_cast<double>(gx) + 0.5) /
                                          static_cast<double>(block) -
                                      0.5;
                    const double cv = (static_cast<double>(gy) + 0.5) /
                                          static_cast<double>(block) -
                                      0.5;
                    const int c0 = static_cast<int>(std::floor(cu));
                    const int r0 = static_cast<int>(std::floor(cv));
                    const double fx = cu - static_cast<double>(c0);
                    const double fy = cv - static_cast<double>(r0);
                    double acc = 0.0;
                    double wsum = 0.0;
                    for (int dy = 0; dy < 2; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                            const int cc = c0 + dx;
                            const int rr = r0 + dy;
                            if (cc < 0 || rr < 0 || cc >= coarse_w || rr >= coarse_h) {
                                continue;
                            }
                            const float v =
                                coarse[static_cast<std::size_t>(rr) *
                                           static_cast<std::size_t>(coarse_w) +
                                       static_cast<std::size_t>(cc)];
                            if (!std::isfinite(v)) {
                                continue;
                            }
                            const double w = (dx == 0 ? 1.0 - fx : fx) *
                                             (dy == 0 ? 1.0 - fy : fy);
                            acc += w * static_cast<double>(v);
                            wsum += w;
                        }
                    }
                    if (wsum > 0.0) {
                        tile_data[ti] = static_cast<float>(acc / wsum);
                        changed = true;
                    }
                }
            }
            if (changed) {
                store.write_tile(tx, ty, tile_data.data());
            }
        }
    }
}

}  // namespace

namespace {

/// Build the DEM through a TiledRasterStore: aggregation writes tiles straight
/// to disk, hole filling and TGV run tile by tile reading each tile plus a halo
/// from the store, and the result is a store-backed Elevation. This is the
/// out-of-core path; it is a close approximation of the in-memory build, not
/// byte-identical (the TGV tiles and the per-tile hole fill differ at seams).
///
/// `samples` / `model` are the collected plane-frame inputs; `grid` is the
/// resolved output grid; `keep` is the region / boundary selection (inactive =
/// keep all). `frame` supplies the CRS and the metres-per-plane-unit scale.
Elevation build_dem_out_of_core(const Chunk& chunk, const DemOptions& options,
                                const SurfaceFrame& frame, const RasterGrid& grid,
                                std::vector<PlaneSample>& samples,
                                SampleSpool* spilled,
                                const ModelSamples& model,
                                const KeepRegion& keep,
                                const std::string& source_label,
                                const std::function<void(double)>& tick) {
    const int tile = std::max(16, std::min(4096, options.out_of_core_tile));

    // The store lives in a ScratchDir owned by the returned Elevation, so its
    // tiles survive as long as the asset and are removed with it.
    //
    // A resumable build works in a folder of its own with a progress file; its
    // stores are created over whatever tiles an interrupted run left there (create
    // does not clear them), so the tiles recorded as finished are simply read.
    std::shared_ptr<ScratchDir> scratch;
    std::optional<Checkpoint> checkpoint;
    // Checkpoint-related work that happens outside the Checkpoint class on this
    // path: opening/locating the resume folder, hashing the chunk inputs for the
    // progress file, and formatting the unit ids it is handed. Added to the
    // class's own work_seconds() so the reported cost covers the whole resume path.
    double checkpoint_extra_seconds = 0.0;
    const auto timed_checkpoint_work = [&checkpoint_extra_seconds](auto&& work) {
        const auto started = std::chrono::steady_clock::now();
        auto result = work();
        checkpoint_extra_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        return result;
    };
    if (options.resume) {
        const std::uint64_t input_hash = timed_checkpoint_work([&]() {
            scratch = std::make_shared<ScratchDir>(
                open_resume_scratch(options.project_path, "BuildDem", options.params_hash,
                                    chunk.id()));
            std::vector<std::string> shape_layers;
            if (options.clip_to_boundary) {
                shape_layers.push_back(options.boundary_layer);
            }
            return chunk_input_hash(chunk, shape_layers);
        });
        checkpoint.emplace(scratch->path(), "BuildDem", options.params_hash, input_hash);
        // A run that died inside the smoothing leaves the stores half updated in
        // place; nothing short of a clean start is correct then.
        if (checkpoint->resumed() && checkpoint->done(checkpoint->unit_key("tail_open"))) {
            log(LogLevel::Warn) << "BuildDem: the interrupted run died while smoothing; "
                                   "starting from the first tile";
            checkpoint->reset();
        }
        if (checkpoint->resumed()) {
            log(LogLevel::Info) << "BuildDem: resuming, " << checkpoint->unit_count()
                                << " recorded step(s)";
        }
    } else {
        scratch = std::make_shared<ScratchDir>(options.project_path, "dem-out-of-core");
    }
    const auto cancel_requested = [&]() { return checkpoint && options.cancelled && options.cancelled(); };
    const auto stop_for_cancel = [&]() {
        checkpoint->flush();
        throw CancelledError("BuildDem was cancelled");
    };
    TiledRasterOptions<float> store_options;
    store_options.tile_size = tile;
    store_options.channels = 1;
    store_options.grid = grid;
    store_options.root = scratch->file("dem");
    store_options.source = "BuildDem out-of-core";
    // Bound the decoded-tile cache: the build reads each tile a few times in
    // sequence, so a small cache (a handful of tiles) is enough and keeps the
    // resident set well under the budget on a 4k grid.
    store_options.memory_cache_bytes = 32ULL * 1024ULL * 1024ULL;
    auto gate = std::make_shared<core::BudgetTileGate>(core::active_budget());
    TiledRasterStore<float> store = TiledRasterStore<float>::create(store_options, gate);

    // -- aggregation: sort the samples by tile, fuse and write each tile ------
    // The samples are sorted IN PLACE by the tile their cell falls in, so each
    // tile's samples are one contiguous slice and only one tile's accumulators
    // are live at a time -- no second copy of the sample vector. The model
    // source rasterises one tile at a time from the mesh. The fused heights go
    // straight into the store; the whole-grid height buffer is never
    // materialised. The per-cell confidence is written to a second float store
    // so the TGV pass can normalise by the median measured confidence exactly
    // as the in-memory path does.
    const int tile_cols = store.tile_cols();
    const int tile_rows = store.tile_rows();
    const std::size_t tile_count = static_cast<std::size_t>(tile_cols) *
                                   static_cast<std::size_t>(tile_rows);
    // The tile index of a sample, or -1 when it falls outside the grid. Samples
    // outside the grid are dropped (they contribute to no cell).
    const auto tile_of = [&](const PlaneSample& s) -> int {
        const Eigen::Vector2i cell = cell_of(grid, s.p);
        if (cell.x() < 0) {
            return -1;
        }
        const int tx = cell.x() / tile;
        const int ty = cell.y() / tile;
        return ty * tile_cols + tx;
    };
    std::vector<std::size_t> tile_start(tile_count + 1, 0);
    // A spilled sample set is redistributed to one bucket file per tile (in the
    // spool's scratch directory) so each tile reads only its own samples.
    std::unique_ptr<TileBuckets> buckets;
    if (spilled != nullptr) {
        // The write buffer is as large as the spool's own memory cap.
        const std::uint64_t kBucketBufferBytes =
            std::max<std::uint64_t>(sample_memory_bytes(options), 16ULL * 1024ULL * 1024ULL);
        buckets = std::make_unique<TileBuckets>(spilled->scratch().file("tile-buckets"),
                                                tile_count, kBucketBufferBytes);
        spilled->for_each_chunk([&](const PlaneSample* begin, const PlaneSample* end) {
            for (const PlaneSample* it = begin; it != end; ++it) {
                const int t = tile_of(*it);
                if (t >= 0) {
                    buckets->add(static_cast<std::size_t>(t), *it);
                }
            }
        });
        buckets->finish();
        spilled->discard_file();
    } else if (source_label != "model") {
        // Sort the samples IN PLACE by tile index (no second copy of the sample
        // vector). The order within a tile does not matter: the per-cell median
        // and the robust fusion are order-independent. Samples outside the grid
        // sort to the front (tile -1) and are skipped when the slices are read.
        std::sort(samples.begin(), samples.end(),
                  [&tile_of](const PlaneSample& a, const PlaneSample& b) {
                      return tile_of(a) < tile_of(b);
                  });
        // The tile boundaries: a single scan of the sorted array.
        std::size_t cursor = 0;
        for (std::size_t t = 0; t < tile_count; ++t) {
            while (cursor < samples.size() &&
                   tile_of(samples[cursor]) < static_cast<int>(t)) {
                ++cursor;
            }
            tile_start[t] = cursor;
        }
        tile_start[tile_count] = samples.size();
    }

    // The per-cell fused confidence (the TGV data weight and the input to its
    // median-1 normalisation) and the per-cell kind bits (measured, repaired
    // only) live in two further stores in the scratch directory, written tile by
    // tile beside the heights. Their decoded-tile caches are small: each is read
    // back a few tiles at a time, so no whole-grid buffer is ever held.
    TiledRasterOptions<float> confidence_options;
    confidence_options.tile_size = tile;
    confidence_options.channels = 1;
    confidence_options.grid = grid;
    confidence_options.root = scratch->file("confidence");
    confidence_options.source = "BuildDem out-of-core confidence";
    confidence_options.memory_cache_bytes = 8ULL * 1024ULL * 1024ULL;
    auto confidence_ptr = std::make_unique<TiledRasterStore<float>>(
        TiledRasterStore<float>::create(confidence_options, gate));
    TiledRasterStore<float>& confidence_store = *confidence_ptr;
    TiledRasterOptions<std::uint8_t> kind_options;
    kind_options.tile_size = tile;
    kind_options.channels = 1;
    kind_options.grid = grid;
    kind_options.root = scratch->file("kind");
    kind_options.source = "BuildDem out-of-core kind";
    kind_options.memory_cache_bytes = 4ULL * 1024ULL * 1024ULL;
    auto kind_ptr = std::make_unique<TiledRasterStore<std::uint8_t>>(
        TiledRasterStore<std::uint8_t>::create(kind_options, gate));
    TiledRasterStore<std::uint8_t>& kind_store = *kind_ptr;
    // Each row's leftmost / rightmost measured column: O(rows) values that give
    // the measured hull the support mask needs without any whole-grid mask.
    std::vector<int> row_first(static_cast<std::size_t>(grid.height), -1);
    std::vector<int> row_last(static_cast<std::size_t>(grid.height), -1);
    std::size_t measured_cell_count = 0;

    // The fill pass writes tiles in row-major order and records how many are done in
    // fill_next. If a run died or was cancelled inside the fill, tiles from fill_start
    // onward may hold filled (or half-filled) values; their aggregation is therefore
    // redone from the samples, which restores the raw aggregated store a fresh run
    // has at fill_start, and the fill continues from there in the same order.
    std::size_t fill_start = 0;
    bool fill_begun = false;
    const std::string k_fill_next = checkpoint ? checkpoint->unit_key("fill_next") : std::string();
    const std::string k_fill_begun =
        checkpoint ? checkpoint->unit_key("fill_begun") : std::string();
    const auto agg_key_of = [&](int tx, int ty) {
        const std::string unit_id = timed_checkpoint_work(
            [&]() { return "agg:" + std::to_string(tx) + ":" + std::to_string(ty); });
        return checkpoint->unit_key(unit_id);
    };
    if (checkpoint) {
        fill_begun = checkpoint->done(k_fill_begun);
        if (fill_begun) {
            const std::string next = checkpoint->output(k_fill_next);
            if (!next.empty()) {
                try {
                    fill_start =
                        std::min(tile_count, static_cast<std::size_t>(std::stoull(next)));
                } catch (const std::exception&) {
                    fill_start = 0;
                }
            }
        }
    }
    // Fold one aggregated tile's measured cells into the per-row extremes.
    const auto fold_rows = [&](const std::vector<std::uint8_t>& kind_tile, int x0, int y0, int tw,
                               int th) {
        for (int y = 0; y < th; ++y) {
            int& first = row_first[static_cast<std::size_t>(y0 + y)];
            int& last = row_last[static_cast<std::size_t>(y0 + y)];
            for (int x = 0; x < tw; ++x) {
                if ((kind_tile[static_cast<std::size_t>(y) * static_cast<std::size_t>(tw) +
                               static_cast<std::size_t>(x)] &
                     kCellMeasured) != 0U) {
                    ++measured_cell_count;
                    if (first < 0 || x0 + x < first) {
                        first = x0 + x;
                    }
                    if (x0 + x > last) {
                        last = x0 + x;
                    }
                }
            }
        }
    };

    // The point of no return: every tile is aggregated and filled per tile; what
    // follows (the wide-hole fill, the smoothing) rewrites the stores in place. The
    // marker is on disk before the first of those writes. A cancel is honoured here
    // (nothing has changed yet) and not again until the build ends.
    bool tail_begun = false;
    const auto begin_tail = [&]() {
        if (!checkpoint || tail_begun) {
            return;
        }
        tail_begun = true;
        const std::string total = timed_checkpoint_work(
            [&]() { return std::to_string(tile_count); });
        checkpoint->mark(k_fill_next, total);
        checkpoint->flush();
        if (cancel_requested()) {
            stop_for_cancel();
        }
        checkpoint->mark(checkpoint->unit_key("tail_open"), "1");
        checkpoint->flush();
    };

    for (int ty = 0; ty < tile_rows; ++ty) {
        for (int tx = 0; tx < tile_cols; ++tx) {
            const int tw = store.tile_width(tx);
            const int th = store.tile_height(ty);
            const int x0 = tx * tile;
            const int y0 = ty * tile;
            const std::size_t tile_cells =
                static_cast<std::size_t>(tw) * static_cast<std::size_t>(th);
            const std::size_t linear =
                static_cast<std::size_t>(ty) * static_cast<std::size_t>(tile_cols) +
                static_cast<std::size_t>(tx);
            if (checkpoint && checkpoint->done(agg_key_of(tx, ty)) &&
                (!fill_begun || linear < fill_start)) {
                // Finished by the interrupted run and still raw: its cells are in
                // the stores; only the per-row extremes (memory only) need the tile's
                // kind bits.
                std::vector<std::uint8_t> done_kind(tile_cells);
                kind_store.read_tile(tx, ty, done_kind.data());
                fold_rows(done_kind, x0, y0, tw, th);
                continue;
            }
            if (cancel_requested()) {
                stop_for_cancel();
            }
            std::vector<float> tile_data(tile_cells, std::numeric_limits<float>::quiet_NaN());
            std::vector<float> conf_tile(tile_cells, 0.0F);
            std::vector<std::uint8_t> kind_tile(tile_cells, 0U);
            RasterGrid sub = grid;
            sub.width = tw;
            sub.height = th;
            sub.origin_x = grid.origin_x + static_cast<double>(x0) * grid.pixel_size_x;
            sub.origin_y = grid.origin_y - static_cast<double>(y0) * grid.pixel_size_y;
            if (source_label == "model") {
                // Rasterise the mesh onto this tile's sub-grid. Every covered
                // cell is a measurement (the in-memory path marks model cells
                // observed), so the support mask and the TGV median see them.
                const std::vector<float> heights = rasterise_model(sub, model);
                for (std::size_t i = 0; i < heights.size(); ++i) {
                    if (std::isfinite(heights[i])) {
                        tile_data[i] = heights[i];
                        kind_tile[i] = kCellMeasured;
                        conf_tile[i] = 1.0F;
                    }
                }
            } else {
                const std::size_t t =
                    static_cast<std::size_t>(ty) * static_cast<std::size_t>(tile_cols) +
                    static_cast<std::size_t>(tx);
                std::vector<PlaneSample> bucket_samples;
                const PlaneSample* begin = samples.data() + tile_start[t];
                const PlaneSample* end = samples.data() + tile_start[t + 1];
                if (buckets) {
                    bucket_samples = buckets->read(t);
                    begin = bucket_samples.data();
                    end = begin + bucket_samples.size();
                }
                std::unordered_map<std::size_t, CellAccumulator> cells =
                    rasterise_samples(sub, begin, end);
                for (auto& [index, acc] : cells) {
                    bool repaired_only = false;
                    double weight = 0.0;
                    // The global index of this tile-local cell.
                    const std::size_t local_row = index / static_cast<std::size_t>(tw);
                    const std::size_t local_col = index % static_cast<std::size_t>(tw);
                    const std::size_t global_index =
                        (static_cast<std::size_t>(y0) + local_row) *
                            static_cast<std::size_t>(grid.width) +
                        static_cast<std::size_t>(x0) + local_col;
                    tile_data[index] = fuse_cell_value(acc, options, grid.pixel_size_x,
                                                       global_index, &repaired_only, &weight);
                    conf_tile[index] = static_cast<float>(weight);
                    kind_tile[index] = static_cast<std::uint8_t>(
                        kCellMeasured | (repaired_only ? kCellRepairedOnly : 0U));
                }
            }
            // Apply the region / boundary mask, rasterised for this tile only.
            const std::vector<std::uint8_t> keep_mask = tile_keep_mask(sub, keep);
            if (!keep_mask.empty()) {
                for (std::size_t i = 0; i < keep_mask.size(); ++i) {
                    if (keep_mask[i] == 0U) {
                        tile_data[i] = std::numeric_limits<float>::quiet_NaN();
                        conf_tile[i] = 0.0F;
                        kind_tile[i] = 0U;
                    }
                }
            }
            // Fold the tile's measured cells into the per-row extremes.
            fold_rows(kind_tile, x0, y0, tw, th);
            store.write_tile(tx, ty, tile_data.data());
            confidence_store.write_tile(tx, ty, conf_tile.data());
            kind_store.write_tile(tx, ty, kind_tile.data());
            if (checkpoint) {
                checkpoint->mark(agg_key_of(tx, ty));
            }
        }
    }
    if (checkpoint) {
        checkpoint->flush();  // the end of the aggregation stage
    }
    // The samples are no longer needed: release them so the peak resident set
    // during the fill / TGV passes does not carry the whole sample vector.
    std::vector<PlaneSample>().swap(samples);
    buckets.reset();
    tick(0.55);

    // -- hole filling, per tile with a halo ----------------------------------
    // Each tile is filled from its own valid cells plus a halo of `tile` cells
    // on every side (read from the store), so a hole near a tile border sees the
    // data across it. "Interior" is interior to the WHOLE grid: the global
    // interior-hole region is computed once from the measured mask and each
    // tile's window takes its slice, so a cell near a tile edge is classified
    // exactly as the in-memory path classifies it. A hole larger than a tile is
    // filled on a downsampled grid built from the store's overviews and
    // upsampled (see fill_large_holes below).
    // The fill window is the tile plus this halo on every side. It is capped so
    // a large tile does not make the window (and fill_holes' working set, which
    // is several arrays per window cell) grow with the square of the tile; holes
    // too wide for the window are left to the coarse pass below.
    const int halo = std::min(tile, 128);
    if (options.interpolation != "disabled") {
        // Holes wider than a per-tile window can see (their coarse EDT reaches
        // beyond a few blocks) go wholly to the whole-grid coarse pass: a rim
        // cell filled from the part of the boundary inside one window differs
        // from the in-memory whole-grid fill far more than the coarse pass does.
        const std::size_t grid_cells = static_cast<std::size_t>(grid.width) *
                                       static_cast<std::size_t>(grid.height);
        const bool has_unmeasured = measured_cell_count < grid_cells;
        const LargeHoleMask large_holes =
            has_unmeasured ? build_large_hole_mask(kind_store, grid, tile) : LargeHoleMask{};
        HoleFillOptions fill_options;
        fill_options.method = options.fill;
        fill_options.interior_only = options.interpolation == "enabled";
        fill_options.sibson_exact_max_sites = options.sibson_exact_max_sites;
        if (options.max_fill_distance > 0.0) {
            const double plane_y = 0.5 * (grid.pixel_center(0, grid.height / 2).y() +
                                          grid.pixel_center(0, 0).y());
            const Eigen::Vector2d metres_per_unit =
                frame.is_local() ? Eigen::Vector2d(1.0, 1.0)
                                 : frame.metres_per_plane_unit(plane_y);
            double cell_metres = grid.pixel_size_x * metres_per_unit.x();
            if (!(cell_metres > 0.0) || !std::isfinite(cell_metres)) {
                cell_metres = grid.pixel_size_x;
            }
            if (cell_metres > 0.0 && std::isfinite(cell_metres)) {
                fill_options.max_distance = options.max_fill_distance / cell_metres;
            }
        }
        // The fill region for interpolation == "enabled": the union of the
        // cameras' ground footprints when cameras exist (the in-memory rule),
        // else the whole-grid interior-hole region. Either way it is a
        // whole-grid statement of "inside the survey", computed once and handed
        // to each tile's window as its slice, so a cell near a tile edge is
        // classified exactly as the in-memory path classifies it.
        std::vector<std::uint8_t> global_region;
        if (options.interpolation == "enabled") {
            // The observed surface's median height is the starting plane each
            // footprint border ray is intersected with; the ray then refines
            // onto the terrain. Read the observed heights from the store.
            // The exact median of the measured heights, streamed from the stores
            // tile by tile (no whole-grid value buffer).
            const double ground_plane_z = streaming_median([&](const ValueSink& sink) {
                std::vector<float> tile_data;
                std::vector<std::uint8_t> kind_tile;
                for (int ty = 0; ty < tile_rows; ++ty) {
                    for (int tx = 0; tx < tile_cols; ++tx) {
                        const std::size_t cells = static_cast<std::size_t>(store.tile_width(tx)) *
                                                  static_cast<std::size_t>(store.tile_height(ty));
                        tile_data.resize(cells);
                        kind_tile.resize(cells);
                        store.read_tile(tx, ty, tile_data.data());
                        kind_store.read_tile(tx, ty, kind_tile.data());
                        for (std::size_t i = 0; i < cells; ++i) {
                            if ((kind_tile[i] & kCellMeasured) != 0U) {
                                sink(static_cast<double>(tile_data[i]));
                            }
                        }
                    }
                }
            });
            // Nearest-neighbour lookup of the observed surface, so each footprint
            // border ray lands on the terrain it actually sees. Reads the stores.
            const SurfaceHeightFn surface_height =
                [&grid, &store, &kind_store](double x, double y) -> double {
                const Eigen::Vector2d p = grid.to_pixel(x, y);
                const int col = static_cast<int>(std::floor(p.x()));
                const int row = static_cast<int>(std::floor(p.y()));
                if (!grid.contains_pixel(col, row)) {
                    return std::numeric_limits<double>::quiet_NaN();
                }
                const Eigen::Vector2d centre = grid.pixel_center(col, row);
                if ((kind_store.sample(centre.x(), centre.y(), std::uint8_t{0}) &
                     kCellMeasured) == 0U) {
                    return std::numeric_limits<double>::quiet_NaN();
                }
                return static_cast<double>(
                    store.sample(centre.x(), centre.y(),
                                 std::numeric_limits<float>::quiet_NaN()));
            };
            const Eigen::Vector2d mid = grid.pixel_center(grid.width / 2, grid.height / 2);
            const double ground_local_z =
                std::isfinite(ground_plane_z)
                    ? frame.to_local(Eigen::Vector3d(mid.x(), mid.y(), ground_plane_z)).z()
                    : ground_plane_z;
            FootprintRegion footprint =
                build_footprint_region(chunk, frame, grid, ground_local_z, surface_height);
            if (footprint.any) {
                global_region = std::move(footprint.cells);
            } else {
                const bool has_cameras = std::any_of(
                    chunk.cameras().begin(), chunk.cameras().end(),
                    [](const Camera& camera) { return camera.enabled; });
                if (has_cameras) {
                    log(LogLevel::Warn)
                        << "BuildDem: no camera ground footprint could be computed; falling "
                           "back to interior-only hole filling";
                }
                // interior_hole_region scans whole rows and columns, so this
                // fallback materialises the measured mask once (one byte per
                // cell) and drops it when the region has been built.
                std::vector<std::uint8_t> measured_mask(
                    static_cast<std::size_t>(grid.width) * static_cast<std::size_t>(grid.height),
                    0U);
                kind_store.read_window(0, 0, grid.width, grid.height, std::uint8_t{0},
                                       measured_mask.data());
                for (std::uint8_t& m : measured_mask) {
                    m = (m & kCellMeasured) != 0U ? std::uint8_t{1} : std::uint8_t{0};
                }
                global_region = interior_hole_region(grid.width, grid.height, measured_mask);
            }
        }
        if (checkpoint) {
            checkpoint->mark(k_fill_begun, "1");
            checkpoint->flush();
        }
        // A resumed run skipped the already-filled tiles and cannot know from
        // the remaining ones whether they left nodata for the coarse pass, so
        // always offer them to it; it writes only cells still nodata, so the
        // output equals a fresh run either way.
        bool need_large_hole_fill = fill_start > 0;
        for (int ty = 0; ty < tile_rows; ++ty) {
            for (int tx = 0; tx < tile_cols; ++tx) {
                const std::size_t linear = static_cast<std::size_t>(ty) *
                                               static_cast<std::size_t>(tile_cols) +
                                           static_cast<std::size_t>(tx);
                if (linear < fill_start) {
                    continue;  // filled by the interrupted run, in this very order
                }
                if (cancel_requested()) {
                    stop_for_cancel();
                }
                const int tw = store.tile_width(tx);
                const int th = store.tile_height(ty);
                const int x0 = tx * tile;
                const int y0 = ty * tile;
                const int hx0 = std::max(0, x0 - halo);
                const int hy0 = std::max(0, y0 - halo);
                const int hx1 = std::min(grid.width, x0 + tw + halo);
                const int hy1 = std::min(grid.height, y0 + th + halo);
                const int hw = hx1 - hx0;
                const int hh = hy1 - hy0;
                std::vector<float> window(static_cast<std::size_t>(hw) * static_cast<std::size_t>(hh));
                store.read_window(hx0, hy0, hw, hh, std::numeric_limits<float>::quiet_NaN(),
                                  window.data());
                std::vector<std::uint8_t> kind_window(window.size(), 0U);
                kind_store.read_window(hx0, hy0, hw, hh, std::uint8_t{0}, kind_window.data());
                // The window's data are the MEASURED cells only. Earlier tiles
                // wrote their fills into the store and those values appear in this
                // window's halo; treating them as valid would make the EDT and
                // neighbour search use approximations as if they were measured,
                // so a filled cell could seed the cascade into the next tile.
                std::vector<std::uint8_t> measured(window.size(), 0U);
                bool any_unmeasured = false;
                for (std::size_t i = 0; i < window.size(); ++i) {
                    measured[i] = ((kind_window[i] & kCellMeasured) != 0U &&
                                   std::isfinite(window[i]))
                                      ? std::uint8_t{1}
                                      : std::uint8_t{0};
                    if (measured[i] == 0U) {
                        window[i] = std::numeric_limits<float>::quiet_NaN();
                        any_unmeasured = true;
                    }
                }
                if (!any_unmeasured) {
                    // Every cell in the window is measured and the tile holds its
                    // aggregated values already: no fill or EDT is needed.
                    if (checkpoint) {
                        checkpoint->mark(k_fill_next, std::to_string(linear + 1U));
                    }
                    continue;
                }
                // Distance from each window cell to its nearest measured cell in
                // the window, taken before the fill changes its validity mask. A
                // cell farther than the halo from every measured cell cannot know
                // whether a measured cell beyond the other window edge is nearer,
                // and its natural neighbour / IDW support reaches boundary data
                // this window does not hold; those cells are left for the
                // whole-grid coarse pass below instead of being filled from a
                // partial rim.
                const NearestSites window_edt = nearest_sites(hw, hh, measured);
                std::vector<std::uint8_t> valid = measured;
                HoleFillOptions window_options = fill_options;
                if (!global_region.empty()) {
                    // Hand the window its slice of the global interior region;
                    // the region is the authority, so interior_only is off.
                    window_options.interior_only = false;
                    window_options.region.resize(window.size());
                    for (int y = 0; y < hh; ++y) {
                        for (int x = 0; x < hw; ++x) {
                            const std::size_t gi =
                                static_cast<std::size_t>(hy0 + y) *
                                    static_cast<std::size_t>(grid.width) +
                                static_cast<std::size_t>(hx0 + x);
                            window_options.region[static_cast<std::size_t>(y) *
                                                      static_cast<std::size_t>(hw) +
                                                  static_cast<std::size_t>(x)] =
                                global_region[gi];
                        }
                    }
                }
                fill_holes(hw, hh, window, valid, window_options);
                // Write back only the tile's own cells (the halo is another
                // tile's responsibility). A filled cell whose nearest valid
                // cell in the window is beyond the halo is left nodata for the
                // whole-grid coarse pass.
                std::vector<float> tile_data(static_cast<std::size_t>(tw) * static_cast<std::size_t>(th));
                for (int y = 0; y < th; ++y) {
                    for (int x = 0; x < tw; ++x) {
                        const std::size_t wi =
                            static_cast<std::size_t>(y0 + y - hy0) * static_cast<std::size_t>(hw) +
                            static_cast<std::size_t>(x0 + x - hx0);
                        bool keep_cell = valid[wi] != 0U;
                        if (keep_cell && measured[wi] == 0U) {
                            const bool window_reach =
                                static_cast<double>(window_edt.distance[wi]) <=
                                static_cast<double>(halo);
                            keep_cell = window_reach &&
                                        !large_holes.contains(x0 + x, y0 + y);
                        }
                        tile_data[static_cast<std::size_t>(y) * static_cast<std::size_t>(tw) +
                                  static_cast<std::size_t>(x)] =
                            keep_cell ? window[wi] : std::numeric_limits<float>::quiet_NaN();
                        if (!keep_cell &&
                            (global_region.empty() ||
                             global_region[static_cast<std::size_t>(y0 + y) *
                                               static_cast<std::size_t>(grid.width) +
                                           static_cast<std::size_t>(x0 + x)] != 0U)) {
                            need_large_hole_fill = true;
                        }
                    }
                }
                store.write_tile(tx, ty, tile_data.data());
                if (checkpoint) {
                    // Recorded after the write; Checkpoint flushes every 32 marks, and
                    // a cancel flushes the exact count. A stale durable value only makes
                    // the resume redo more aggregation, never less.
                    const std::string next = timed_checkpoint_work(
                        [&]() { return std::to_string(linear + 1U); });
                    checkpoint->mark(k_fill_next, next);
                }
            }
        }
        // From here on the stores are changed in place by passes that cannot be
        // repeated, so a cancel is no longer taken and a crash restarts the build.
        begin_tail();
        // Cells farther than a halo from any valid cell inside their tile's
        // window (including every cell of a hole wider than the window) were
        // left nodata above. Fill those on a downsampled copy of the whole
        // grid built from measured cells and upsample into the still-nodata
        // cells.
        if (need_large_hole_fill && has_unmeasured) {
            fill_large_holes(store, grid, kind_store, global_region, fill_options);
        }
    }
    begin_tail();
    tick(0.7);

    // -- TGV^2 smoothing, tile by tile from the store ------------------------
    // Reuse the existing tiled solver: read each tile plus its overlap halo from
    // the store, solve it, and write the tile's core back. The ramp weights and
    // the coarse warm start are the solver's own; this driver only moves the
    // data between the store and the solver. The data term is the hole-filled
    // surface (observed cells carry their measured height, interpolated cells
    // the value fill_holes produced), and the weight is the per-cell confidence
    // normalised to median 1 and clamped to [0, 4] exactly as the in-memory
    // path does -- the median is taken over the whole grid's measured cells.
    if (options.tgv && source_label != "model") {
        const double plane_y = 0.5 * (grid.pixel_center(0, grid.height / 2).y() +
                                      grid.pixel_center(0, 0).y());
        const Eigen::Vector2d metres_per_unit =
            frame.is_local() ? Eigen::Vector2d(1.0, 1.0)
                             : frame.metres_per_plane_unit(plane_y);
        double cell_size = grid.pixel_size_x * metres_per_unit.x();
        if (!(cell_size > 0.0) || !std::isfinite(cell_size)) {
            cell_size = grid.pixel_size_x;
        }
        // The median measured confidence, over the whole grid's measured cells
        // (repaired-only cells excluded, so their near-zero weight cannot drag
        // the reference down), matching the in-memory rule. Streamed from the
        // confidence and kind stores tile by tile.
        const double median_streamed = streaming_median([&](const ValueSink& sink) {
            std::vector<float> conf_tile;
            std::vector<std::uint8_t> kind_tile;
            for (int ty = 0; ty < tile_rows; ++ty) {
                for (int tx = 0; tx < tile_cols; ++tx) {
                    const std::size_t cells = static_cast<std::size_t>(store.tile_width(tx)) *
                                              static_cast<std::size_t>(store.tile_height(ty));
                    conf_tile.resize(cells);
                    kind_tile.resize(cells);
                    confidence_store.read_tile(tx, ty, conf_tile.data());
                    kind_store.read_tile(tx, ty, kind_tile.data());
                    for (std::size_t i = 0; i < cells; ++i) {
                        if ((kind_tile[i] & kCellMeasured) != 0U &&
                            (kind_tile[i] & kCellRepairedOnly) == 0U) {
                            sink(static_cast<double>(conf_tile[i]));
                        }
                    }
                }
            }
        });
        const double median_confidence = std::isfinite(median_streamed) ? median_streamed : 0.0;
        // The TGV data weight of one cell from its kind bits and fused confidence.
        const auto cell_weight = [&](std::uint8_t kind, float confidence) -> float {
            if ((kind & kCellMeasured) != 0U && (kind & kCellRepairedOnly) == 0U) {
                float w = confidence;
                if (median_confidence > 0.0) {
                    w = static_cast<float>(static_cast<double>(w) / median_confidence);
                    w = std::min(std::max(w, 0.0F), 4.0F);
                }
                return w;
            }
            if ((kind & kCellRepairedOnly) != 0U) {
                return kRepairedCellWeightCap;
            }
            return 1.0F;  // interpolated cell: ordinary unit weight
        };
        if (options.tgv_tiled) {
            // tgv_tiled mirrors the in-memory tiled solver window for window: the
            // same equal-split partition by tgv_tile, the same overlap ramps, the
            // same warm start (the filled surface, zero where nothing is valid)
            // and the same ramp-weighted blend of overlapping windows. Each window
            // is read from the stores, solved with the untiled solver and added to
            // a scratch accumulation store; one final pass normalises by the
            // (separable) total ramp weight. Only one window is ever resident.
            if (options.tgv_tile < 16) {
                throw ValueError("tgv tile must be at least 16 cells (got " +
                                 std::to_string(options.tgv_tile) + ")");
            }
            if (options.tgv_overlap < 0 || options.tgv_overlap > options.tgv_tile / 2) {
                throw ValueError("tgv overlap must be within [0, tile / 2] (got " +
                                 std::to_string(options.tgv_overlap) + ")");
            }
            const int width = grid.width;
            const int height = grid.height;
            const int tgv_overlap = options.tgv_overlap;
            const int ramp = 2 * tgv_overlap;
            // The solver's rule: skip smoothing entirely when no cell has weight.
            bool any_weight = false;
            for (int ty = 0; ty < tile_rows && !any_weight; ++ty) {
                for (int tx = 0; tx < tile_cols && !any_weight; ++tx) {
                    const std::size_t cells = static_cast<std::size_t>(store.tile_width(tx)) *
                                              static_cast<std::size_t>(store.tile_height(ty));
                    std::vector<float> tile_data(cells);
                    std::vector<float> conf_tile(cells);
                    std::vector<std::uint8_t> kind_tile(cells);
                    store.read_tile(tx, ty, tile_data.data());
                    confidence_store.read_tile(tx, ty, conf_tile.data());
                    kind_store.read_tile(tx, ty, kind_tile.data());
                    for (std::size_t i = 0; i < cells; ++i) {
                        if (std::isfinite(tile_data[i]) &&
                            cell_weight(kind_tile[i], conf_tile[i]) > 0.0F) {
                            any_weight = true;
                            break;
                        }
                    }
                }
            }
            if (any_weight) {
                const auto split_points = [](int n, int count) {
                    std::vector<int> points(static_cast<std::size_t>(count) + 1U);
                    for (int i = 0; i <= count; ++i) {
                        points[static_cast<std::size_t>(i)] = static_cast<int>(
                            (static_cast<long long>(n) * i) / count);
                    }
                    return points;
                };
                const auto ramp_weight = [ramp](int x, int b, bool lo_interior,
                                                bool hi_interior) {
                    double w = 1.0;
                    if (ramp > 0) {
                        if (lo_interior) {
                            w = std::min(w, (static_cast<double>(x) + 0.5) /
                                                static_cast<double>(ramp));
                        }
                        if (hi_interior) {
                            w = std::min(w, (static_cast<double>(b - 1 - x) + 0.5) /
                                                static_cast<double>(ramp));
                        }
                    }
                    return w;
                };
                const int nx = (width + options.tgv_tile - 1) / options.tgv_tile;
                const int ny = (height + options.tgv_tile - 1) / options.tgv_tile;
                const std::vector<int> xs = split_points(width, nx);
                const std::vector<int> ys = split_points(height, ny);
                std::vector<double> total_x(static_cast<std::size_t>(width), 0.0);
                std::vector<double> total_y(static_cast<std::size_t>(height), 0.0);
                for (int tx = 0; tx < nx; ++tx) {
                    const int a = std::max(0, xs[static_cast<std::size_t>(tx)] - tgv_overlap);
                    const int b =
                        std::min(width, xs[static_cast<std::size_t>(tx) + 1U] + tgv_overlap);
                    for (int x = a; x < b; ++x) {
                        total_x[static_cast<std::size_t>(x)] +=
                            ramp_weight(x - a, b - a, a > 0, b < width);
                    }
                }
                for (int ty = 0; ty < ny; ++ty) {
                    const int a = std::max(0, ys[static_cast<std::size_t>(ty)] - tgv_overlap);
                    const int b =
                        std::min(height, ys[static_cast<std::size_t>(ty) + 1U] + tgv_overlap);
                    for (int y = a; y < b; ++y) {
                        total_y[static_cast<std::size_t>(y)] +=
                            ramp_weight(y - a, b - a, a > 0, b < height);
                    }
                }
                TiledRasterOptions<float> accum_options;
                accum_options.tile_size = tile;
                accum_options.channels = 1;
                accum_options.grid = grid;
                accum_options.root = scratch->file("tgv-accum");
                accum_options.source = "BuildDem out-of-core tgv accumulation";
                accum_options.memory_cache_bytes = 16ULL * 1024ULL * 1024ULL;
                auto accum_ptr = std::make_unique<TiledRasterStore<float>>(
                    TiledRasterStore<float>::create(accum_options, gate));
                TiledRasterStore<float>& accum_store = *accum_ptr;
                // Zero every tile first: a window write read-modify-writes the
                // tiles it touches and an unwritten tile reads back as nodata.
                for (int ty = 0; ty < tile_rows; ++ty) {
                    for (int tx = 0; tx < tile_cols; ++tx) {
                        const std::vector<float> zeros(
                            static_cast<std::size_t>(store.tile_width(tx)) *
                                static_cast<std::size_t>(store.tile_height(ty)),
                            0.0F);
                        accum_store.write_tile(tx, ty, zeros.data());
                    }
                }
                for (int ty = 0; ty < ny; ++ty) {
                    for (int tx = 0; tx < nx; ++tx) {
                        const int x0 =
                            std::max(0, xs[static_cast<std::size_t>(tx)] - tgv_overlap);
                        const int x1 = std::min(
                            width, xs[static_cast<std::size_t>(tx) + 1U] + tgv_overlap);
                        const int y0 =
                            std::max(0, ys[static_cast<std::size_t>(ty)] - tgv_overlap);
                        const int y1 = std::min(
                            height, ys[static_cast<std::size_t>(ty) + 1U] + tgv_overlap);
                        const int tw = x1 - x0;
                        const int th = y1 - y0;
                        const std::size_t tcount =
                            static_cast<std::size_t>(tw) * static_cast<std::size_t>(th);
                        std::vector<float> window(tcount);
                        std::vector<float> conf_win(tcount);
                        std::vector<std::uint8_t> kind_win(tcount);
                        store.read_window(x0, y0, tw, th,
                                          std::numeric_limits<float>::quiet_NaN(),
                                          window.data());
                        confidence_store.read_window(x0, y0, tw, th, 0.0F, conf_win.data());
                        kind_store.read_window(x0, y0, tw, th, std::uint8_t{0},
                                               kind_win.data());
                        std::vector<float> tf(tcount, 0.0F);
                        std::vector<float> tc(tcount, 0.0F);
                        std::vector<float> tu(tcount, 0.0F);
                        bool tile_observed = false;
                        for (std::size_t i = 0; i < tcount; ++i) {
                            if (!std::isfinite(window[i])) {
                                continue;
                            }
                            const float f_value = static_cast<float>(
                                static_cast<double>(window[i]) / cell_size);
                            tu[i] = f_value;  // warm start from the filled surface
                            const float w = cell_weight(kind_win[i], conf_win[i]);
                            tc[i] = w;
                            if (w > 0.0F) {
                                tf[i] = f_value;
                                tile_observed = true;
                            }
                        }
                        if (tile_observed) {
                            TgvOptions tgv_options = options.tgv_options;
                            tgv2_denoise(tw, th, tf, tc, tu, tgv_options);
                        }
                        const bool lo_x = x0 > 0;
                        const bool hi_x = x1 < width;
                        const bool lo_y = y0 > 0;
                        const bool hi_y = y1 < height;
                        std::vector<float> sum(tcount);
                        accum_store.read_window(x0, y0, tw, th, 0.0F, sum.data());
                        for (int y = 0; y < th; ++y) {
                            const double wy = ramp_weight(y, th, lo_y, hi_y);
                            for (int x = 0; x < tw; ++x) {
                                const double w = wy * ramp_weight(x, tw, lo_x, hi_x);
                                const std::size_t i = static_cast<std::size_t>(y) *
                                                          static_cast<std::size_t>(tw) +
                                                      static_cast<std::size_t>(x);
                                sum[i] += static_cast<float>(w * static_cast<double>(tu[i]));
                            }
                        }
                        accum_store.write_window(x0, y0, tw, th, sum.data());
                    }
                }
                // Normalise by the total ramp weight and write the smoothed heights.
                for (int ty = 0; ty < tile_rows; ++ty) {
                    for (int tx = 0; tx < tile_cols; ++tx) {
                        const int tw = store.tile_width(tx);
                        const int th = store.tile_height(ty);
                        const int x0 = tx * tile;
                        const int y0 = ty * tile;
                        const std::size_t cells =
                            static_cast<std::size_t>(tw) * static_cast<std::size_t>(th);
                        std::vector<float> tile_data(cells);
                        std::vector<float> sum(cells);
                        store.read_tile(tx, ty, tile_data.data());
                        accum_store.read_tile(tx, ty, sum.data());
                        for (int y = 0; y < th; ++y) {
                            for (int x = 0; x < tw; ++x) {
                                const std::size_t i = static_cast<std::size_t>(y) *
                                                          static_cast<std::size_t>(tw) +
                                                      static_cast<std::size_t>(x);
                                if (!std::isfinite(tile_data[i])) {
                                    continue;
                                }
                                const double w = total_x[static_cast<std::size_t>(x0 + x)] *
                                                 total_y[static_cast<std::size_t>(y0 + y)];
                                const double u_value =
                                    w > 0.0 ? static_cast<double>(sum[i]) / w : 0.0;
                                tile_data[i] = static_cast<float>(u_value * cell_size);
                            }
                        }
                        store.write_tile(tx, ty, tile_data.data());
                    }
                }
                accum_ptr.reset();
                std::error_code accum_error;
                std::filesystem::remove_all(scratch->file("tgv-accum"), accum_error);
            }
        } else {
        const int overlap = std::max(0, std::min(tile / 2, options.tgv_overlap));
        // Two-level scheme: solve a coarse version of the WHOLE grid first (a
        // confidence-weighted block average at most about one tile in size), so
        // each window's refine starts from the global low-frequency shape a
        // single tile cannot see. Without this a per-window solve drifts from
        // the whole-grid solve on the low frequencies (the test measured ~2% of
        // cells outside 1e-2 of the range). This mirrors the tiled solver's own
        // coarse solve, but reads the store instead of a whole-grid buffer.
        int coarse_scale = std::max((grid.width + tile - 1) / tile,
                                    (grid.height + tile - 1) / tile);
        // Keep the coarse grid small: at most 128k cells (a few hundred cells a
        // side), so its solver working set stays far below one window's.
        constexpr long long kMaxCoarseCells = 131072;
        while (static_cast<long long>((grid.width + coarse_scale - 1) / coarse_scale) *
                   static_cast<long long>((grid.height + coarse_scale - 1) / coarse_scale) >
               kMaxCoarseCells) {
            ++coarse_scale;
        }
        while (coarse_scale > 1 &&
               (grid.width / coarse_scale < 2 || grid.height / coarse_scale < 2)) {
            --coarse_scale;
        }
        std::vector<float> coarse_u;
        int coarse_w = 0;
        int coarse_h = 0;
        if (coarse_scale >= 2) {
            coarse_w = (grid.width + coarse_scale - 1) / coarse_scale;
            coarse_h = (grid.height + coarse_scale - 1) / coarse_scale;
            std::vector<float> cf(static_cast<std::size_t>(coarse_w) *
                                      static_cast<std::size_t>(coarse_h),
                                  0.0F);
            std::vector<float> cc(cf.size(), 0.0F);
            // Accumulate the coarse data term from the store, tile by tile.
            for (int ty = 0; ty < tile_rows; ++ty) {
                for (int tx = 0; tx < tile_cols; ++tx) {
                    const int tw = store.tile_width(tx);
                    const int th = store.tile_height(ty);
                    const int x0 = tx * tile;
                    const int y0 = ty * tile;
                    std::vector<float> tile_data(static_cast<std::size_t>(tw) *
                                                 static_cast<std::size_t>(th));
                    store.read_tile(tx, ty, tile_data.data());
                    std::vector<float> conf_tile(tile_data.size());
                    std::vector<std::uint8_t> kind_tile(tile_data.size());
                    confidence_store.read_tile(tx, ty, conf_tile.data());
                    kind_store.read_tile(tx, ty, kind_tile.data());
                    for (int y = 0; y < th; ++y) {
                        for (int x = 0; x < tw; ++x) {
                            const std::size_t ti =
                                static_cast<std::size_t>(y) * static_cast<std::size_t>(tw) +
                                static_cast<std::size_t>(x);
                            if (!std::isfinite(tile_data[ti])) {
                                continue;
                            }
                            const int gx = x0 + x;
                            const int gy = y0 + y;
                            const float w = cell_weight(kind_tile[ti], conf_tile[ti]);
                            const int cx = gx / coarse_scale;
                            const int cy = gy / coarse_scale;
                            const std::size_t ci =
                                static_cast<std::size_t>(cy) *
                                    static_cast<std::size_t>(coarse_w) +
                                static_cast<std::size_t>(cx);
                            cf[ci] += w * static_cast<float>(static_cast<double>(tile_data[ti]) /
                                                             cell_size);
                            cc[ci] += w;
                        }
                    }
                }
            }
            // Normalise the coarse data term to a weighted mean per coarse cell.
            for (std::size_t i = 0; i < cf.size(); ++i) {
                if (cc[i] > 0.0F) {
                    cf[i] /= cc[i];
                }
            }
            TgvOptions coarse_options = options.tgv_options;
            tgv2_denoise(coarse_w, coarse_h, cf, cc, coarse_u, coarse_options);
        }
        // Bilinear sample of the coarse solution at a fine cell, in fine-cell
        // height units (the coarse solve is in coarse-cell units, so multiply by
        // the scale). Returns NaN when there is no coarse field.
        const auto coarse_sample = [&](int gx, int gy) -> float {
            if (coarse_u.empty()) {
                return std::numeric_limits<float>::quiet_NaN();
            }
            const double s = static_cast<double>(coarse_scale);
            const double cu = (static_cast<double>(gx) + 0.5) / s - 0.5;
            const double cv = (static_cast<double>(gy) + 0.5) / s - 0.5;
            const int c0 = static_cast<int>(std::floor(cu));
            const int r0 = static_cast<int>(std::floor(cv));
            const double fx = cu - static_cast<double>(c0);
            const double fy = cv - static_cast<double>(r0);
            double acc = 0.0;
            double wsum = 0.0;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const int cc2 = std::clamp(c0 + dx, 0, coarse_w - 1);
                    const int rr2 = std::clamp(r0 + dy, 0, coarse_h - 1);
                    const double w = (dx == 0 ? 1.0 - fx : fx) * (dy == 0 ? 1.0 - fy : fy);
                    acc += w * static_cast<double>(
                                   coarse_u[static_cast<std::size_t>(rr2) *
                                                static_cast<std::size_t>(coarse_w) +
                                            static_cast<std::size_t>(cc2)]);
                    wsum += w;
                }
            }
            return wsum > 0.0 ? static_cast<float>(acc / wsum * s) : 0.0F;
        };
        // Solve in blocks of at most 256 cells (plus the overlap halo) so one
        // window's solver working set stays small whatever the store tile is. The
        // windows read the UNSMOOTHED heights from the store and write their
        // smoothed cores to a scratch store, so no window's data term depends on
        // the order the windows run in; a final pass copies the result back.
        const int block = std::max(16, std::min(tile, 256));
        const int block_cols = (grid.width + block - 1) / block;
        const int block_rows = (grid.height + block - 1) / block;
        TiledRasterOptions<float> smooth_options;
        smooth_options.tile_size = tile;
        smooth_options.channels = 1;
        smooth_options.grid = grid;
        smooth_options.root = scratch->file("tgv-out");
        smooth_options.source = "BuildDem out-of-core tgv output";
        smooth_options.memory_cache_bytes = 16ULL * 1024ULL * 1024ULL;
        auto smooth_ptr = std::make_unique<TiledRasterStore<float>>(
            TiledRasterStore<float>::create(smooth_options, gate));
        TiledRasterStore<float>& smooth_store = *smooth_ptr;
        for (int ty = 0; ty < block_rows; ++ty) {
            for (int tx = 0; tx < block_cols; ++tx) {
                const int x0 = tx * block;
                const int y0 = ty * block;
                const int tw = std::min(block, grid.width - x0);
                const int th = std::min(block, grid.height - y0);
                const int hx0 = std::max(0, x0 - overlap);
                const int hy0 = std::max(0, y0 - overlap);
                const int hx1 = std::min(grid.width, x0 + tw + overlap);
                const int hy1 = std::min(grid.height, y0 + th + overlap);
                const int hw = hx1 - hx0;
                const int hh = hy1 - hy0;
                const std::size_t hcount =
                    static_cast<std::size_t>(hw) * static_cast<std::size_t>(hh);
                std::vector<float> window(hcount);
                store.read_window(hx0, hy0, hw, hh, std::numeric_limits<float>::quiet_NaN(),
                                  window.data());
                std::vector<float> conf_win(hcount);
                std::vector<std::uint8_t> kind_win(hcount);
                confidence_store.read_window(hx0, hy0, hw, hh, 0.0F, conf_win.data());
                kind_store.read_window(hx0, hy0, hw, hh, std::uint8_t{0}, kind_win.data());
                std::vector<float> f(hcount, 0.0F);
                std::vector<float> weights(hcount, 0.0F);
                std::vector<float> u(hcount, 0.0F);
                bool any_weight = false;
                for (int y = 0; y < hh; ++y) {
                    for (int x = 0; x < hw; ++x) {
                        const std::size_t hi =
                            static_cast<std::size_t>(y) * static_cast<std::size_t>(hw) +
                            static_cast<std::size_t>(x);
                        if (!std::isfinite(window[hi])) {
                            continue;
                        }
                        f[hi] = static_cast<float>(static_cast<double>(window[hi]) / cell_size);
                        u[hi] = f[hi];
                        const float w = cell_weight(kind_win[hi], conf_win[hi]);
                        weights[hi] = w;
                        any_weight = any_weight || w > 0.0F;
                    }
                }
                // Seed the unobserved cells from the coarse whole-grid solution:
                // the low-frequency shape a single tile cannot see. Observed
                // cells keep their own data as the warm start (the convex problem
                // then reaches the same minimum as the whole-grid solve).
                if (!coarse_u.empty()) {
                    for (int y = 0; y < hh; ++y) {
                        for (int x = 0; x < hw; ++x) {
                            const std::size_t hi =
                                static_cast<std::size_t>(y) * static_cast<std::size_t>(hw) +
                                static_cast<std::size_t>(x);
                            if (weights[hi] > 0.0F) {
                                continue;  // observed / interpolated: keep its data
                            }
                            const float seed = coarse_sample(hx0 + x, hy0 + y);
                            if (std::isfinite(seed)) {
                                u[hi] = static_cast<float>(static_cast<double>(seed) / cell_size);
                            }
                        }
                    }
                }
                if (any_weight) {
                    // Solve the window (one tile plus its halo) with the UNTILED
                    // solver: the window is already the tile, so re-tiling it
                    // would nest a second set of seams inside the first. The
                    // halo gives the core the boundary context the whole-grid
                    // solve would see, so the core matches it closely.
                    TgvOptions tgv_options = options.tgv_options;
                    tgv2_denoise(hw, hh, f, weights, u, tgv_options);
                }
                std::vector<float> tile_data(static_cast<std::size_t>(tw) * static_cast<std::size_t>(th));
                for (int y = 0; y < th; ++y) {
                    for (int x = 0; x < tw; ++x) {
                        const std::size_t hi =
                            static_cast<std::size_t>(y0 + y - hy0) * static_cast<std::size_t>(hw) +
                            static_cast<std::size_t>(x0 + x - hx0);
                        float value = std::numeric_limits<float>::quiet_NaN();
                        if (std::isfinite(window[hi])) {
                            value = static_cast<float>(static_cast<double>(u[hi]) * cell_size);
                        }
                        tile_data[static_cast<std::size_t>(y) * static_cast<std::size_t>(tw) +
                                  static_cast<std::size_t>(x)] = value;
                    }
                }
                smooth_store.write_window(x0, y0, tw, th, tile_data.data());
            }
        }
        // Every cell was written by exactly one block: copy the smoothed
        // heights over the filled ones, tile by tile.
        for (int ty = 0; ty < tile_rows; ++ty) {
            for (int tx = 0; tx < tile_cols; ++tx) {
                std::vector<float> tile_data(static_cast<std::size_t>(store.tile_width(tx)) *
                                             static_cast<std::size_t>(store.tile_height(ty)));
                smooth_store.read_tile(tx, ty, tile_data.data());
                store.write_tile(tx, ty, tile_data.data());
            }
        }
        smooth_ptr.reset();
        std::error_code smooth_error;
        std::filesystem::remove_all(scratch->file("tgv-out"), smooth_error);
        }
    }
    tick(0.95);

    // -- step-edge refinement (explicit "on" only) ---------------------------
    // refine_edges is a whole-grid operator: it region-grows aligned gradient
    // evidence and fits one line per segment across the whole grid, so it cannot
    // run per tile without breaking segments at tile borders. Under "auto" the
    // store path is skipped entirely (see choose_out_of_core) and the in-memory
    // path applies it. An explicit "on" still runs the store path, so this pass
    // materialises the grid for the refinement alone, writes the refined cells
    // back, and drops the buffer -- the rest of the build stays out of core.
    if (options.refine_edges && (source_label == "depth_maps" || source_label == "point_cloud")) {
        const std::size_t grid_cells =
            static_cast<std::size_t>(grid.width) * static_cast<std::size_t>(grid.height);
        std::vector<float> heights(grid_cells, std::numeric_limits<float>::quiet_NaN());
        for (int ty = 0; ty < tile_rows; ++ty) {
            for (int tx = 0; tx < tile_cols; ++tx) {
                const int tw = store.tile_width(tx);
                const int th = store.tile_height(ty);
                const int x0 = tx * tile;
                const int y0 = ty * tile;
                std::vector<float> tile_data(static_cast<std::size_t>(tw) *
                                             static_cast<std::size_t>(th));
                store.read_tile(tx, ty, tile_data.data());
                for (int y = 0; y < th; ++y) {
                    for (int x = 0; x < tw; ++x) {
                        heights[static_cast<std::size_t>(y0 + y) *
                                    static_cast<std::size_t>(grid.width) +
                                static_cast<std::size_t>(x0 + x)] =
                            tile_data[static_cast<std::size_t>(y) *
                                          static_cast<std::size_t>(tw) +
                                      static_cast<std::size_t>(x)];
                    }
                }
            }
        }
        // Only MEASURED cells are evidence and only they are rewritten.
        std::vector<std::uint8_t> measured_cells(grid_cells, 0U);
        kind_store.read_window(0, 0, grid.width, grid.height, std::uint8_t{0},
                               measured_cells.data());
        for (std::size_t i = 0; i < measured_cells.size(); ++i) {
            measured_cells[i] = (measured_cells[i] & kCellMeasured) != 0U &&
                                        (measured_cells[i] & kCellRepairedOnly) == 0U
                                    ? std::uint8_t{1}
                                    : std::uint8_t{0};
        }
        const double plane_y = 0.5 * (grid.pixel_center(0, grid.height / 2).y() +
                                      grid.pixel_center(0, 0).y());
        const Eigen::Vector2d metres_per_unit =
            frame.is_local() ? Eigen::Vector2d(1.0, 1.0)
                             : frame.metres_per_plane_unit(plane_y);
        double cell_size_x = grid.pixel_size_x * metres_per_unit.x();
        if (!(cell_size_x > 0.0) || !std::isfinite(cell_size_x)) {
            cell_size_x = grid.pixel_size_x;
        }
        double cell_size_y = grid.pixel_size_y * metres_per_unit.y();
        if (!(cell_size_y > 0.0) || !std::isfinite(cell_size_y)) {
            cell_size_y = grid.pixel_size_y;
        }
        StepEdgeOptions step_options;
        step_options.min_height = options.step_min_height;
        step_options.min_length = options.step_min_length;
        const int segments = refine_step_edges(heights, measured_cells, grid.width,
                                                grid.height, cell_size_x, cell_size_y,
                                                step_options);
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "BuildDem: step-edge refinement accepted " << segments
                                << " segment(s)";
        }
        // Write the refined cells back, tile by tile.
        for (int ty = 0; ty < tile_rows; ++ty) {
            for (int tx = 0; tx < tile_cols; ++tx) {
                const int tw = store.tile_width(tx);
                const int th = store.tile_height(ty);
                const int x0 = tx * tile;
                const int y0 = ty * tile;
                std::vector<float> tile_data(static_cast<std::size_t>(tw) *
                                             static_cast<std::size_t>(th));
                for (int y = 0; y < th; ++y) {
                    for (int x = 0; x < tw; ++x) {
                        tile_data[static_cast<std::size_t>(y) *
                                      static_cast<std::size_t>(tw) +
                                  static_cast<std::size_t>(x)] =
                            heights[static_cast<std::size_t>(y0 + y) *
                                        static_cast<std::size_t>(grid.width) +
                                    static_cast<std::size_t>(x0 + x)];
                    }
                }
                store.write_tile(tx, ty, tile_data.data());
            }
        }
    }

    // -- assemble the Elevation ----------------------------------------------
    Elevation elevation;
    elevation.raster.grid = grid;
    elevation.raster.channels = 1;
    elevation.store = std::make_shared<TiledRasterStore<float>>(std::move(store));
    elevation.store_scratch = scratch;
    elevation.set_epsg(frame.epsg());
#if defined(ALPHASHAPE_USE_PROJ)
    if (!frame.is_local()) {
        elevation.crs.wkt = frame.crs().to_wkt();
    }
#endif
    elevation.nodata = -32767.0F;
    elevation.source = source_label;
    elevation.interpolation = options.interpolation;
    // The support mask: 1 where the cell is measured or was interpolated inside
    // the whole grid's measured hull, 0 where the surface was extrapolated
    // beyond it. Same rule as build_support_mask: the hull comes from the per-row
    // measured extremes collected during aggregation, and the final validity is
    // read back from the store tile by tile (a cell is valid when its height is
    // finite). The mask itself is one byte per cell, the Elevation's own field;
    // it stays empty when every valid cell is supported.
    {
        const std::vector<Eigen::Vector2d> measured_hull =
            measured_hull_from_extremes(grid, row_first, row_last);
        const auto classify_tiles = [&](bool fill, std::vector<std::uint8_t>& support) {
            bool any_unsupported = false;
            for (int ty = 0; ty < tile_rows; ++ty) {
                for (int tx = 0; tx < tile_cols; ++tx) {
                    const int tw = elevation.store->tile_width(tx);
                    const int th = elevation.store->tile_height(ty);
                    const int x0 = tx * tile;
                    const int y0 = ty * tile;
                    std::vector<float> tile_data(static_cast<std::size_t>(tw) *
                                                 static_cast<std::size_t>(th));
                    std::vector<std::uint8_t> kind_tile(tile_data.size());
                    elevation.store->read_tile(tx, ty, tile_data.data());
                    kind_store.read_tile(tx, ty, kind_tile.data());
                    for (int y = 0; y < th; ++y) {
                        for (int x = 0; x < tw; ++x) {
                            const std::size_t ti =
                                static_cast<std::size_t>(y) * static_cast<std::size_t>(tw) +
                                static_cast<std::size_t>(x);
                            const bool measured = (kind_tile[ti] & kCellMeasured) != 0U;
                            const bool valid = std::isfinite(tile_data[ti]);
                            std::uint8_t supported = 0U;
                            if (measured) {
                                supported = 1U;
                            } else if (valid) {
                                supported = point_in_convex_polygon(
                                                measured_hull,
                                                grid.pixel_center(x0 + x, y0 + y))
                                                ? std::uint8_t{1}
                                                : std::uint8_t{0};
                                if (supported == 0U) {
                                    any_unsupported = true;
                                    if (!fill) {
                                        return true;
                                    }
                                }
                            }
                            if (fill) {
                                support[static_cast<std::size_t>(y0 + y) *
                                            static_cast<std::size_t>(grid.width) +
                                        static_cast<std::size_t>(x0 + x)] = supported;
                            }
                        }
                    }
                }
            }
            return any_unsupported;
        };
        std::vector<std::uint8_t> unused;
        if (classify_tiles(false, unused)) {
            std::vector<std::uint8_t> support(
                static_cast<std::size_t>(grid.width) * static_cast<std::size_t>(grid.height), 0U);
            classify_tiles(true, support);
            elevation.support = std::move(support);
        }
    }
    // The confidence and kind stores are scratch for this build only: close them
    // and delete their tiles so the asset's scratch directory holds just the DEM.
    confidence_ptr.reset();
    kind_ptr.reset();
    std::error_code remove_error;
    std::filesystem::remove_all(scratch->file("confidence"), remove_error);
    std::filesystem::remove_all(scratch->file("kind"), remove_error);
    if (checkpoint) {
        // Done: no progress file is left, and the folder is the asset's own store
        // from here on, removed with it like any other out-of-core DEM.
        checkpoint->finish();
        scratch->unkeep();
        if (options.checkpoint_work != nullptr) {
            options.checkpoint_work->writes = checkpoint->flush_count();
            options.checkpoint_work->bytes = checkpoint->bytes_written();
            options.checkpoint_work->seconds =
                checkpoint->work_seconds() + checkpoint_extra_seconds;
        }
    }
    tick(1.0);
    return elevation;
}

}  // namespace



Elevation build_dem(const Chunk& chunk, const DemOptions& options,
                    const std::function<void(double)>& progress) {
    const Source source = parse_source(options.source);
    const Interpolation interpolation = parse_interpolation(options.interpolation);
    if (options.fusion != "median" && options.fusion != "robust") {
        throw ValueError("build_dem: fusion must be \"median\" or \"robust\" (got \"" +
                         options.fusion + "\")");
    }
    const auto tick = [&](double fraction) {
        if (progress) {
            progress(fraction);
        }
    };

    std::string source_label = "depth_maps";
    if (source == Source::PointCloud) {
        source_label = "point_cloud";
    } else if (source == Source::Model) {
        source_label = "model";
    } else if (source == Source::TiePoints) {
        source_label = "tie_points";
    }

    if (!options.classes.empty() && source != Source::PointCloud) {
        throw ValueError("build_dem: classes selects dense-cloud points and needs "
                         "source \"point_cloud\" (got \"" +
                         source_label + "\")");
    }

    tick(0.05);
    const SurfaceFrame frame = for_options(chunk, options.crs);

    // -- region / boundary selection (opt-in) ---------------------------------
    // Boundary rings in the plane frame, and the rectangle that bounds the
    // output: the region, the rings' bounding box, or their intersection.
    std::vector<Ring> boundary_rings;
    std::optional<PlaneRect> clip_rect = options.region;
    if (options.clip_to_boundary) {
        for (const Shape& shape : chunk.shapes().features) {
            const bool ring = shape.type == ShapeType::Polygon ||
                              (shape.type == ShapeType::Polyline && shape.closed);
            if (shape.layer != options.boundary_layer || !ring || shape.vertices.size() < 3) {
                continue;
            }
            Ring plane_ring;
            plane_ring.reserve(shape.vertices.size());
            for (const Eigen::Vector3d& v : shape.vertices) {
                const Eigen::Vector3d p = frame.to_plane(v);
                plane_ring.emplace_back(p.x(), p.y());
            }
            boundary_rings.push_back(std::move(plane_ring));
        }
        if (boundary_rings.empty()) {
            throw ValueError("build_dem: clip_to_boundary found no polygon in shape layer \"" +
                             options.boundary_layer + "\"");
        }
        const PlaneRect bounds = rings_bounds(boundary_rings);
        if (clip_rect.has_value()) {
            clip_rect = intersect(*clip_rect, bounds);
            if (!clip_rect.has_value()) {
                throw ValueError("build_dem: the region and the boundary do not overlap");
            }
        } else {
            clip_rect = bounds;
        }
    }

    // -- collect the plane-frame samples / geometry --------------------------
    // The samples go into a spool that holds them in memory up to a cap derived
    // from the active memory limit and spills the rest to a scratch file, so the
    // peak does not grow with the point count. A spool that never reaches its cap
    // is a plain vector and the build below is exactly the in-memory one.
    SampleSpool spool(sample_memory_bytes(options), options.project_path, clip_rect);
    std::vector<double> per_map_gsd;
    ModelSamples model;
    if (source == Source::PointCloud) {
        if (chunk.point_cloud().points.empty()) {
            throw ValueError("No point cloud");
        }
        if (options.classes.empty()) {
            collect_point_cloud_samples(chunk, frame, spool);
        } else {
            collect_point_cloud_samples(chunk, frame, spool,
                                        class_keep_mask(chunk.point_cloud(), options.classes));
            if (spool.offered() == 0) {
                throw ValueError(
                    "build_dem: the point cloud has no points of the selected classes");
            }
        }
    } else if (source == Source::TiePoints) {
        collect_tie_point_samples(chunk, frame, spool);
    } else if (source == Source::DepthMaps) {
        const std::unique_ptr<DepthMapReader> reader = DepthMapReader::for_chunk(chunk);
        if (reader->maps().empty()) {
            throw ValueError("No depth maps");
        }
        DepthSamples collected = collect_depth_map_samples(chunk, *reader, frame, spool);
        per_map_gsd = std::move(collected.per_map_gsd);
    } else {
        if (chunk.model().empty()) {
            throw ValueError("No model");
        }
        model = collect_model_samples(chunk, frame);
    }
    spool.finish();
    if (clip_rect.has_value() && source != Source::Model && spool.size() == 0) {
        throw ValueError("build_dem: no " + source_label +
                         " samples fall inside the region / boundary");
    }
    tick(0.25);

    if (source != Source::Model && spool.offered() == 0) {
        throw ValueError("build_dem: no samples were produced from the " + source_label +
                         " source");
    }
    if (source == Source::Model && model.plane_vertices.empty()) {
        throw ValueError("build_dem: the model has no vertices");
    }
    // A spool that stayed in memory is the ordinary sample vector; one that
    // spilled is streamed from disk and only the store-backed path can consume it.
    const bool samples_spilled = spool.spilled();
    std::vector<PlaneSample> samples;
    if (source != Source::Model && !samples_spilled) {
        samples = spool.take_all();
    }

    // -- resolve the cell size and the grid ----------------------------------
    ClipReport clip;
    PlaneBox box = source == Source::Model ? vertices_box(model.plane_vertices)
                   : samples_spilled       ? spool_box(spool, &clip)
                                           : samples_box(samples, &clip);
    if (clip_rect.has_value()) {
        const PlaneRect box_rect{box.min, box.max};
        const std::optional<PlaneRect> inside = intersect(box_rect, *clip_rect);
        if (!inside.has_value()) {
            throw ValueError("build_dem: the region / boundary does not overlap the " +
                             source_label + " data");
        }
        box.min = inside->min;
        box.max = inside->max;
    }
    // Tell the user when the robust box dropped a far tail: the grid they get
    // then covers the surveyed block, not the outlier, and they should know the
    // extent changed. Reported in metres (a Geographic plane is in degrees).
    if (Log::enabled(LogLevel::Info) && (clip.x_clipped || clip.y_clipped)) {
        const double plane_y = 0.5 * (clip.y_low + clip.y_high);
        const Eigen::Vector2d metres_per_unit =
            frame.is_local() ? Eigen::Vector2d(1.0, 1.0)
                             : frame.metres_per_plane_unit(plane_y);
        const double mx = metres_per_unit.x() > 0.0 ? metres_per_unit.x() : 1.0;
        const double my = metres_per_unit.y() > 0.0 ? metres_per_unit.y() : 1.0;
        const auto span = [](double lo, double hi, double m) {
            std::ostringstream out;
            out.precision(6);
            out << (hi - lo) * m;
            return out.str();
        };
        if (clip.x_clipped) {
            log(LogLevel::Info)
                << "BuildDem: DEM extent clipped from " << span(clip.x_low, clip.x_high, mx)
                << " to " << span(box.min.x(), box.max.x(), mx) << " m on x: "
                << clip.far_samples_x << " far samples ignored";
        }
        if (clip.y_clipped) {
            log(LogLevel::Info)
                << "BuildDem: DEM extent clipped from " << span(clip.y_low, clip.y_high, my)
                << " to " << span(box.min.y(), box.max.y(), my) << " m on y: "
                << clip.far_samples_y << " far samples ignored";
        }
    }
    double resolution = options.resolution;
    if (!(resolution > 0.0)) {
        if (source == Source::Model) {
            resolution = auto_resolution_model(model);  // already in plane units
        } else {
            if (samples_spilled && per_map_gsd.empty()) {
                const PlaneBox core = spool_box(spool);
                const double area =
                    std::abs((core.max.x() - core.min.x()) * (core.max.y() - core.min.y()));
                resolution = round_sig(
                    std::sqrt(area / static_cast<double>(spool.size())), kAutoResolutionDigits);
            } else {
                resolution = auto_resolution(samples, per_map_gsd);
            }
            // The depth-map GSD is a GROUND distance in metres, while the plane
            // it has to be expressed in is degrees for EPSG:4326. Convert with
            // the arc lengths at the surface's own latitude, otherwise the cell
            // would be ~100000x too small. The point-cloud fallback is already a
            // plane-unit spacing (sqrt(plane area / N)) and needs no conversion.
            if (!per_map_gsd.empty() && !frame.is_local()) {
                const double plane_y = 0.5 * (box.max.y() + box.min.y());
                const Eigen::Vector2d metres_per_unit = frame.metres_per_plane_unit(plane_y);
                const double unit_m =
                    std::max(metres_per_unit.x(), metres_per_unit.y());
                if (unit_m > 0.0) {
                    resolution /= unit_m;
                }
            }
        }
    }
    if (!(resolution > 0.0) || !std::isfinite(resolution)) {
        throw ValueError("build_dem: cannot derive a cell size from the " + source_label +
                         " source; pass an explicit resolution");
    }
    if (!(options.resolution > 0.0) && options.max_auto_cells > 0) {
        const double capped = cap_cell_size_for_budget(
            box.max.x() - box.min.x(), box.max.y() - box.min.y(), resolution,
            options.max_auto_cells);
        if (capped > resolution) {
            if (Log::enabled(LogLevel::Info)) {
                log(LogLevel::Info) << "BuildDem: the automatic cell size " << resolution
                                    << " would give more than " << options.max_auto_cells
                                    << " cells; using " << capped
                                    << " to stay within the memory budget (pass an explicit "
                                       "resolution to override)";
            }
            resolution = capped;
        }
    }
    const RasterGrid grid = frame_grid(box, resolution);
    const std::size_t count =
        static_cast<std::size_t>(grid.width) * static_cast<std::size_t>(grid.height);
    if (options.spread_flags != nullptr) {
        options.spread_flags->assign(count, std::uint8_t{0});
    }

    // Cell size in metres (the height unit), for the robust-fusion scale floor.
    // A geographic plane is in degrees, so convert at the grid's latitude, as
    // the TGV block below does.
    const double fusion_plane_y =
        0.5 * (grid.pixel_center(0, grid.height / 2).y() + grid.pixel_center(0, 0).y());
    const Eigen::Vector2d fusion_metres_per_unit = frame.is_local()
                                                       ? Eigen::Vector2d(1.0, 1.0)
                                                       : frame.metres_per_plane_unit(fusion_plane_y);
    double fusion_cell_size = grid.pixel_size_x * fusion_metres_per_unit.x();
    if (!(fusion_cell_size > 0.0) || !std::isfinite(fusion_cell_size)) {
        fusion_cell_size = grid.pixel_size_x;
    }
    // The grid axes have independent scales (a geographic plane is in
    // degrees, where x and y metres-per-degree differ by cos(latitude)).
    double fusion_cell_size_y = grid.pixel_size_y * fusion_metres_per_unit.y();
    if (!(fusion_cell_size_y > 0.0) || !std::isfinite(fusion_cell_size_y)) {
        fusion_cell_size_y = grid.pixel_size_y;
    }

    // Cells to keep (1) under the region and boundary; empty = keep all.
    std::vector<std::uint8_t> keep_cells;
    if (clip_rect.has_value()) {
        keep_cells = options.region.has_value() ? rasterise_rect(grid, *options.region)
                                                : std::vector<std::uint8_t>(count, 1U);
        if (options.clip_to_boundary) {
            const std::vector<std::uint8_t> inside = rasterise_rings_even_odd(grid, boundary_rings);
            for (std::size_t i = 0; i < count; ++i) {
                keep_cells[i] = static_cast<std::uint8_t>(keep_cells[i] & inside[i]);
            }
        }
    }

    // -- out-of-core path (opt-in / auto) ------------------------------------
    // When the whole-grid working set would not fit the budget, build through a
    // TiledRasterStore instead of the in-memory buffers below. The in-memory
    // path is untouched when this is false, so its output stays byte-identical.
    // A spilled sample set cannot be rasterised whole: it forces the store-backed
    // path unless the caller pinned the in-memory one (or asked for refine_edges,
    // a whole-grid operator), in which case the samples are read back.
    const bool force_store = samples_spilled && options.out_of_core != "off" &&
                             !options.refine_edges;
    if (force_store || choose_out_of_core(options, count)) {
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "BuildDem: out-of-core build (" << grid.width << "x"
                                << grid.height << " cells, tile " << options.out_of_core_tile
                                << ")";
        }
        // The region / boundary selection as inputs, so the store path can
        // rasterise it one tile at a time instead of holding a whole-grid mask.
        KeepRegion keep;
        keep.active = clip_rect.has_value();
        keep.region = options.region;
        keep.clip_to_boundary = options.clip_to_boundary;
        keep.rings = boundary_rings;
        return build_dem_out_of_core(chunk, options, frame, grid, samples,
                                     samples_spilled ? &spool : nullptr, model, keep,
                                     source_label, tick);
    }
    if (samples_spilled) {
        samples = spool.take_all();
    }

    // -- rasterise into per-cell observations ---------------------------------
    AssembledSurface surface;
    surface.values.assign(count, std::numeric_limits<float>::quiet_NaN());
    surface.valid.assign(count, 0U);
    surface.confidence.assign(count, 0.0F);
    // Cells whose ONLY samples were repaired depth pixels. They are data in the
    // TGV pass, but at a weight below any measured cell's (see the weights).
    std::vector<std::uint8_t> repaired_only_cells(count, 0U);

    if (source == Source::Model) {
        const std::vector<float> heights = rasterise_model(grid, model);
        for (std::size_t i = 0; i < count; ++i) {
            if (std::isfinite(heights[i])) {
                surface.values[i] = heights[i];
                surface.valid[i] = 1U;
                surface.confidence[i] = 1.0F;
            }
        }
    } else {
        std::unordered_map<std::size_t, CellAccumulator> cells =
            rasterise_samples(grid, samples.data(), samples.data() + samples.size());
        for (auto& [index, acc] : cells) {
            // A repaired sample is a plane's guess, so it must not outvote a
            // measurement: whenever the cell holds a measured sample, the rule
            // is applied to MEASURED heights alone. Only a cell with no measured
            // sample falls back to the repaired ones, where they are better than
            // nothing (the alternative is nodata). Repaired heights never enter
            // the robust estimate. The rule itself lives in fuse_cell_value so
            // the store-backed path applies exactly the same one.
            bool repaired_only = false;
            double cell_weight = 0.0;
            const float cell_value = fuse_cell_value(acc, options, fusion_cell_size, index,
                                                     &repaired_only, &cell_weight);
            surface.values[index] = cell_value;
            surface.valid[index] = 1U;
            surface.confidence[index] = static_cast<float>(cell_weight);
            repaired_only_cells[index] = repaired_only ? std::uint8_t{1} : std::uint8_t{0};
        }
    }
    if (!keep_cells.empty()) {
        for (std::size_t i = 0; i < count; ++i) {
            if (keep_cells[i] == 0U) {
                surface.values[i] = std::numeric_limits<float>::quiet_NaN();
                surface.valid[i] = 0U;
                surface.confidence[i] = 0.0F;
                repaired_only_cells[i] = 0U;
            }
        }
    }
    tick(0.55);

    const std::vector<std::uint8_t> observed = surface.valid;  // the interpolation mask

    // -- hole filling ---------------------------------------------------------
    std::vector<float> filled = surface.values;
    std::vector<std::uint8_t> filled_valid = surface.valid;
    if (interpolation != Interpolation::Disabled) {
        HoleFillOptions fill_options;
        fill_options.method = options.fill;
        fill_options.interior_only = interpolation == Interpolation::Enabled;
        fill_options.sibson_exact_max_sites = options.sibson_exact_max_sites;
        if (options.max_fill_distance > 0.0) {
            // The option is metres; fill_holes gates on cells. A local plane is
            // already in metres; a geographic plane is in degrees, so the cell
            // size has to be converted at the grid's latitude (the y of the
            // middle row, where the scale is representative of the block).
            const double plane_y = 0.5 * (grid.pixel_center(0, grid.height / 2).y() +
                                          grid.pixel_center(0, 0).y());
            const Eigen::Vector2d metres_per_unit =
                frame.is_local() ? Eigen::Vector2d(1.0, 1.0)
                                 : frame.metres_per_plane_unit(plane_y);
            double cell_metres = grid.pixel_size_x * metres_per_unit.x();
            if (!(cell_metres > 0.0) || !std::isfinite(cell_metres)) {
                cell_metres = grid.pixel_size_x;  // degenerate frame: plane units are metres
            }
            if (cell_metres > 0.0 && std::isfinite(cell_metres)) {
                fill_options.max_distance = options.max_fill_distance / cell_metres;
            }
        }
        if (interpolation == Interpolation::Enabled) {
            // Fill the holes the survey covers: the union of the cameras' ground
            // footprints. The observed surface's median height is only the
            // STARTING plane each border ray is intersected with; the ray then
            // refines onto the terrain, so a sloped block's footprint is not
            // displaced by the slope. The old rule (fill only holes enclosed by
            // data) skipped every hole that reached the nodata rim outside the
            // cameras' cover, which on a flight is nearly all of them.
            std::vector<double> observed_heights;
            observed_heights.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
                if (observed[i] != 0U) {
                    observed_heights.push_back(static_cast<double>(surface.values[i]));
                }
            }
            // An empty observation set has no relief level to trace on; NaN makes
            // build_footprint_region() return an empty region, which keeps the
            // interior-only fallback.
            const double ground_plane_z =
                observed_heights.empty() ? std::numeric_limits<double>::quiet_NaN()
                                         : median_of(observed_heights);
            // Nearest-neighbour lookup of the observed surface, so each footprint
            // border ray lands on the terrain it actually sees.
            const SurfaceHeightFn surface_height =
                [&grid, &surface, &observed](double x, double y) -> double {
                const Eigen::Vector2d p = grid.to_pixel(x, y);
                const int col = static_cast<int>(std::floor(p.x()));
                const int row = static_cast<int>(std::floor(p.y()));
                if (!grid.contains_pixel(col, row)) {
                    return std::numeric_limits<double>::quiet_NaN();
                }
                const std::size_t index =
                    static_cast<std::size_t>(row) * static_cast<std::size_t>(grid.width) +
                    static_cast<std::size_t>(col);
                if (observed[index] == 0U) {
                    return std::numeric_limits<double>::quiet_NaN();
                }
                return static_cast<double>(surface.values[index]);
            };
            // The pose is chunk-local, so the starting plane is given as a local
            // height: for a UTM DEM the plane z is ellipsoidal, off the local z by
            // the chunk's vertical datum offset.
            const Eigen::Vector2d mid = grid.pixel_center(grid.width / 2, grid.height / 2);
            const double ground_local_z =
                std::isfinite(ground_plane_z)
                    ? frame.to_local(Eigen::Vector3d(mid.x(), mid.y(), ground_plane_z)).z()
                    : ground_plane_z;
            FootprintRegion footprint =
                build_footprint_region(chunk, frame, grid, ground_local_z, surface_height);
            if (footprint.any) {
                fill_options.region = std::move(footprint.cells);
            } else {
                // No cameras at all is a normal input (a merged cloud or a mesh
                // exported from elsewhere): the interior-only rule is the best
                // available statement of "inside the survey". Cameras that exist
                // but yielded no footprint are a real surprise and worth a line.
                const bool has_cameras = std::any_of(
                    chunk.cameras().begin(), chunk.cameras().end(),
                    [](const Camera& camera) { return camera.enabled; });
                if (has_cameras) {
                    log(LogLevel::Warn)
                        << "BuildDem: no camera ground footprint could be computed; falling "
                           "back to interior-only hole filling";
                }
            }
        }
        fill_holes(grid.width, grid.height, filled, filled_valid, fill_options);
        if (!keep_cells.empty()) {
            for (std::size_t i = 0; i < count; ++i) {
                if (keep_cells[i] == 0U) {
                    filled_valid[i] = 0U;
                }
            }
        }
    }
    tick(0.7);

    // -- TGV^2 smoothing / inpainting ----------------------------------------
    std::vector<float> final_values = filled;
    std::vector<std::uint8_t> final_valid = filled_valid;
    if (options.tgv && source != Source::Model) {
        // Heights are scaled so one cell step is one unit, which makes the
        // regulariser's slopes dimensionless (see tgv_denoise.hpp). A
        // Geographic grid's pixel size is in degrees, so the cell has to be
        // converted to metres first; dividing metre heights by degrees would
        // make the data term meaningless and flatten the surface.
        const double plane_y = 0.5 * (grid.pixel_center(0, grid.height / 2).y() +
                                      grid.pixel_center(0, 0).y());
        const Eigen::Vector2d metres_per_unit =
            frame.is_local() ? Eigen::Vector2d(1.0, 1.0)
                             : frame.metres_per_plane_unit(plane_y);
        double cell_size = grid.pixel_size_x * metres_per_unit.x();
        if (!(cell_size > 0.0) || !std::isfinite(cell_size)) {
            cell_size = grid.pixel_size_x;  // degenerate frame: keep the old rule
        }
        std::vector<float> f(count, 0.0F);
        std::vector<float> u(count, 0.0F);
        // The data term is the hole-filled surface: observed cells carry their
        // measured height, interpolated cells the value fill_holes produced for
        // them. Without the interpolated cells in f the regulariser would be
        // free to move them arbitrarily (they have no direct observation), which
        // on a sparse depth-map union wrecks every filled cell.
        for (std::size_t i = 0; i < count; ++i) {
            if (filled_valid[i] == 0U) {
                continue;
            }
            f[i] = static_cast<float>(static_cast<double>(filled[i]) / cell_size);
            u[i] = f[i];  // warm start from the filled surface
        }
        // Normalise the per-cell confidence to median 1 and clamp to [0, 4] so
        // the data term's weight is comparable across sources and a single
        // over-supported cell cannot dominate the fit. Interpolated cells have
        // no measured confidence; they enter at the normalised weight of 1.
        std::vector<float> weights(count, 0.0F);
        std::vector<float> observed_confidences;
        observed_confidences.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            if (observed[i] != 0U && repaired_only_cells[i] == 0U) {
                // The median is taken over MEASURED cells only: a repaired-only
                // cell's near-zero confidence must not drag the reference down
                // and inflate every measured weight to the clamp.
                observed_confidences.push_back(surface.confidence[i]);
                weights[i] = surface.confidence[i];
            } else if (filled_valid[i] != 0U) {
                weights[i] = -1.0F;  // placeholder: resolved below to the median
            }
        }
        if (!observed_confidences.empty()) {
            std::vector<double> confidence_copy(observed_confidences.begin(),
                                                observed_confidences.end());
            const double median_confidence = median_of(confidence_copy);
            if (median_confidence > 0.0) {
                for (float& w : weights) {
                    w = static_cast<float>(static_cast<double>(w) / median_confidence);
                    w = std::min(std::max(w, 0.0F), 4.0F);
                }
            }
        }
        // A repaired-only cell is data, but at a weight below any measured
        // cell's: cap it after normalisation so the solver anchors it while a
        // measured cell always outweighs it.
        for (std::size_t i = 0; i < count; ++i) {
            if (repaired_only_cells[i] != 0U) {
                weights[i] = kRepairedCellWeightCap;
            }
        }
        for (std::size_t i = 0; i < count; ++i) {
            if (filled_valid[i] != 0U && observed[i] == 0U) {
                weights[i] = 1.0F;  // interpolated cell: ordinary unit weight
            }
        }
        // Unmeasured cells carry zero weight: the regulariser alone fills them.
        bool any_weight = false;
        for (const float w : weights) {
            any_weight = any_weight || w > 0.0F;
        }
        if (any_weight) {
            TgvOptions tgv_options = options.tgv_options;
            if (options.tgv_tiled) {
                // Tiled smoothing is a CPU path: it bounds the solver's memory
                // by one tile and is independent of the GPU option.
                TgvTileOptions tiles;
                tiles.tile = options.tgv_tile;
                tiles.overlap = options.tgv_overlap;
                tgv2_denoise_tiled(grid.width, grid.height, f, weights, u, tgv_options, tiles);
            } else if (options.tgv_gpu) {
                tgv2_denoise_device(grid.width, grid.height, f, weights, u, tgv_options);
            } else {
                tgv2_denoise(grid.width, grid.height, f, weights, u, tgv_options);
            }
            for (std::size_t i = 0; i < count; ++i) {
                if (final_valid[i] != 0U) {
                    final_values[i] =
                        static_cast<float>(static_cast<double>(u[i]) * cell_size);
                }
            }
        }
    }
    // -- step-edge refinement -------------------------------------------------
    // Only MEASURED cells are evidence and only they are rewritten: hole-filled
    // cells are not a real surface, and repaired-only cells are a plane's guess
    // even though the TGV pass uses them as weak data.
    if (options.refine_edges && (source == Source::DepthMaps || source == Source::PointCloud)) {
        std::vector<std::uint8_t> measured_cells = observed;
        for (std::size_t i = 0; i < count; ++i) {
            if (repaired_only_cells[i] != 0U) {
                measured_cells[i] = 0U;
            }
        }
        StepEdgeOptions step_options;
        step_options.min_height = options.step_min_height;
        step_options.min_length = options.step_min_length;
        const int segments = refine_step_edges(final_values, measured_cells, grid.width,
                                                grid.height, fusion_cell_size,
                                                fusion_cell_size_y, step_options);
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "BuildDem: step-edge refinement accepted " << segments
                                << " segment(s)";
        }
    }
    // Re-apply the interpolation mask: cells that were neither observed nor
    // filled stay nodata, even though the regulariser assigned them a value.
    for (std::size_t i = 0; i < count; ++i) {
        if (final_valid[i] == 0U) {
            final_values[i] = -32767.0F;
        }
    }
    tick(0.95);

    Elevation elevation;
    elevation.raster.grid = grid;
    elevation.raster.channels = 1;
    elevation.raster.data = std::move(final_values);
    // The support mask: 1 where the cell is MEASURED (a real dense sample) or
    // was interpolated INSIDE the measured area, 0 where the surface was
    // EXTRAPOLATED beyond it. `observed` is the measured mask (captured before
    // the fill). A filled cell is supported when its centre lies inside the 2D
    // convex hull of the measured cells' centres: interpolating a hole the
    // measured surface surrounds (a roof, water, a shadow) is normal and the
    // ortho must rectify onto it, while the surface carried past the last
    // measurement at the block edge is what produced the wavy, stretched border
    // and must stay unsupported. The mask is written only when some valid cell
    // is unsupported, so a DEM whose fill is entirely inside the measured area
    // (or one built with interpolation disabled) keeps an empty mask -- "every
    // valid cell supported" -- and its bytes are unchanged. The rule lives in
    // build_support_mask so the store-backed path writes the same mask.
    elevation.support = build_support_mask(grid, observed, final_valid);
    elevation.set_epsg(frame.epsg());
#if defined(ALPHASHAPE_USE_PROJ)
    // Keep the canonical WKT beside the code so a custom (uncoded) CRS survives
    // a save/load round trip; the local frame stays a bare code 0.
    if (!frame.is_local()) {
        elevation.crs.wkt = frame.crs().to_wkt();
    }
#endif
    elevation.nodata = -32767.0F;
    elevation.source = source_label;
    elevation.interpolation = options.interpolation;
    tick(1.0);
    return elevation;
}

}  // namespace alphashape::elevation