#include "common/algorithm/match/match_photos_task.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Core>

#if defined(ALPHASHAPE_HAVE_OPENMP)
#include <omp.h>
#endif

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/feature/detect_features_task.hpp"
#include "common/algorithm/mask/mask_application.hpp"
#include "common/algorithm/match/cluster_filter.hpp"
#include "common/algorithm/match/guided.hpp"
#include "common/algorithm/match/hamming_matcher.hpp"
#include "common/algorithm/match/preselection.hpp"
#include "common/algorithm/match/ransac_3d.hpp"
#include "common/algorithm/match/tracks.hpp"
#include "common/algorithm/sfm/essential.hpp"
#include "common/algorithm/sfm/estimated_lens_graph.hpp"
#include "common/algorithm/sfm/fundamental.hpp"
#include "common/io/camera_image.hpp"
#include "common/core/frame.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape {
namespace {

// ---------------------------------------------------------------------------
// Constants that are OUR engineering choices. They are gathered here so the tuning surface is one block.
// ---------------------------------------------------------------------------

/// Minimum number of putative matches a pair must have before RANSAC is even
/// attempted, and the minimum number of RANSAC inliers to keep the pair.
///
/// The first use also bounds RANSAC's cost: a pair that does not clear this
/// floor is rejected before the geometric verification runs, so the expensive
/// RANSAC only ever sees pairs that already look promising.
constexpr std::size_t kMinPairInliers = 15;

/// Epipolar inlier threshold in pixels for a calibrated sensor's essential-matrix
/// check (the historical behaviour, 2 px).
constexpr double kEpipolarThresholdPx = 2.0;
/// Fraction of the frame's longer side used as the fundamental-matrix epipolar
/// threshold for a pair with an estimated lens. The historical angular
/// threshold was 0.004 rad times the focal; the fallback focal is 1.2 times the
/// longer side, so its effective pixel threshold was 0.0048 times the longer
/// side (23.5 px on a 4896 px frame). Expressing it as an image-size fraction
/// keeps the tolerance independent of the focal estimate, so a corrected
/// sensor prior (5875 -> 3531 px) does not shrink it to 14.1 px and lose
/// registration on the full block.
///
/// Measured on the 524-photo block (registration out of 524) and the 60-photo
/// strip (filename order) at candidate fractions, with the sparse strip
/// re-verified at its 4 px cap in every case:
///   0.0048 (23.5 px): block 502/524, strip 45/60
///   0.0040 (19.6 px): block 507/524, strip 45/60
///   0.0035 (17.1 px): block 501/524, strip 45/60
///   0.0029 (14.1 px, the corrected-prior angular value): block 500/524
/// 0.0040 restores the block to 507/524 without losing the strip, so it ships.
constexpr double kEstimatedLensEpipolarFraction = 0.0040;
/// Pixel cap on the estimated-lens threshold for the sparse-block re-verify.
/// The fundamental matrix absorbs the focal, so its residual is a pixel-space
/// noise measure that does not grow with the focal; at an 18 MP frame's 3531 px
/// focal the uncapped threshold reached 14 px and admitted weak pairs whose
/// noisy matches then starved the incremental alignment on a sparse block. Four
/// pixels is twice the threshold's own value at a 500 px focal, so small images
/// keep their historical behaviour.
constexpr double kEpipolarThresholdCapPx = 4.0;

/// Deterministic per-pair RANSAC seed: a splitmix64 mix of the two camera ids,
/// so the sampled hypothesis set does not depend on thread scheduling. The
/// result of a pair is therefore reproducible run to run.
std::uint64_t pair_seed(std::int32_t camera_a, std::int32_t camera_b) {
    std::uint64_t x = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(camera_a)) << 32) |
                      static_cast<std::uint64_t>(static_cast<std::uint32_t>(camera_b));
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/// Sort PairMatches by (camera_a, camera_b), the order the chunk and the
/// serialiser require.
void sort_pairs(std::vector<PairMatches>& pairs) {
    std::sort(pairs.begin(), pairs.end(),
              [](const PairMatches& x, const PairMatches& y) {
                  if (x.camera_a != y.camera_a) return x.camera_a < y.camera_a;
                  return x.camera_b < y.camera_b;
              });
}

/// Sort one pair's matches by index_a (the stored invariant).
void sort_pairs_matches(std::vector<KeypointMatch>& matches) {
    std::sort(matches.begin(), matches.end(),
              [](const KeypointMatch& x, const KeypointMatch& y) {
                  return x.index_a < y.index_a;
              });
}

}  // namespace

double estimated_lens_epipolar_threshold_px(int width, int height) {
    return kEstimatedLensEpipolarFraction *
           static_cast<double>(std::max(width, height));
}

double sparse_estimated_lens_epipolar_threshold_px(int width, int height) {
    return std::min(estimated_lens_epipolar_threshold_px(width, height),
                    kEpipolarThresholdCapPx);
}

void MatchPhotosTask::declare_params(Params& params) const {
    // Names mirror Metashape's public matchPhotos() Python API.
    params.declare({"keypoint_limit", ParamType::Int, std::int64_t{40000},
                    "Maximum keypoints per image when detecting missing keypoints. 0 = no limit."});
    params.declare({"keypoint_limit_per_mpx", ParamType::Int, std::int64_t{1000},
                    "Maximum keypoints per megapixel when detecting. 0 = no limit."});
    params.declare({"tiepoint_limit", ParamType::Int, std::int64_t{4000},
                    "Maximum tie points per camera, longest tracks first. 0 = unlimited."});
    params.declare({"generic_preselection", ParamType::Bool, true,
                    "Prematch pairs and keep each image's strongest partners."});
    params.declare({"reference_preselection", ParamType::Bool, true,
                    "Choose pairs from camera references (GPS) or capture order."});
    params.declare({"reference_preselection_mode", ParamType::String, std::string{"source"},
                    "'source' = GPS neighbours, 'estimated' = aligned camera positions "
                    "(falls back to 'source' with a warning when nothing is aligned), "
                    "'sequential' = capture order."});
    params.declare({"reference_preselection_neighbors", ParamType::Int, std::int64_t{20},
                    "Neighbours per camera for reference preselection (ours: 20). Must be >= 1."});
    params.declare({"generic_preselection_level", ParamType::Int, std::int64_t{-1},
                    "Keypoints used by the generic prematch (ours). -1 = the 1000 largest-scale "
                    "keypoints, 0 = all, 1 = largest-scale third, 2 = largest-scale sixth."});
    params.declare({"generic_preselection_reduce", ParamType::Int, std::int64_t{1},
                    "Generic prematch uses only 1/N of the keypoints selected by the level "
                    "(ours). 1 = no reduction. Must be >= 1."});
    params.declare({"capture_distance_m", ParamType::Float, 0.0,
                    "Typical distance between neighbouring captures, in metres (chunk units for "
                    "'estimated'). 0 = auto: median nearest-camera distance, 100 m if no "
                    "positions exist. Only used when cone_factor > 0."});
    params.declare({"cone_factor", ParamType::Float, 0.0,
                    "Reference preselection keeps only cameras within capture_distance_m * "
                    "cone_factor (ours). 0 = no distance limit; 3 is a sensible value."});
    params.declare({"max_view_angle_deg", ParamType::Float, 0.0,
                    "Reference preselection (estimated mode) drops pairs whose viewing "
                    "directions differ by more than this (ours). 0 = off; 60 is a sensible "
                    "value."});
    params.declare({"apply_masks", ParamType::Bool, true,
                    "Drop keypoints on masked-out pixels and skip cameras that are almost "
                    "entirely masked (needs masks/apply/matching on)."});
    params.declare({"filter_mask", ParamType::Bool, false,
                    "Drop matches whose keypoint lies within 2 px of a mask boundary."});
    params.declare({"reset_matches", ParamType::Bool, false,
                    "Discard existing matches and recompute everything from scratch."});
    // Everything below is ours and off (or, for store_keypoints, today's
    // behaviour) by default, so a default run is unchanged.
    params.declare({"store_keypoints", ParamType::Bool, true,
                    "Keep the keypoint sets in the chunk. When false, keypoints (and "
                    "descriptors) that no tie point observes are discarded after the tracks "
                    "are built, and matches are rewritten to the surviving keypoints."});
    params.declare({"verify_3d", ParamType::Bool, false,
                    "Re-check each pair against the registered camera poses: a match must "
                    "triangulate to a point that reprojects into both images. Skipped, with a "
                    "log message, until at least two cameras are aligned."});
    params.declare({"reprojection_px", ParamType::Float, 4.0,
                    "verify_3d: reprojection tolerance in pixels. Must be > 0."});
    params.declare({"min_support", ParamType::Float, 0.6,
                    "verify_3d: fraction of a pair's matches that must be consistent for the "
                    "pair to be kept, in [0, 1]."});
    params.declare({"min_inliers_3d", ParamType::Int, std::int64_t{30},
                    "verify_3d: consistent matches a pair needs to be kept. Must be >= 1."});
    params.declare({"cluster_filter", ParamType::Bool, false,
                    "Drop matches that crowd into a small image area (repeated patterns such "
                    "as facades or railings)."});
    params.declare({"cluster_cell_px", ParamType::Float, 16.0,
                    "cluster_filter: grid cell edge in pixels. Must be > 0."});
    params.declare({"cluster_max_per_cell", ParamType::Int, std::int64_t{8},
                    "cluster_filter: most matches of one pair allowed in a grid cell. "
                    "Must be >= 1."});
    params.declare({"filter_weak_points", ParamType::Bool, false,
                    "Drop tie points observed by fewer than weak_points_min cameras."});
    params.declare({"weak_points_min", ParamType::Int, std::int64_t{3},
                    "filter_weak_points: fewest observations a tie point needs. Must be >= 2."});
    params.declare({"guided_matching", ParamType::Bool, false,
                    "Use the triangulated tie points of an existing alignment to find further "
                    "matches: project each into the cameras that miss it and match inside a "
                    "small window, detecting new keypoints there when needed. Skipped, with a "
                    "log message, when no alignment exists. New matches are checked in 3-D."});
    params.declare({"guided_matching_neighbors", ParamType::Int, std::int64_t{8},
                    "guided_matching: nearest aligned cameras that may serve as the reference "
                    "view for a camera. Must be >= 1."});
}

std::vector<Stage> MatchPhotosTask::stages() const {
    // "guided" is guided matching; it completes at once when the option is off.
    return {Stage{"initialize", 0}, Stage{"detect", 1},   Stage{"preselect", 0},
            Stage{"match", 1},      Stage{"guided", 0},   Stage{"tracks", 0},
            Stage{"verify3d", 0},   Stage{"clusters", 0}, Stage{"finalize", 0}};
}

namespace {

/// Pair-matching work items per batch: a few per thread, so the dynamic
/// schedule can balance pairs of unequal cost before the batch barrier, while a
/// cancellation is still honoured at batch granularity (see DetectFeatures).
std::ptrdiff_t batch_size() {
#if defined(ALPHASHAPE_HAVE_OPENMP)
    return std::max<std::ptrdiff_t>(1, 4 * static_cast<std::ptrdiff_t>(omp_get_max_threads()));
#else
    return 1;
#endif
}

/// Pack a normalised (a < b) pair into a 64-bit key for set membership.
std::uint64_t pair_key(std::int32_t a, std::int32_t b) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) |
           static_cast<std::uint64_t>(static_cast<std::uint32_t>(b));
}

}  // namespace

void MatchPhotosTask::apply(Document& document, Params& params, const Progress& progress) {
    // -- validate every parameter before touching the chunk ------------------
    const std::int64_t keypoint_limit = params.get_int("keypoint_limit");
    const std::int64_t keypoint_limit_per_mpx = params.get_int("keypoint_limit_per_mpx");
    const std::int64_t tiepoint_limit = params.get_int("tiepoint_limit");
    const bool generic_preselection = params.get_bool("generic_preselection");
    const bool reference_preselection = params.get_bool("reference_preselection");
    const std::string mode = params.get_string("reference_preselection_mode");
    const std::int64_t neighbors = params.get_int("reference_preselection_neighbors");
    const std::int64_t generic_level = params.get_int("generic_preselection_level");
    const std::int64_t generic_reduce = params.get_int("generic_preselection_reduce");
    const double capture_distance_m = params.get_float("capture_distance_m");
    const double cone_factor = params.get_float("cone_factor");
    const double max_view_angle_deg = params.get_float("max_view_angle_deg");
    const bool reset_matches = params.get_bool("reset_matches");
    const bool apply_masks = params.get_bool("apply_masks");
    const bool filter_mask = params.get_bool("filter_mask");
    const bool store_keypoints = params.get_bool("store_keypoints");
    const bool verify_3d = params.get_bool("verify_3d");
    const double reprojection_px = params.get_float("reprojection_px");
    const double min_support = params.get_float("min_support");
    const std::int64_t min_inliers_3d = params.get_int("min_inliers_3d");
    const bool cluster_filter = params.get_bool("cluster_filter");
    const double cluster_cell_px = params.get_float("cluster_cell_px");
    const std::int64_t cluster_max_per_cell = params.get_int("cluster_max_per_cell");
    const bool filter_weak_points = params.get_bool("filter_weak_points");
    const std::int64_t weak_points_min = params.get_int("weak_points_min");
    const bool guided_matching = params.get_bool("guided_matching");
    const std::int64_t guided_neighbors = params.get_int("guided_matching_neighbors");

    progress.update("initialize", 0.0);

    // Per-stage wall time, logged at Debug level only (the default log level
    // prints nothing extra). `lap` charges the time since the previous lap to
    // the named stage; the counters below split the parallel stages into their
    // parts, as nanoseconds summed over threads.
    auto lap_start = std::chrono::steady_clock::now();
    const auto lap = [&lap_start](const char* stage) {
        const auto now = std::chrono::steady_clock::now();
        if (Log::enabled(LogLevel::Debug)) {
            log(LogLevel::Debug) << "MatchPhotos timing: stage " << stage << " "
                                 << std::chrono::duration<double, std::milli>(now - lap_start).count()
                                 << " ms";
        }
        lap_start = now;
    };
    DetectionPhaseTimes detection_times;
    std::atomic<std::int64_t> putative_ns{0};   // descriptor matching of a pair
    std::atomic<std::int64_t> verify_ns{0};     // geometric verification of a pair
    std::atomic<std::int64_t> pairs_matched{0}; // pairs whose descriptors were matched
    std::atomic<std::int64_t> pairs_verified{0};// pairs that reached verification
    const auto since_ns = [](std::chrono::steady_clock::time_point from) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now() - from)
            .count();
    };

    if (keypoint_limit < 0 || keypoint_limit_per_mpx < 0) {
        throw ValueError("keypoint limits must be non-negative");
    }
    if (tiepoint_limit < 0) {
        throw ValueError("tiepoint_limit must be non-negative");
    }
    if (mode != "source" && mode != "sequential" && mode != "estimated") {
        throw ValueError("reference_preselection_mode '" + mode +
                         "' is not supported (only 'source', 'estimated' or 'sequential')");
    }
    if (generic_level < -1 || generic_level > 2) {
        throw ValueError("generic_preselection_level must be -1, 0, 1 or 2");
    }
    if (generic_reduce < 1) {
        throw ValueError("generic_preselection_reduce must be >= 1");
    }
    if (!(capture_distance_m >= 0.0) || !(cone_factor >= 0.0) ||
        !(max_view_angle_deg >= 0.0 && max_view_angle_deg <= 180.0)) {
        throw ValueError(
            "capture_distance_m and cone_factor must be >= 0, max_view_angle_deg in [0, 180]");
    }
    if (neighbors < 1) {
        throw ValueError("reference_preselection_neighbors must be >= 1");
    }
    if (!(reprojection_px > 0.0) || !(min_support >= 0.0 && min_support <= 1.0) ||
        min_inliers_3d < 1) {
        throw ValueError(
            "reprojection_px must be > 0, min_support in [0, 1] and min_inliers_3d >= 1");
    }
    if (!(cluster_cell_px > 0.0) || cluster_max_per_cell < 1) {
        throw ValueError("cluster_cell_px must be > 0 and cluster_max_per_cell >= 1");
    }
    if (weak_points_min < 2) {
        throw ValueError("weak_points_min must be >= 2");
    }
    if (guided_neighbors < 1) {
        throw ValueError("guided_matching_neighbors must be >= 1");
    }

    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("MatchPhotos needs an active chunk");
    }

    // -- cameras: every camera that has a frame linked to it -----------------
    std::unordered_map<std::int32_t, const Frame*> frame_of;
    for (const auto& frame : chunk->frames()) {
        if (frame->camera_id() >= 0) {
            frame_of.emplace(frame->camera_id(), frame.get());  // first frame wins
        }
    }
    std::vector<std::int32_t> camera_ids;
    std::unordered_map<std::int32_t, const Sensor*> sensor_of;
    std::unordered_map<std::int32_t, const Camera*> camera_by_id;
    // Sensors whose seed focal came from the AddPhotos fallback (no metric focal
    // in EXIF or XMP) are verified with a fundamental matrix, which tolerates
    // the calibration error; calibrated sensors keep the essential-matrix check.
    std::unordered_set<std::int32_t> estimated_cameras;
    for (const Camera& camera : chunk->cameras()) {
        if (frame_of.find(camera.id) == frame_of.end()) {
            continue;  // no frame: not part of this match run
        }
        if (camera.sensor_id < 0 ||
            camera.sensor_id >= static_cast<std::int32_t>(chunk->sensors().size())) {
            throw ValueError("camera " + std::to_string(camera.id) + " has no sensor");
        }
        // The effective (master) sensor owns the calibration the pipeline
        // uses, so the film-normalised intrinsics come from there.
        const Sensor& sensor = effective_sensor(*chunk, camera);
        // A non-positive focal length makes the epipolar threshold undefined.
        if (!(sensor.calibration.f > 0.0)) {
            throw ValueError("camera " + std::to_string(camera.id) +
                             " has a non-positive focal length");
        }
        // A camera that is (almost) entirely masked cannot contribute: skip it.
        if (const Mask* mask = mask::matching_mask(*chunk, camera.id, apply_masks)) {
            const double masked = mask::masked_fraction(*mask);
            if (masked >= mask::kSkipMaskedFraction) {
                if (Log::enabled(LogLevel::Warn)) {
                    log(LogLevel::Warn) << "MatchPhotos: camera " << camera.id << " ('"
                                        << camera.label << "') is " << masked * 100.0
                                        << " % masked; skipped";
                }
                continue;
            }
            if (masked >= mask::kWarnMaskedFraction && Log::enabled(LogLevel::Warn)) {
                log(LogLevel::Warn) << "MatchPhotos: camera " << camera.id << " ('"
                                    << camera.label << "') is " << masked * 100.0
                                    << " % masked";
            }
        }
        camera_ids.push_back(camera.id);
        sensor_of[camera.id] = &sensor;
        camera_by_id[camera.id] = &camera;
        if (const std::string* flagged = camera.meta.find("image/focal_estimated");
            flagged != nullptr && *flagged == "1") {
            estimated_cameras.insert(camera.id);
        }
    }
    std::sort(camera_ids.begin(), camera_ids.end());  // camera-id order
    progress.update("initialize", 1.0);
    lap("initialize");

    // -- detect: reuse the chunk's keypoint sets; detect only what is missing -
    // keypoint_sets starts as a copy of the chunk's sets, so a failed or
    // cancelled run leaves the chunk untouched and a commit is a single move.
    std::vector<KeypointSet> keypoint_sets = chunk->tie_points().keypoint_sets;
    std::unordered_set<std::int32_t> have_set;
    for (const KeypointSet& set : keypoint_sets) {
        have_set.insert(set.camera_id);
    }
    std::vector<std::int32_t> detect_ids;
    for (const std::int32_t id : camera_ids) {
        if (have_set.find(id) == have_set.end()) detect_ids.push_back(id);
    }

    const bool detected_here = !detect_ids.empty();
    bool any_spatial_cull = false;
    progress.update("detect", 0.0);
    if (!detect_ids.empty()) {
        const std::ptrdiff_t total = static_cast<std::ptrdiff_t>(detect_ids.size());
        std::vector<std::optional<KeypointSet>> results(detect_ids.size());
        std::vector<std::string> errors(detect_ids.size());
        std::vector<KeypointSelectionCoverage> coverages(detect_ids.size());
        // Each detection holds a full scale space, so fewer images run at once
        // when every thread's would not fit the memory budget.
        std::vector<const Frame*> detect_frames;
        detect_frames.reserve(detect_ids.size());
        for (const std::int32_t id : detect_ids) detect_frames.push_back(frame_of.at(id));
        const int concurrency = detection_concurrency_for(detect_frames);
        const std::ptrdiff_t batch = concurrency;
        std::ptrdiff_t done = 0;
        // Workers touch no callback: progress/cancelled are user callbacks that
        // may throw, and nothing may unwind out of an OpenMP region.
        while (done < total) {
            const std::ptrdiff_t end = std::min(total, done + batch);
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1) num_threads(concurrency)
#endif
            for (std::ptrdiff_t i = done; i < end; ++i) {
                const std::int32_t id = detect_ids[static_cast<std::size_t>(i)];
                try {
                    results[static_cast<std::size_t>(i)] = detect_keypoints_for_frame(
                        document, *chunk, *frame_of.at(id), keypoint_limit,
                        keypoint_limit_per_mpx, 0.0,
                        mask::matching_mask(*chunk, id, apply_masks),
                        &coverages[static_cast<std::size_t>(i)], &detection_times);
                } catch (const std::exception& e) {
                    errors[static_cast<std::size_t>(i)] =
                        "camera " + std::to_string(id) + ": " + e.what();
                }
            }
            done = end;
            progress.update("detect", static_cast<double>(done) / static_cast<double>(total));
            if (progress.is_cancelled()) {
                throw CancelledError("MatchPhotos was cancelled");
            }
        }
        for (const std::string& error : errors) {
            if (!error.empty()) throw Error(error);
        }
        log_keypoint_selection_coverage("MatchPhotos", coverages);
        for (const KeypointSelectionCoverage& c : coverages) {
            any_spatial_cull = any_spatial_cull || c.culled;
        }
        if (const std::string* previous = chunk->meta().find("DetectFeatures/spatial_cull/active");
            previous != nullptr && *previous == "1" && !have_set.empty()) {
            any_spatial_cull = true;  // reused keypoint sets may have been culled
        }
        for (auto& result : results) keypoint_sets.push_back(std::move(*result));
    }
    progress.update("detect", 1.0);
    lap("detect");
    if (Log::enabled(LogLevel::Debug) && detection_times.frames.load() > 0) {
        const auto ms = [](const std::atomic<std::int64_t>& ns) {
            return static_cast<double>(ns.load()) / 1.0e6;
        };
        log(LogLevel::Debug) << "MatchPhotos timing: detect over " << detection_times.frames.load()
                             << " frame(s), thread-ms summed: decode " << ms(detection_times.decode_ns)
                             << ", scale_space " << ms(detection_times.scale_space_ns)
                             << ", extrema " << ms(detection_times.extrema_ns)
                             << ", selection " << ms(detection_times.selection_ns)
                             << ", describe " << ms(detection_times.describe_ns);
    }

    std::unordered_map<std::int32_t, const KeypointSet*> set_of;
    for (const KeypointSet& set : keypoint_sets) {
        set_of[set.camera_id] = &set;
    }
    if (Log::enabled(LogLevel::Info) && !camera_ids.empty()) {
        std::vector<std::size_t> counts;
        for (const std::int32_t id : camera_ids) {
            const auto it = set_of.find(id);
            counts.push_back(it == set_of.end() ? 0 : it->second->keypoints.size());
        }
        std::sort(counts.begin(), counts.end());
        const KeypointSet& first = *set_of.at(camera_ids.front());
        std::vector<float> scales;
        for (const Keypoint& kp : first.keypoints) scales.push_back(kp.scale);
        std::sort(scales.begin(), scales.end());
        if (!scales.empty()) {
            log(LogLevel::Info) << "MatchPhotos: first camera's keypoint scale (sigma, px) 10th/50th/90th percentile "
                                << scales[scales.size() / 10] << "/" << scales[scales.size() / 2] << "/"
                                << scales[scales.size() * 9 / 10];
        }
        {
            // Capture geometry from the references: spacing of consecutive cameras and height range.
            std::vector<double> spacing, heights;
            std::optional<Eigen::Vector3d> previous;
            for (const std::int32_t id : camera_ids) {
                const Camera* camera = camera_by_id.at(id);
                if (!camera->reference.location.has_value()) {
                    previous.reset();
                    continue;
                }
                const Eigen::Vector3d& p = *camera->reference.location;
                heights.push_back(p.z());
                if (previous.has_value()) {
                    const double dy = (p.y() - previous->y()) * 111320.0;
                    const double dx = (p.x() - previous->x()) * 111320.0 * std::cos(p.y() * 3.14159265358979 / 180.0);
                    spacing.push_back(std::sqrt(dx * dx + dy * dy + (p.z() - previous->z()) * (p.z() - previous->z())));
                }
                previous = p;
            }
            std::sort(spacing.begin(), spacing.end());
            std::sort(heights.begin(), heights.end());
            if (!spacing.empty() && !heights.empty()) {
                log(LogLevel::Info) << "MatchPhotos: " << heights.size() << " referenced camera(s); distance between consecutive cameras (m) 10th/50th/90th percentile "
                                    << spacing[spacing.size() / 10] << "/" << spacing[spacing.size() / 2] << "/"
                                    << spacing[spacing.size() * 9 / 10] << ", reference height (m) min/median/max "
                                    << heights.front() << "/" << heights[heights.size() / 2] << "/" << heights.back();
            }
        }
        log(LogLevel::Info) << "MatchPhotos: " << camera_ids.size() << " camera(s), keypoints per image min "
                            << counts.front() << ", median " << counts[counts.size() / 2]
                            << ", max " << counts.back();
    }

    // -- preselect candidate pairs ------------------------------------------
    progress.update("preselect", 0.0);
    std::vector<match::CameraPair> candidates;
    if (reference_preselection) {
        match::ReferenceOptions reference;
        reference.neighbors = static_cast<int>(neighbors);
        reference.capture_distance_m = capture_distance_m;
        reference.cone_factor = cone_factor;
        reference.max_view_angle_deg = max_view_angle_deg;

        std::string effective_mode = mode;
        std::vector<match::PlacedCamera> placed;
        std::vector<std::int32_t> unplaced;
        if (effective_mode == "estimated") {
            for (const std::int32_t id : camera_ids) {
                const Camera* camera = camera_by_id.at(id);
                if (camera->enabled) {
                    match::PlacedCamera entry;
                    entry.id = id;
                    entry.position = match::camera_center(camera->pose);
                    entry.view_direction = match::camera_view_direction(camera->pose);
                    placed.push_back(entry);
                } else {
                    unplaced.push_back(id);
                }
            }
            if (placed.empty()) {
                if (Log::enabled(LogLevel::Warn)) {
                    log(LogLevel::Warn) << "MatchPhotos: no camera is aligned, so "
                                           "reference_preselection_mode 'estimated' falls back "
                                           "to 'source'";
                }
                effective_mode = "source";
            }
        }
        if (effective_mode == "sequential") {
            candidates = match::sequential_pairs(camera_ids, static_cast<int>(neighbors));
        } else if (effective_mode == "estimated") {
            candidates = match::reference_pairs(placed, unplaced, reference);
        } else {  // "source": GPS neighbours of the referenced cameras
            std::vector<std::pair<std::int32_t, Eigen::Vector3d>> locations;
            std::vector<std::int32_t> unreferenced;
            for (const std::int32_t id : camera_ids) {
                const Camera* camera = camera_by_id.at(id);
                if (camera->reference.location.has_value()) {
                    locations.emplace_back(id, *camera->reference.location);
                } else {
                    unreferenced.push_back(id);
                }
            }
            // With no referenced camera this reduces to exhaustive (every
            // unreferenced camera is paired with every other).
            candidates = match::reference_pairs(locations, unreferenced, reference);
        }
    } else if (generic_preselection) {
        candidates = match::exhaustive_pairs(camera_ids);
    } else {
        candidates = match::unfiltered_pairs(camera_ids);  // warns when large
    }

    const std::size_t reference_candidates = candidates.size();
    // Generic prematch only ever keeps a subset of its candidates, so with
    // reference preselection on as well the result is the intersection of the
    // two candidate sets.
    if (generic_preselection) {
        match::GenericOptions generic;
        generic.level = static_cast<int>(generic_level);
        generic.reduce = static_cast<int>(generic_reduce);
        candidates = match::generic_pairs(keypoint_sets, candidates, generic);
    }

    // Unless resetting, drop pairs that already have matches: their existing
    // inliers stay valid because MatchPhotos never re-detects a keypoint set
    // that is already present.
    if (!reset_matches) {
        std::unordered_set<std::uint64_t> existing;
        for (const PairMatches& pair : chunk->tie_points().matches) {
            existing.insert(pair_key(pair.camera_a, pair.camera_b));
        }
        candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                        [&existing](const match::CameraPair& pair) {
                                            return existing.count(pair_key(pair.a, pair.b)) != 0;
                                        }),
                         candidates.end());
    }
    progress.update("preselect", 1.0);
    lap("preselect");
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "MatchPhotos: preselection " << reference_candidates
                            << " candidate pair(s) before the generic prematch, " << candidates.size()
                            << " to match";
    }

    // -- match each candidate pair, geometrically verified with RANSAC --------
    progress.update("match", 0.0);
    const std::size_t pair_count = candidates.size();
    std::vector<std::optional<PairMatches>> matched(pair_count);
    std::vector<std::string> match_errors(pair_count);
    // Why a pair was not kept: 1 too few putative matches, 2 geometric verification
    // failed or left too few inliers, 3 masks left too few; 0 kept.
    std::vector<std::uint8_t> reject_reason(pair_count, 0);
    std::vector<std::uint32_t> putative_count(pair_count, 0);  // matches before verification
    std::vector<std::uint32_t> epipolar_inliers(pair_count, 0);  // best model's inliers
    // Estimated-lens pairs are verified at the image-size threshold; a sparse
    // estimated-lens block re-verifies them at the tight 4 px cap after the
    // first pass (see below). The putative matches are not kept between the
    // passes: a dense block never re-verifies, and copying every pair's
    // putative vector for 5000+ pairs was a large peak-memory cost. The sparse
    // branch recomputes them deterministically instead.
    std::vector<std::uint8_t> estimated_pair(pair_count, 0);
    if (Log::enabled(LogLevel::Info) && !camera_ids.empty()) {
        const Calibration& cal = sensor_of.at(camera_ids.front())->calibration;
        const bool first_estimated = estimated_cameras.count(camera_ids.front()) != 0;
        log(LogLevel::Info) << "MatchPhotos: first camera's calibration " << cal.width << "x" << cal.height
                            << " px, f " << cal.f << " px, c (" << cal.cx << ", " << cal.cy << "), k1 "
                            << cal.k1 << ", epipolar threshold "
                            << (first_estimated
                                    ? estimated_lens_epipolar_threshold_px(cal.width, cal.height)
                                    : kEpipolarThresholdPx)
                            << " px"
                            << (first_estimated
                                    ? " (estimated lens, fundamental matrix; sparse block tightens to " +
                                          std::to_string(sparse_estimated_lens_epipolar_threshold_px(
                                              cal.width, cal.height)) +
                                          " px)"
                                    : " (essential matrix)");
        const Sensor& first_sensor = *sensor_of.at(camera_ids.front());
        log(LogLevel::Info) << "MatchPhotos: first sensor '" << first_sensor.model << "' focal length "
                            << first_sensor.focal_length_mm << " mm, pixel size " << first_sensor.pixel_size_um
                            << " um; focal length as a fraction of the longer side " << cal.f / std::max(cal.width, cal.height);
    }

    if (pair_count > 0) {
        const std::ptrdiff_t total = static_cast<std::ptrdiff_t>(pair_count);
        const std::ptrdiff_t batch = batch_size();
        std::ptrdiff_t done = 0;
        while (done < total) {
            const std::ptrdiff_t end = std::min(total, done + batch);
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
            for (std::ptrdiff_t i = done; i < end; ++i) {
                const std::size_t index = static_cast<std::size_t>(i);
                const match::CameraPair& pair = candidates[index];
                try {
                    const KeypointSet& set_a = *set_of.at(pair.a);
                    const KeypointSet& set_b = *set_of.at(pair.b);

                    // RANSAC cost is bounded here: a pair with too few putative
                    // matches is rejected before geometric verification runs.
                    const auto putative_start = std::chrono::steady_clock::now();
                    const std::vector<KeypointMatch> putative = match::match_descriptors(
                        set_a.descriptors, set_b.descriptors, match::MatchOptions{});
                    putative_ns.fetch_add(since_ns(putative_start), std::memory_order_relaxed);
                    pairs_matched.fetch_add(1, std::memory_order_relaxed);
                    putative_count[index] = static_cast<std::uint32_t>(putative.size());
                    if (putative.size() < kMinPairInliers) {
                        reject_reason[index] = 1;
                        continue;  // matched[index] stays nullopt
                    }

                    const auto verify_start_pair = std::chrono::steady_clock::now();
                    std::vector<std::uint8_t> inlier(putative.size(), 0);
                    std::size_t geometric_inliers = 0;
                    const bool estimated_lens =
                        estimated_cameras.count(pair.a) != 0 ||
                        estimated_cameras.count(pair.b) != 0;
                    if (estimated_lens) {
                        // A guessed lens focal breaks the essential constraint by
                        // tens of pixels on any rotated pair. A fundamental matrix
                        // absorbs any wrong intrinsics, so it verifies the
                        // correspondences rather than the calibration seed.
                        estimated_pair[index] = 1;
                        std::vector<std::size_t> order(putative.size());
                        for (std::size_t k = 0; k < order.size(); ++k) order[k] = k;
                        std::vector<int> descriptor_distance(putative.size(), 0);
                        for (std::size_t k = 0; k < putative.size(); ++k) {
                            descriptor_distance[k] = match::hamming(
                                set_a.descriptors[putative[k].index_a],
                                set_b.descriptors[putative[k].index_b]);
                        }
                        std::sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
                            if (descriptor_distance[x] != descriptor_distance[y]) {
                                return descriptor_distance[x] < descriptor_distance[y];
                            }
                            return x < y;
                        });
                        std::vector<Eigen::Vector2d> px_a(putative.size());
                        std::vector<Eigen::Vector2d> px_b(putative.size());
                        for (std::size_t k = 0; k < order.size(); ++k) {
                            const KeypointMatch& m = putative[order[k]];
                            px_a[k] = keypoint_to_pixel(set_a.keypoints[m.index_a]);
                            px_b[k] = keypoint_to_pixel(set_b.keypoints[m.index_b]);
                        }
                        const Calibration& cal_a = sensor_of.at(pair.a)->calibration;
                        const Calibration& cal_b = sensor_of.at(pair.b)->calibration;
                        sfm::FundamentalOptions options;
                        options.threshold_px = std::max(
                            estimated_lens_epipolar_threshold_px(cal_a.width, cal_a.height),
                            estimated_lens_epipolar_threshold_px(cal_b.width, cal_b.height));
                        options.seed = pair_seed(pair.a, pair.b);
                        options.progressive = true;
                        const sfm::FundamentalResult geometric =
                            sfm::estimate_fundamental_ransac(px_a, px_b, options);
                        for (std::size_t k = 0; k < order.size(); ++k) {
                            inlier[order[k]] = geometric.inliers[k];
                        }
                        geometric_inliers = geometric.inlier_count;
                        if (!geometric.success) geometric_inliers = 0;
                    } else {
                        const Calibration& cal_a = sensor_of.at(pair.a)->calibration;
                        const Calibration& cal_b = sensor_of.at(pair.b)->calibration;
                        std::vector<Eigen::Vector3d> b_a;
                        std::vector<Eigen::Vector3d> b_b;
                        b_a.reserve(putative.size());
                        b_b.reserve(putative.size());
                        for (const KeypointMatch& m : putative) {
                            b_a.push_back(
                                cal_a.unproject(keypoint_to_pixel(set_a.keypoints[m.index_a])));
                            b_b.push_back(
                                cal_b.unproject(keypoint_to_pixel(set_b.keypoints[m.index_b])));
                        }
                        sfm::RansacOptions options;
                        options.threshold_rad =
                            kEpipolarThresholdPx / std::sqrt(cal_a.f * cal_b.f);
                        options.seed = pair_seed(pair.a, pair.b);
                        const sfm::EssentialResult essential =
                            sfm::estimate_essential_ransac(b_a, b_b, options);
                        inlier = essential.inliers;
                        geometric_inliers = essential.success ? essential.inlier_count : 0;
                    }
                    verify_ns.fetch_add(since_ns(verify_start_pair), std::memory_order_relaxed);
                    pairs_verified.fetch_add(1, std::memory_order_relaxed);
                    epipolar_inliers[index] = static_cast<std::uint32_t>(geometric_inliers);
                    if (geometric_inliers < kMinPairInliers) {
                        reject_reason[index] = 2;
                        continue;
                    }

                    // filter_mask: a keypoint within 2 px of a mask edge is
                    // unreliable (the edge itself is a strong, view-dependent
                    // feature), so either end of a match there drops it.
                    const Mask* mask_a =
                        filter_mask ? mask::matching_mask(*chunk, pair.a, apply_masks) : nullptr;
                    const Mask* mask_b =
                        filter_mask ? mask::matching_mask(*chunk, pair.b, apply_masks) : nullptr;
                    const Frame& frame_a = *frame_of.at(pair.a);
                    const Frame& frame_b = *frame_of.at(pair.b);

                    PairMatches result;
                    result.camera_a = pair.a;
                    result.camera_b = pair.b;
                    for (std::size_t k = 0; k < putative.size(); ++k) {
                        if (inlier[k] == 0) {
                            continue;
                        }
                        if (mask_a != nullptr) {
                            const Keypoint& kp = set_a.keypoints[putative[k].index_a];
                            if (mask::keypoint_near_mask_boundary(
                                    *mask_a, static_cast<double>(kp.x), static_cast<double>(kp.y), frame_a.width(), frame_a.height())) {
                                continue;
                            }
                        }
                        if (mask_b != nullptr) {
                            const Keypoint& kp = set_b.keypoints[putative[k].index_b];
                            if (mask::keypoint_near_mask_boundary(
                                    *mask_b, static_cast<double>(kp.x), static_cast<double>(kp.y), frame_b.width(), frame_b.height())) {
                                continue;
                            }
                        }
                        result.matches.push_back(putative[k]);
                    }
                    if (result.matches.size() < kMinPairInliers) {
                        reject_reason[index] = 3;
                        continue;
                    }
                    sort_pairs_matches(result.matches);  // sorted by index_a
                    matched[index] = std::move(result);
                } catch (const std::exception& e) {
                    match_errors[index] = "camera pair (" + std::to_string(pair.a) + ", " +
                                          std::to_string(pair.b) + "): " + e.what();
                }
            }
            done = end;
            progress.update("match", static_cast<double>(done) / static_cast<double>(total));
            if (progress.is_cancelled()) {
                throw CancelledError("MatchPhotos was cancelled");
            }
        }
        for (const std::string& error : match_errors) {
            if (!error.empty()) throw Error(error);
        }
    }
    progress.update("match", 1.0);
    lap("match");
    if (Log::enabled(LogLevel::Debug)) {
        log(LogLevel::Debug) << "MatchPhotos timing: match " << pairs_matched.load()
                             << " pair(s) descriptor-matched, " << pairs_verified.load()
                             << " reached geometric verification, thread-ms summed: descriptor matching "
                             << static_cast<double>(putative_ns.load()) / 1.0e6
                             << ", geometric verification "
                             << static_cast<double>(verify_ns.load()) / 1.0e6;
    }
    // A sparse estimated-lens block cannot tolerate weak pairs: their noisy
    // matches starve the incremental chain. Sparsity is the shared predicate
    // in estimated_lens_graph.hpp, computed from the verified pair incidences
    // on estimated cameras; the builder uses the same function. Re-verify the
    // estimated-lens pairs at the tight cap, recomputing their putative matches
    // deterministically instead of keeping a copy of every pair's vector. A
    // dense block keeps the image-size threshold.
    if (pair_count > 0 && !estimated_cameras.empty()) {
        std::size_t estimated_incidences = 0;
        for (std::size_t i = 0; i < pair_count; ++i) {
            if (estimated_pair[i] != 0 && matched[i].has_value()) {
                const match::CameraPair& pair = candidates[i];
                estimated_incidences += estimated_cameras.count(pair.a) != 0 ? 1U : 0U;
                estimated_incidences += estimated_cameras.count(pair.b) != 0 ? 1U : 0U;
            }
        }
        if (estimated_lens_graph_is_sparse(estimated_incidences, estimated_cameras.size())) {
            // Pairs are independent and write only their own slots, so they run
            // in parallel; errors are collected and rethrown in pair order.
            std::vector<std::string> reverify_errors(pair_count);
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
            for (std::ptrdiff_t pair_index = 0; pair_index < static_cast<std::ptrdiff_t>(pair_count);
                 ++pair_index) {
                const std::size_t i = static_cast<std::size_t>(pair_index);
                if (estimated_pair[i] == 0) {
                    continue;
                }
                const match::CameraPair& pair = candidates[i];
                try {
                    const KeypointSet& set_a = *set_of.at(pair.a);
                    const KeypointSet& set_b = *set_of.at(pair.b);
                    const std::vector<KeypointMatch> putative = match::match_descriptors(
                        set_a.descriptors, set_b.descriptors, match::MatchOptions{});
                    if (putative.size() < kMinPairInliers) {
                        matched[i] = std::nullopt;
                        reject_reason[i] = 1;
                        continue;
                    }
                    std::vector<std::size_t> order(putative.size());
                    for (std::size_t k = 0; k < order.size(); ++k) order[k] = k;
                    std::vector<int> descriptor_distance(putative.size(), 0);
                    for (std::size_t k = 0; k < putative.size(); ++k) {
                        descriptor_distance[k] = match::hamming(
                            set_a.descriptors[putative[k].index_a],
                            set_b.descriptors[putative[k].index_b]);
                    }
                    std::sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
                        if (descriptor_distance[x] != descriptor_distance[y]) {
                            return descriptor_distance[x] < descriptor_distance[y];
                        }
                        return x < y;
                    });
                    std::vector<Eigen::Vector2d> px_a(putative.size());
                    std::vector<Eigen::Vector2d> px_b(putative.size());
                    for (std::size_t k = 0; k < order.size(); ++k) {
                        const KeypointMatch& m = putative[order[k]];
                        px_a[k] = keypoint_to_pixel(set_a.keypoints[m.index_a]);
                        px_b[k] = keypoint_to_pixel(set_b.keypoints[m.index_b]);
                    }
                    const Calibration& cal_a = sensor_of.at(pair.a)->calibration;
                    const Calibration& cal_b = sensor_of.at(pair.b)->calibration;
                    sfm::FundamentalOptions tight;
                    tight.threshold_px = std::max(
                        sparse_estimated_lens_epipolar_threshold_px(cal_a.width, cal_a.height),
                        sparse_estimated_lens_epipolar_threshold_px(cal_b.width, cal_b.height));
                    tight.seed = pair_seed(pair.a, pair.b);
                    tight.progressive = true;
                    const sfm::FundamentalResult geometric =
                        sfm::estimate_fundamental_ransac(px_a, px_b, tight);
                    std::vector<std::uint8_t> inlier(putative.size(), 0);
                    for (std::size_t k = 0; k < order.size(); ++k) {
                        inlier[order[k]] = geometric.inliers[k];
                    }
                    const std::size_t geometric_inliers =
                        geometric.success ? geometric.inlier_count : std::size_t{0};
                    epipolar_inliers[i] = static_cast<std::uint32_t>(geometric_inliers);
                    if (geometric_inliers < kMinPairInliers) {
                        matched[i] = std::nullopt;
                        reject_reason[i] = 2;
                        continue;
                    }
                    const Mask* mask_a =
                        filter_mask ? mask::matching_mask(*chunk, pair.a, apply_masks) : nullptr;
                    const Mask* mask_b =
                        filter_mask ? mask::matching_mask(*chunk, pair.b, apply_masks) : nullptr;
                    const Frame& frame_a = *frame_of.at(pair.a);
                    const Frame& frame_b = *frame_of.at(pair.b);
                    PairMatches result;
                    result.camera_a = pair.a;
                    result.camera_b = pair.b;
                    for (std::size_t k = 0; k < putative.size(); ++k) {
                        if (inlier[k] == 0) {
                            continue;
                        }
                        if (mask_a != nullptr) {
                            const Keypoint& kp = set_a.keypoints[putative[k].index_a];
                            if (mask::keypoint_near_mask_boundary(
                                    *mask_a, static_cast<double>(kp.x), static_cast<double>(kp.y),
                                    frame_a.width(), frame_a.height())) {
                                continue;
                            }
                        }
                        if (mask_b != nullptr) {
                            const Keypoint& kp = set_b.keypoints[putative[k].index_b];
                            if (mask::keypoint_near_mask_boundary(
                                    *mask_b, static_cast<double>(kp.x), static_cast<double>(kp.y),
                                    frame_b.width(), frame_b.height())) {
                                continue;
                            }
                        }
                        result.matches.push_back(putative[k]);
                    }
                    if (result.matches.size() < kMinPairInliers) {
                        matched[i] = std::nullopt;
                        reject_reason[i] = 3;
                        continue;
                    }
                    sort_pairs_matches(result.matches);
                    matched[i] = std::move(result);
                    reject_reason[i] = 0;
                } catch (const std::exception& e) {
                    reverify_errors[i] = "camera pair (" + std::to_string(pair.a) + ", " +
                                         std::to_string(pair.b) + "): " + e.what();
                }
            }
            for (const std::string& error : reverify_errors) {
                if (!error.empty()) throw Error(error);
            }
            if (Log::enabled(LogLevel::Info)) {
                log(LogLevel::Info)
                    << "MatchPhotos: sparse estimated-lens block (" << estimated_incidences
                    << " pair incidence(s) for " << estimated_cameras.size()
                    << " estimated camera(s), mean "
                    << static_cast<double>(estimated_incidences) /
                           static_cast<double>(estimated_cameras.size())
                    << " < " << kSparseIncidentPairsPerEstimatedCamera
                    << "); estimated-lens pairs re-verified at the tight cap";
            }
        }
    }
    if (Log::enabled(LogLevel::Info) && pair_count > 0) {
        std::size_t few_putative = 0, failed_geometry = 0, masked = 0, kept = 0;
        std::vector<std::size_t> inliers;
        for (std::size_t i = 0; i < pair_count; ++i) {
            few_putative += reject_reason[i] == 1;
            failed_geometry += reject_reason[i] == 2;
            masked += reject_reason[i] == 3;
            if (matched[i].has_value()) {
                ++kept;
                inliers.push_back(matched[i]->matches.size());
            }
        }
        std::sort(inliers.begin(), inliers.end());
        std::vector<std::uint32_t> putative_sorted = putative_count;
        std::vector<std::uint32_t> failed_inliers;
        for (std::size_t i = 0; i < pair_count; ++i) {
            if (reject_reason[i] == 2) failed_inliers.push_back(epipolar_inliers[i]);
        }
        std::sort(putative_sorted.begin(), putative_sorted.end());
        std::sort(failed_inliers.begin(), failed_inliers.end());
        log(LogLevel::Info) << "MatchPhotos: putative matches per pair median "
                            << putative_sorted[putative_sorted.size() / 2] << ", 90th percentile "
                            << putative_sorted[putative_sorted.size() * 9 / 10]
                            << "; best epipolar inliers of the failing pairs median "
                            << (failed_inliers.empty() ? 0 : failed_inliers[failed_inliers.size() / 2])
                            << ", 90th percentile "
                            << (failed_inliers.empty() ? 0 : failed_inliers[failed_inliers.size() * 9 / 10]);
        {
            // Verification by distance in capture order: neighbours in a strip should
            // verify nearly always, so this separates weak matching from a bad pair list.
            std::unordered_map<std::int32_t, std::size_t> position;
            for (std::size_t i = 0; i < camera_ids.size(); ++i) position[camera_ids[i]] = i;
            const std::size_t edges[] = {1, 2, 5, 20, static_cast<std::size_t>(-1)};
            std::size_t total[5] = {0, 0, 0, 0, 0}, ok[5] = {0, 0, 0, 0, 0};
            std::vector<std::uint32_t> adjacent_putative;
            std::string unverified_adjacent;
            for (std::size_t i = 0; i < pair_count; ++i) {
                const std::size_t pa = position.at(candidates[i].a);
                const std::size_t pb = position.at(candidates[i].b);
                const std::size_t gap = pa > pb ? pa - pb : pb - pa;
                std::size_t bucket = 0;
                while (gap > edges[bucket]) ++bucket;
                ++total[bucket];
                ok[bucket] += matched[i].has_value();
                if (gap == 1) {
                    adjacent_putative.push_back(putative_count[i]);
                    if (!matched[i].has_value()) {
                        if (!unverified_adjacent.empty()) unverified_adjacent += ", ";
                        unverified_adjacent += std::to_string(candidates[i].a) + "-" +
                                               std::to_string(candidates[i].b);
                    }
                }
            }
            std::sort(adjacent_putative.begin(), adjacent_putative.end());
            log(LogLevel::Info) << "MatchPhotos: verified/candidate by capture-order gap: 1: " << ok[0]
                                << "/" << total[0] << ", 2: " << ok[1] << "/" << total[1] << ", 3-5: "
                                << ok[2] << "/" << total[2] << ", 6-20: " << ok[3] << "/" << total[3]
                                << ", >20: " << ok[4] << "/" << total[4]
                                << "; putative matches of gap-1 pairs median "
                                << (adjacent_putative.empty()
                                        ? 0
                                        : adjacent_putative[adjacent_putative.size() / 2]);
            if (!unverified_adjacent.empty()) {
                log(LogLevel::Info) << "MatchPhotos: unverified adjacent pairs: "
                                    << unverified_adjacent;
            }
        }
        log(LogLevel::Info) << "MatchPhotos: " << kept << "/" << pair_count << " pair(s) verified ("
                            << few_putative << " with too few putative matches, " << failed_geometry
                            << " failing the epipolar check, " << masked << " lost to masks)"
                            << (inliers.empty() ? std::string{}
                                                : ", inliers per verified pair min " +
                                                      std::to_string(inliers.front()) + ", median " +
                                                      std::to_string(inliers[inliers.size() / 2]));
    }

    // -- merge with existing pairs (or replace) ------------------------------
    std::vector<PairMatches> all_matches;
    if (!reset_matches) {
        all_matches = chunk->tie_points().matches;
    }
    for (auto& result : matched) {
        if (result.has_value()) {
            all_matches.push_back(std::move(*result));
        }
    }
    sort_pairs(all_matches);

    if (Log::enabled(LogLevel::Info) && !camera_ids.empty()) {
        std::map<std::string, std::size_t> kinds;
        for (const std::int32_t id : camera_ids) {
            const Camera* camera = camera_by_id.at(id);
            const Calibration& cal = sensor_of.at(id)->calibration;
            ++kinds["orientation " + std::to_string(camera->orientation) + ", sensor " + std::to_string(cal.width) + "x" +
                    std::to_string(cal.height) + ", f " + std::to_string(static_cast<int>(cal.f))];
        }
        std::string text;
        for (const auto& kind : kinds) text += " [" + kind.first + ": " + std::to_string(kind.second) + "]";
        log(LogLevel::Info) << "MatchPhotos: cameras by EXIF orientation, sensor size and focal:" << text;
    }
    if (Log::enabled(LogLevel::Info) && camera_ids.size() > 1) {
        // Verification of each referenced camera's nearest neighbours by position,
        // independent of capture order and of which pairs were preselected.
        std::unordered_map<std::uint64_t, std::size_t> verified_count;
        for (const PairMatches& pair : all_matches) {
            verified_count[pair_key(pair.camera_a, pair.camera_b)] = pair.matches.size();
        }
        struct Placed { std::int32_t id; Eigen::Vector3d xyz; };
        std::vector<Placed> placed_cameras;
        for (const std::int32_t id : camera_ids) {
            const Camera* camera = camera_by_id.at(id);
            if (!camera->reference.location.has_value()) continue;
            const Eigen::Vector3d& p = *camera->reference.location;
            placed_cameras.push_back({id, Eigen::Vector3d(p.x() * 111320.0 * std::cos(p.y() * 3.14159265358979 / 180.0),
                                                          p.y() * 111320.0, p.z())});
        }
        std::vector<std::size_t> nn_inliers;
        std::size_t listed = 0;
        std::string listing;
        for (const Placed& a : placed_cameras) {
            std::vector<std::pair<double, const Placed*>> near;
            for (const Placed& b : placed_cameras) {
                if (b.id != a.id) near.emplace_back((a.xyz - b.xyz).norm(), &b);
            }
            const std::size_t take = std::min<std::size_t>(3, near.size());
            std::partial_sort(near.begin(), near.begin() + static_cast<std::ptrdiff_t>(take), near.end(),
                              [](const auto& x, const auto& y) { return x.first < y.first; });
            for (std::size_t k = 0; k < take; ++k) {
                const std::int32_t lo = std::min(a.id, near[k].second->id);
                const std::int32_t hi = std::max(a.id, near[k].second->id);
                const auto it = verified_count.find(pair_key(lo, hi));
                const std::size_t count = it == verified_count.end() ? 0 : it->second;
                nn_inliers.push_back(count);
                if (k == 0 && listed < 10 && &a == &placed_cameras[listed * 7 % placed_cameras.size()]) {
                    ++listed;
                    listing += " [" + camera_by_id.at(a.id)->label + " - " + camera_by_id.at(near[k].second->id)->label +
                               " " + std::to_string(static_cast<int>(near[k].first)) + " m: " + std::to_string(count) + "]";
                }
            }
        }
        std::sort(nn_inliers.begin(), nn_inliers.end());
        if (!nn_inliers.empty()) {
            std::size_t verified = 0;
            for (const std::size_t n : nn_inliers) verified += n > 0;
            log(LogLevel::Info) << "MatchPhotos: each camera's 3 nearest neighbours by position: " << verified << "/"
                                << nn_inliers.size() << " verified, inliers median (zero when unverified) "
                                << nn_inliers[nn_inliers.size() / 2] << ", median of the verified "
                                << [&] { std::vector<std::size_t> v; for (auto n : nn_inliers) if (n) v.push_back(n);
                                         return v.empty() ? std::size_t{0} : v[v.size() / 2]; }()
                                << ";" << listing;
        }
    }

    // -- guided matching: needs an alignment; its matches are 3-D checked inside
    lap("match_post");  // sparse re-verification and the diagnostics before it
    progress.update("guided", 0.0);
    std::optional<match::GuidedResult> guided_result;
    if (guided_matching) {
        const match::GuidedAvailability available = match::guided_availability(*chunk);
        if (available.aligned_cameras < 2 || available.triangulated_tracks == 0) {
            if (Log::enabled(LogLevel::Info)) {
                log(LogLevel::Info) << "MatchPhotos: guided matching skipped, "
                                    << available.aligned_cameras << " camera(s) aligned and "
                                    << available.triangulated_tracks
                                    << " triangulated tie point(s) (needs an alignment)";
            }
        } else {
            match::GuidedOptions options;
            options.neighbors = static_cast<int>(guided_neighbors);
            options.verify.reprojection_px = reprojection_px;
            guided_result = match::run_guided_matching(document, *chunk, keypoint_sets,
                                                       all_matches, options, apply_masks, progress);
            if (Log::enabled(LogLevel::Info)) {
                log(LogLevel::Info) << "MatchPhotos: guided matching proposed "
                                    << guided_result->proposed << ", accepted "
                                    << guided_result->accepted_local << " local and "
                                    << guided_result->accepted_projected << " projected, added "
                                    << guided_result->refilled << " keypoint(s)";
            }
        }
    }
    progress.update("guided", 1.0);
    lap("guided");

    // -- tracks --------------------------------------------------------------
    const std::size_t weak_min = static_cast<std::size_t>(weak_points_min);
    const auto make_tracks = [&]() {
        std::vector<Track> built = match::build_tracks(all_matches);
        if (filter_weak_points) {
            built = match::filter_weak_tracks(built, weak_min);
        }
        return match::limit_tracks(built, static_cast<std::size_t>(tiepoint_limit));
    };
    progress.update("tracks", 0.0);
    std::vector<Track> tracks = make_tracks();
    progress.update("tracks", 1.0);
    lap("tracks");

    // -- optional verification of the finished pairs -------------------------
    const auto verify_start = std::chrono::steady_clock::now();
    bool matches_changed = false;

    progress.update("verify3d", 0.0);
    if (verify_3d) {
        std::size_t registered = 0;
        for (const std::int32_t id : camera_ids) {
            if (camera_by_id.at(id)->enabled) ++registered;
        }
        if (registered < 2) {
            if (Log::enabled(LogLevel::Info)) {
                log(LogLevel::Info) << "MatchPhotos: 3-D verification skipped, " << registered
                                    << " camera(s) aligned (needs at least 2)";
            }
        } else {
            match::Ransac3dOptions options;
            options.reprojection_px = reprojection_px;
            options.min_support = min_support;
            options.min_inliers = static_cast<std::size_t>(min_inliers_3d);

            std::vector<PairMatches> verified;
            verified.reserve(all_matches.size());
            std::size_t dropped_pairs = 0;
            std::size_t dropped_matches = 0;
            const std::size_t pair_total = all_matches.size();
            for (std::size_t i = 0; i < pair_total; ++i) {
                PairMatches& pair = all_matches[i];
                const auto cam_a = camera_by_id.find(pair.camera_a);
                const auto cam_b = camera_by_id.find(pair.camera_b);
                if (cam_a == camera_by_id.end() || cam_b == camera_by_id.end() ||
                    !cam_a->second->enabled || !cam_b->second->enabled) {
                    verified.push_back(std::move(pair));  // no two poses: nothing to test
                    continue;
                }
                match::PairView view_a;
                view_a.calibration = &sensor_of.at(pair.camera_a)->calibration;
                view_a.pose = cam_a->second->pose;
                view_a.keypoints = set_of.at(pair.camera_a);
                match::PairView view_b;
                view_b.calibration = &sensor_of.at(pair.camera_b)->calibration;
                view_b.pose = cam_b->second->pose;
                view_b.keypoints = set_of.at(pair.camera_b);

                const match::Ransac3dResult result =
                    match::verify_pair_3d(pair.matches, view_a, view_b, options);
                if (!result.keep) {
                    ++dropped_pairs;
                    dropped_matches += pair.matches.size();
                    matches_changed = true;
                } else if (result.inliers != pair.matches.size()) {
                    PairMatches kept;
                    kept.camera_a = pair.camera_a;
                    kept.camera_b = pair.camera_b;
                    for (std::size_t k = 0; k < pair.matches.size(); ++k) {
                        if (result.consistent[k] != 0) {
                            kept.matches.push_back(pair.matches[k]);
                        }
                    }
                    dropped_matches += pair.matches.size() - kept.matches.size();
                    matches_changed = true;
                    verified.push_back(std::move(kept));
                } else {
                    verified.push_back(std::move(pair));
                }
                if (progress.is_cancelled()) {
                    throw CancelledError("MatchPhotos was cancelled");
                }
                progress.update("verify3d",
                                static_cast<double>(i + 1) / static_cast<double>(pair_total));
            }
            all_matches = std::move(verified);
            if (Log::enabled(LogLevel::Info)) {
                log(LogLevel::Info) << "MatchPhotos: 3-D verification dropped " << dropped_pairs
                                    << " pair(s) and " << dropped_matches << " match(es)";
            }
        }
    }
    progress.update("verify3d", 1.0);
    lap("verify3d");

    progress.update("clusters", 0.0);
    if (cluster_filter) {
        match::ClusterOptions options;
        options.cell_px = cluster_cell_px;
        options.max_per_cell = static_cast<std::size_t>(cluster_max_per_cell);

        std::vector<PairMatches> filtered;
        filtered.reserve(all_matches.size());
        std::size_t dropped_matches = 0;
        for (PairMatches& pair : all_matches) {
            const auto set_a = set_of.find(pair.camera_a);
            const auto set_b = set_of.find(pair.camera_b);
            if (set_a == set_of.end() || set_b == set_of.end()) {
                filtered.push_back(std::move(pair));
                continue;
            }
            std::vector<KeypointMatch> kept =
                match::filter_clusters(pair.matches, *set_a->second, *set_b->second, options);
            if (kept.size() == pair.matches.size()) {
                filtered.push_back(std::move(pair));
                continue;
            }
            dropped_matches += pair.matches.size() - kept.size();
            matches_changed = true;
            if (kept.size() >= kMinPairInliers) {
                pair.matches = std::move(kept);
                filtered.push_back(std::move(pair));
            }
        }
        all_matches = std::move(filtered);
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "MatchPhotos: cluster filter dropped " << dropped_matches
                                << " match(es)";
        }
    }
    progress.update("clusters", 1.0);
    lap("clusters");

    // -- finalize ------------------------------------------------------------
    progress.update("finalize", 0.0);
    if (matches_changed) {
        tracks = make_tracks();  // the verified matches define the final tie points
    }
    if (verify_3d || cluster_filter) {
        if (Log::enabled(LogLevel::Info)) {
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - verify_start)
                                  .count();
            log(LogLevel::Info) << "MatchPhotos: verification stages took " << ms << " ms";
        }
    }
    if (!store_keypoints) {
        match::compact_keypoints(keypoint_sets, all_matches, tracks);
    }
    progress.update("finalize", 1.0);
    lap("finalize");
    if (Log::enabled(LogLevel::Info)) {
        // Connected components of the verified view graph: the alignment can only
        // ever register one component.
        std::unordered_map<std::int32_t, std::int32_t> parent;
        for (const std::int32_t id : camera_ids) parent[id] = id;
        const auto find = [&parent](std::int32_t x) {
            while (parent[x] != x) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        };
        for (const PairMatches& pair : all_matches) {
            if (parent.count(pair.camera_a) == 0 || parent.count(pair.camera_b) == 0) continue;
            parent[find(pair.camera_a)] = find(pair.camera_b);
        }
        std::unordered_map<std::int32_t, std::size_t> sizes;
        for (const std::int32_t id : camera_ids) ++sizes[find(id)];
        std::size_t largest = 0;
        for (const auto& entry : sizes) largest = std::max(largest, entry.second);
        std::size_t observed_cameras = 0;
        {
            std::unordered_set<std::int32_t> seen;
            for (const Track& track : tracks)
                for (const Observation& o : track.observations) seen.insert(o.camera_id);
            observed_cameras = seen.size();
        }
        log(LogLevel::Info) << "MatchPhotos: " << all_matches.size() << " verified pair(s), "
                            << tracks.size() << " track(s) seen by " << observed_cameras
                            << " camera(s); view graph has " << sizes.size()
                            << " component(s), largest " << largest << " camera(s)";
    }

    // -- commit atomically: every stage succeeded, so the chunk may change ----
    TiePoints& tie_points = chunk->tie_points();
    tie_points.keypoint_sets = std::move(keypoint_sets);
    tie_points.matches = std::move(all_matches);
    tie_points.tracks = std::move(tracks);
    if (detected_here) {
        // "1" if any committed keypoint set is known to be spatially culled,
        // "0" if every set is known unculled. A reused set with no recorded
        // cull state (an older DetectFeatures or another producer) makes the
        // run's state unknown rather than falsely "0".
        std::string cull_state = any_spatial_cull ? "1" : "0";
        if (!any_spatial_cull && !have_set.empty()) {
            const std::string* previous = chunk->meta().find("DetectFeatures/spatial_cull/active");
            if (previous == nullptr || *previous == "unknown") {
                cull_state = "unknown";
            }
        }
        chunk->meta().set("DetectFeatures/spatial_cull/active", cull_state);
    }
    if (guided_result.has_value()) {
        Meta& meta = chunk->meta();
        meta.set("MatchPhotos/guided/proposed", std::to_string(guided_result->proposed));
        meta.set("MatchPhotos/guided/accepted_local",
                 std::to_string(guided_result->accepted_local));
        meta.set("MatchPhotos/guided/accepted_projected",
                 std::to_string(guided_result->accepted_projected));
        meta.set("MatchPhotos/guided/refilled", std::to_string(guided_result->refilled));
    }
}

}  // namespace alphashape
