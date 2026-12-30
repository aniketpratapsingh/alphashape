#include "common/algorithm/feature/detect_features_task.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <optional>
#include <set>
#include <vector>

#if defined(ALPHASHAPE_HAVE_OPENMP)
#include <omp.h>
#endif

#include "base/platform/env.hpp"
#include "base/platform/memory.hpp"
#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/feature/dog_detector.hpp"
#include "common/algorithm/feature/mldb_descriptor.hpp"
#include "common/algorithm/mask/mask_application.hpp"
#include "common/algorithm/match/tracks.hpp"
#include "common/core/chunk.hpp"
#include "common/core/frame.hpp"
#include "common/io/camera_image.hpp"
#include "image/io/image_io.hpp"
#include "model/camera/film_geometry.hpp"

namespace alphashape {

void DetectFeaturesTask::declare_params(Params& params) const {
    // Names follow Metashape's matchPhotos() parameters so scripts
    // read the same; the defaults are its publicly documented API defaults.
    params.declare({"keypoint_limit", ParamType::Int, std::int64_t{40000},
                    "Maximum keypoints per image, strongest first. 0 = no limit."});
    params.declare({"keypoint_limit_per_mpx", ParamType::Int, std::int64_t{1000},
                    "Maximum keypoints per megapixel. 0 = no limit."});
    params.declare({"descriptor_type", ParamType::String, std::string{"mldb"},
                    "Descriptor to compute. Only 'mldb' in this version."});
    params.declare({"fiducial_exclusion_mm", ParamType::Float, 5.0,
                    "Drop keypoints this close to a fiducial mark or to the "
                    "normalised image border on scanned-film cameras."});
    params.declare({"apply_masks", ParamType::Bool, true,
                    "Drop keypoints on masked-out pixels (needs masks/apply/matching on)."});
}

std::vector<Stage> DetectFeaturesTask::stages() const {
    return {Stage{"detect", 1}};  // one image per work item
}

namespace {

/// The keypoint cap from the two limits: 0 (or negative) means "no limit" for
/// each. Kept as a free helper over plain integers so MatchPhotos can pass its
/// own (already validated) values into detect_keypoints_for_frame.
std::size_t keypoint_cap_from_limits(std::int64_t limit, std::int64_t per_mpx, int width,
                                     int height) {
    if (limit < 0 || per_mpx < 0) {
        throw ValueError("keypoint limits must be non-negative");
    }
    std::size_t cap = std::numeric_limits<std::size_t>::max();
    if (limit > 0) cap = static_cast<std::size_t>(limit);
    if (per_mpx > 0) {
        const double mpx = static_cast<double>(width) * static_cast<double>(height) / 1.0e6;
        cap = std::min(cap, static_cast<std::size_t>(static_cast<double>(per_mpx) * mpx));
    }
    return cap;
}

/// Grid of square cells covering the frame, about 192 cells in total. The
/// spatial keypoint cull and the selection-coverage statistic both use it, so
/// they measure and act on the same partition of the image.
struct KeypointGrid {
    int cells_x = 1;
    int cells_y = 1;
};

KeypointGrid keypoint_grid(int width, int height) {
    const double cell_area =
        static_cast<double>(width) * static_cast<double>(height) / 192.0;
    const double cell_side = std::sqrt(std::max(1.0, cell_area));
    KeypointGrid grid;
    grid.cells_x = std::clamp(
        static_cast<int>(std::lround(static_cast<double>(width) / cell_side)), 1, width);
    grid.cells_y = std::clamp(
        static_cast<int>(std::lround(static_cast<double>(height) / cell_side)), 1, height);
    return grid;
}

std::size_t keypoint_grid_cell(float x, float y, int width, int height,
                               const KeypointGrid& grid) {
    const int cx = std::clamp(
        static_cast<int>(static_cast<double>(x) * grid.cells_x /
                         static_cast<double>(width)),
        0, grid.cells_x - 1);
    const int cy = std::clamp(
        static_cast<int>(static_cast<double>(y) * grid.cells_y /
                         static_cast<double>(height)),
        0, grid.cells_y - 1);
    return static_cast<std::size_t>(cy) * static_cast<std::size_t>(grid.cells_x) +
           static_cast<std::size_t>(cx);
}

/// Selection coverage of the global strongest-first cap of `cap` keypoints over
/// the frame. `get_xy(i)` returns the i-th strongest keypoint's (x, y). The
/// score is the kept fraction (selected / detected) minus the mean of the two
/// normalised coverage measures of the selected keypoints on the shared grid:
/// the entropy of their per-cell counts and the fraction of cells holding at
/// least one of them. Both run 0..1; the mean is 0 for a selection packed into a
/// single cell and 1 for a uniform selection over the whole grid. A low score
/// therefore means the cap keeps only a small share of the detections and
/// spreads them thinly over the frame; a high score means the cap keeps most of
/// them or they stay concentrated where the image has structure.
template <typename GetXY>
KeypointSelectionCoverage selection_coverage_impl(std::size_t detected, std::size_t cap,
                                                  int width, int height,
                                                  const KeypointGrid& grid, GetXY&& get_xy) {
    KeypointSelectionCoverage result;
    const std::size_t selected = std::min(cap, detected);
    if (selected == 0 || detected == 0) return result;
    result.measured = true;
    std::vector<std::size_t> counts(static_cast<std::size_t>(grid.cells_x) *
                                        static_cast<std::size_t>(grid.cells_y),
                                    0);
    for (std::size_t i = 0; i < selected; ++i) {
        const Eigen::Vector2f xy = get_xy(i);
        ++counts[keypoint_grid_cell(xy.x(), xy.y(), width, height, grid)];
    }
    double entropy = 0.0;
    std::size_t occupied = 0;
    const double total = static_cast<double>(selected);
    for (const std::size_t count : counts) {
        if (count == 0) continue;
        ++occupied;
        const double p = static_cast<double>(count) / total;
        entropy -= p * std::log(p);
    }
    const double cells = static_cast<double>(counts.size());
    const double normalised_entropy = counts.size() > 1 ? entropy / std::log(cells) : 0.0;
    const double occupied_fraction = static_cast<double>(occupied) / cells;
    const double kept_fraction =
        static_cast<double>(selected) / static_cast<double>(detected);
    result.coverage =
        kept_fraction - 0.5 * (normalised_entropy + occupied_fraction);
    return result;
}

KeypointSelectionCoverage selection_coverage(const std::vector<Detection>& detections,
                                             std::size_t cap, int width, int height,
                                             const KeypointGrid& grid) {
    return selection_coverage_impl(
        detections.size(), cap, width, height, grid, [&detections](std::size_t i) {
            return Eigen::Vector2f(detections[i].keypoint.x, detections[i].keypoint.y);
        });
}

/// Below this selection coverage the cap is treated as the binding constraint
/// and the budget is spread round-robin over the grid instead of taken
/// strongest-first globally; at or above it the global selection is unchanged.
///
/// The coverage score (kept fraction r minus the mean of the normalised per-cell
/// entropy H and the occupied-cell fraction C of the kept keypoints) measured
/// with the trigger disabled, as min / median / max over each run's images:
///   scale block (524 x 18 MP at 250 kp/mpx):   -0.88 / -0.71 / +0.25
///   aerial-nadir (30 x 20 MP at 250 kp/mpx):   -0.85 / -0.58 / -0.18
///   terrestrial-laser (30 x 24 MP at 250):     -0.15 / +0.23 / +0.42
///   gcp-eurosdr (430 x 20 MP at 250):          -0.79 / -0.43 / +0.10
///   gcp-rtk (176 x 20 MP at 500):              -0.88 / -0.73 / -0.59
/// With the threshold at -0.18 the cull fires on 97% of the scale block, 100%
/// of aerial-nadir and 82% of gcp-eurosdr, and on none of terrestrial-laser:
/// its lowest frame (-0.152, a frame where the cap keeps 61% of the detections
/// spread over most cells) is above the threshold by 0.03. Images where the
/// cap does not cut the detections have r = 1 and never enter the cull branch.
///
/// The grid spread is only applied when the cap is also sparse: below this many
/// keypoints per grid cell the strongest-first selection runs out of budget
/// across the frame, while a denser cap already gives every cell a usable share
/// and promoting weaker detections there only trades strong keypoints for weak
/// ones without gaining coverage. gcp-rtk's 500 kp/mpx cap is 9980 keypoints
/// over about 187 cells (53 per cell) and keeps the global selection; the
/// 250 kp/mpx blocks are 4494-4990 keypoints (23-27 per cell).

}  // namespace

void log_keypoint_selection_coverage(const char* task,
                                     const std::vector<KeypointSelectionCoverage>& coverage) {
    if (!Log::enabled(LogLevel::Info)) return;
    std::vector<double> values;
    std::size_t culled = 0;
    for (const KeypointSelectionCoverage& c : coverage) {
        if (c.measured) values.push_back(c.coverage);
        if (c.culled) ++culled;
    }
    if (values.empty()) return;
    std::sort(values.begin(), values.end());
    log(LogLevel::Info) << task << ": keypoint selection coverage over " << values.size()
                        << " image(s) (kept fraction minus the mean normalised grid entropy "
                           "and occupied-cell fraction), min/median/max "
                        << values.front() << "/" << values[values.size() / 2] << "/"
                        << values.back() << "; grid cull below " << kSelectionCoverageThreshold
                        << " applied to " << culled << " of " << values.size() << " image(s)";
}

KeypointSelectionCoverage measure_keypoint_selection_coverage(
    const std::vector<Keypoint>& keypoints, std::size_t cap, int width, int height) {
    const KeypointGrid grid = keypoint_grid(width, height);
    return selection_coverage_impl(
        keypoints.size(), cap, width, height, grid, [&keypoints](std::size_t i) {
            return Eigen::Vector2f(keypoints[i].x, keypoints[i].y);
        });
}

int detection_concurrency(int threads, double image_pixels, std::uint64_t budget_bytes) {
    const int wanted = std::max(1, threads);
    if (budget_bytes == 0 || !(image_pixels > 0.0)) {
        return wanted;
    }
    const double per_image = image_pixels * kDetectionBytesPerPixel;
    const double share = kDetectionBudgetShare * static_cast<double>(budget_bytes);
    const double fitting = std::floor(share / per_image);
    if (fitting >= static_cast<double>(wanted)) {
        return wanted;
    }
    return std::max(1, static_cast<int>(fitting));
}

int detection_concurrency_for(const std::vector<const Frame*>& frames) {
#if defined(ALPHASHAPE_HAVE_OPENMP)
    const int threads = omp_get_max_threads();
#else
    const int threads = 1;
#endif
    double largest = 0.0;
    for (const Frame* frame : frames) {
        largest = std::max(largest, static_cast<double>(frame->width()) *
                                        static_cast<double>(frame->height()));
    }
    return detection_concurrency(threads, largest, platform::memory_budget_bytes());
}

KeypointSet detect_keypoints_for_frame(const Document& document, const Chunk& chunk,
                                       const Frame& frame,
                                       std::int64_t keypoint_limit,
                                       std::int64_t keypoint_limit_per_mpx,
                                       double fiducial_exclusion_mm,
                                       const Mask* mask,
                                       KeypointSelectionCoverage* coverage,
                                       DetectionPhaseTimes* phase_times) {
    using PhaseClock = std::chrono::steady_clock;
    PhaseClock::time_point phase_start = PhaseClock::now();
    // Charges the time since the previous mark to one phase counter.
    const auto charge = [&](std::atomic<std::int64_t> DetectionPhaseTimes::*counter) {
        const PhaseClock::time_point now = PhaseClock::now();
        if (phase_times != nullptr) {
            (phase_times->*counter)
                .fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(now - phase_start).count(),
                           std::memory_order_relaxed);
        }
        phase_start = now;
    };
    if (frame.camera_id() < 0) {
        throw Error("frame '" + frame.path() + "' is not linked to a camera");
    }
    const Camera* camera = nullptr;
    for (const Camera& candidate : chunk.cameras()) {
        if (candidate.id == frame.camera_id()) {
            camera = &candidate;
            break;
        }
    }
    if (camera == nullptr) {
        throw Error("frame '" + frame.path() + "' names a camera that is not in "
                    "the chunk");
    }
    // Reads the raw scan for a digital camera and the film-normalised image for
    // a scanned film, so detection always sees pipeline pixels.
    // The decoded RGB is only needed for its luminance and size, so it is
    // released before the scale space (the detection peak) is built.
    int width = 0;
    int height = 0;
    FloatImage luminance;
    {
        const Image image = load_camera_image(document, chunk, *camera);
        width = image.width();
        height = image.height();
        luminance = image.to_luminance();
    }
    charge(&DetectionPhaseTimes::decode_ns);
    // The device scale space is opt-in (see DogParams::use_gpu).
    DogParams dog_params;
    dog_params.use_gpu = platform::get_env("ALPHASHAPE_GPU_DOG") == "1";
    const DogDetector detector(dog_params);
    const ScaleSpace space = detector.build_scale_space(luminance);
    luminance = FloatImage();
    charge(&DetectionPhaseTimes::scale_space_ns);
    std::vector<Detection> detections = detector.detect(space);
    charge(&DetectionPhaseTimes::extrema_ns);

    // Fiducial marks are at the same film position in every frame and would
    // form zero-parallax matches. A general border/mask is handled by the
    // mask pipeline; this only covers the film frame's own geometry.
    if (fiducial_exclusion_mm > 0.0) {
        const Sensor* sensor = find_effective_sensor(chunk, *camera);
        if (sensor != nullptr && sensor->film.enabled &&
            film_geometry_complete(sensor->film)) {
            const FilmSettings& film = sensor->film;
            const FilmSize size = film_normalised_size(film);
            const double radius =
                fiducial_exclusion_mm / film.resolution_mm_per_px;
            const double max_x = static_cast<double>(size.first) - radius;
            const double max_y = static_cast<double>(size.second) - radius;
            std::vector<Eigen::Vector2d> marks;
            marks.reserve(film.fiducials.size());
            for (const Fiducial& fiducial : film.fiducials) {
                marks.push_back(
                    normalised_from_film_mm(film, fiducial.film_mm));
            }
            const auto excluded = [&](const Detection& detection) {
                // Detector coordinates put the top-left pixel centre at (0, 0);
                // the normalised frame follows the Calibration convention.
                const Eigen::Vector2d point(
                    static_cast<double>(detection.keypoint.x) + 0.5,
                    static_cast<double>(detection.keypoint.y) + 0.5);
                if (point.x() < radius || point.y() < radius ||
                    point.x() > max_x || point.y() > max_y) {
                    return true;
                }
                for (const Eigen::Vector2d& mark : marks) {
                    if ((point - mark).norm() < radius) {
                        return true;
                    }
                }
                return false;
            };
            detections.erase(
                std::remove_if(detections.begin(), detections.end(), excluded),
                detections.end());
        }
    }

    // Masked-out keypoints go before the cap, so the cap is spent on usable
    // ones, and before the descriptors, which are only built for survivors.
    if (mask != nullptr) {
        detections.erase(
            std::remove_if(detections.begin(), detections.end(),
                           [&](const Detection& detection) {
                               return mask::keypoint_is_masked(*mask, static_cast<double>(detection.keypoint.x),
                                                               static_cast<double>(detection.keypoint.y), width,
                                                               height);
                           }),
            detections.end());
    }

    // Strongest first; ties broken by position so output is deterministic
    // regardless of thread scheduling.
    const auto strongest_first = [](const Detection& a, const Detection& b) {
        if (a.response != b.response) return a.response > b.response;
        if (a.keypoint.y != b.keypoint.y) return a.keypoint.y < b.keypoint.y;
        if (a.keypoint.x != b.keypoint.x) return a.keypoint.x < b.keypoint.x;
        return a.keypoint.orientation < b.keypoint.orientation;
    };
    std::sort(detections.begin(), detections.end(), strongest_first);
    const std::size_t cap =
        keypoint_cap_from_limits(keypoint_limit, keypoint_limit_per_mpx, width, height);
    const KeypointGrid grid = keypoint_grid(width, height);
    KeypointSelectionCoverage measured;
    if (coverage != nullptr || detections.size() > cap) {
        measured = selection_coverage(detections, cap, width, height, grid);
    }
    if (detections.size() > cap) {
        const std::size_t grid_cells =
            static_cast<std::size_t>(grid.cells_x) * static_cast<std::size_t>(grid.cells_y);
        const bool sparse_cap =
            cap < grid_cells * kMinSparseKeypointsPerGridCell;
        if (sparse_cap && measured.measured &&
            measured.coverage < kSelectionCoverageThreshold) {
            // The cap is the binding constraint: the global strongest-first
            // selection keeps only a small share of the detector's output and
            // spreads it thin over the grid, which clusters the budget on the
            // few high-contrast structures (fences, roofs, edges) and leaves
            // large parts of the frame with no keypoints at all. Take the
            // detections round-robin over the grid instead, so the budget
            // covers the whole frame; within each cell the strongest come
            // first. The result is re-sorted strongest-first so the stored
            // order stays independent of the grid.
            measured.culled = true;
            std::vector<std::vector<Detection>> cells(static_cast<std::size_t>(grid.cells_x) *
                                                      static_cast<std::size_t>(grid.cells_y));
            for (const Detection& d : detections) {
                cells[keypoint_grid_cell(d.keypoint.x, d.keypoint.y, width, height, grid)]
                    .push_back(d);
            }
            std::vector<std::size_t> cursor(cells.size(), 0);
            std::vector<Detection> kept;
            kept.reserve(cap);
            while (kept.size() < cap) {
                bool any = false;
                for (std::size_t c = 0; c < cells.size() && kept.size() < cap; ++c) {
                    if (cursor[c] < cells[c].size()) {
                        kept.push_back(cells[c][cursor[c]++]);
                        any = true;
                    }
                }
                if (!any) break;
            }
            std::sort(kept.begin(), kept.end(), strongest_first);
            detections = std::move(kept);
        } else {
            // The global selection already expresses the detector's output; keep
            // it byte-identical to the strongest-first cap.
            detections.resize(cap);
        }
    }
    if (coverage != nullptr) *coverage = measured;
    charge(&DetectionPhaseTimes::selection_ns);

    KeypointSet set;
    set.camera_id = frame.camera_id();
    MldbParams mldb_params;
    mldb_params.use_gpu = dog_params.use_gpu;  // same opt-in as the device scale space
    set.descriptors = compute_mldb(space, detections, mldb_params);
    set.keypoints.reserve(detections.size());
    for (const Detection& d : detections) set.keypoints.push_back(d.keypoint);
    charge(&DetectionPhaseTimes::describe_ns);
    if (phase_times != nullptr) phase_times->frames.fetch_add(1, std::memory_order_relaxed);
    return set;
}

void DetectFeaturesTask::apply(Document& document, Params& params, const Progress& progress) {
    if (params.get_string("descriptor_type") != "mldb") {
        throw ValueError("descriptor_type '" + params.get_string("descriptor_type") +
                         "' is not supported (only 'mldb')");
    }
    // Validate limits before spending time on images.
    keypoint_cap_from_limits(params.get_int("keypoint_limit"),
                             params.get_int("keypoint_limit_per_mpx"), 1, 1);
    if (!(params.get_float("fiducial_exclusion_mm") >= 0.0)) {
        throw ValueError("fiducial_exclusion_mm must be non-negative");
    }

    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("DetectFeatures needs an active chunk");
    }
    const auto& frames = chunk->frames();
    const auto total = static_cast<std::ptrdiff_t>(frames.size());
    std::vector<std::optional<KeypointSet>> results(frames.size());
    std::vector<std::string> errors(frames.size());
    std::vector<KeypointSelectionCoverage> coverages(frames.size());

    if (total == 0) {
        progress.update("detect", 1.0);
        return;
    }

    // progress.report / progress.cancelled are user callbacks (later: Python)
    // and may throw, and nothing may unwind out of an OpenMP region. So the
    // workers below touch no callback at all: they only fill `results` and
    // `errors`. Progress is reported between batches, on the calling thread.
    // A batch is one thread's worth of frames, so each batch keeps all cores
    // busy while a cancelled flag can be honoured at batch granularity. Fewer
    // threads run when that many images would not fit the memory budget.
    std::vector<const Frame*> frame_list;
    frame_list.reserve(frames.size());
    for (const auto& frame : frames) frame_list.push_back(frame.get());
    const int concurrency = detection_concurrency_for(frame_list);
    const std::ptrdiff_t batch_size = concurrency;

    progress.update("detect", 0.0);
    std::ptrdiff_t processed = 0;
    while (processed < total) {
        const std::ptrdiff_t batch_end = std::min(total, processed + batch_size);
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1) num_threads(concurrency)
#endif
        for (std::ptrdiff_t i = processed; i < batch_end; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            try {
                results[idx] = detect_keypoints_for_frame(
                    document, *chunk, *frames[idx],
                    params.get_int("keypoint_limit"),
                    params.get_int("keypoint_limit_per_mpx"),
                    params.get_float("fiducial_exclusion_mm"),
                    mask::matching_mask(*chunk, frames[idx]->camera_id(),
                                        params.get_bool("apply_masks")),
                    &coverages[idx]);
            } catch (const std::exception& e) {
                errors[idx] = "frame '" + frames[idx]->path() + "': " + e.what();
            }
        }
        processed = batch_end;
        progress.update("detect", static_cast<double>(processed) / static_cast<double>(total));
        if (progress.is_cancelled()) {
            throw CancelledError("DetectFeatures was cancelled");
        }
    }

    for (const std::string& error : errors) {
        if (!error.empty()) throw Error(error);
    }
    log_keypoint_selection_coverage("DetectFeatures", coverages);
    bool any_culled = false;
    for (const KeypointSelectionCoverage& c : coverages) any_culled = any_culled || c.culled;

    // Two frames linked to the same camera would collide below: either the
    // second silently overwrites the first, or the chunk ends up with two sets
    // for one camera. Fail before touching the chunk.
    std::set<std::int32_t> camera_ids;
    for (const auto& result : results) {
        if (!camera_ids.insert(result->camera_id).second) {
            throw Error("two frames are linked to camera " + std::to_string(result->camera_id));
        }
    }

    // Commit only after every image succeeded: a failed run leaves the chunk
    // exactly as it was.
    TiePoints& tie_points = chunk->tie_points();
    std::set<std::int32_t> replaced;
    for (auto& result : results) {
        if (KeypointSet* existing = tie_points.find_by_camera(result->camera_id)) {
            replaced.insert(result->camera_id);
            *existing = std::move(*result);
        } else {
            tie_points.keypoint_sets.push_back(std::move(*result));
        }
    }

    // Matches and tracks index into keypoint sets. A re-detected camera's old
    // indices are meaningless, so drop every pair touching it and rebuild the
    // tracks from the pairs that remain valid. (The MatchPhotos tie-point limit
    // is not re-applied here; re-running MatchPhotos restores it.)
    if (!replaced.empty()) {
        auto& matches = tie_points.matches;
        const auto stale = [&replaced](const PairMatches& pair) {
            return replaced.count(pair.camera_a) != 0 || replaced.count(pair.camera_b) != 0;
        };
        const auto before = matches.size();
        matches.erase(std::remove_if(matches.begin(), matches.end(), stale), matches.end());
        if (matches.size() != before || !tie_points.tracks.empty()) {
            tie_points.tracks = match::build_tracks(matches);
        }
    }
    chunk->meta().set("DetectFeatures/spatial_cull/active", any_culled ? "1" : "0");
    progress.update("detect", 1.0);
}

}  // namespace alphashape
