#include "common/algorithm/feature/detect_features_task.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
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

std::size_t keypoint_grid_cell(const Detection& detection, int width, int height,
                               const KeypointGrid& grid) {
    const int cx = std::clamp(
        static_cast<int>(static_cast<double>(detection.keypoint.x) * grid.cells_x /
                         static_cast<double>(width)),
        0, grid.cells_x - 1);
    const int cy = std::clamp(
        static_cast<int>(static_cast<double>(detection.keypoint.y) * grid.cells_y /
                         static_cast<double>(height)),
        0, grid.cells_y - 1);
    return static_cast<std::size_t>(cy) * static_cast<std::size_t>(grid.cells_x) +
           static_cast<std::size_t>(cx);
}

/// Per-cell counts of the first `selected` detections of the strongest-first
/// list, on the shared grid.
std::vector<std::size_t> keypoint_cell_counts(const std::vector<Detection>& detections,
                                              std::size_t selected, int width, int height,
                                              const KeypointGrid& grid) {
    std::vector<std::size_t> counts(static_cast<std::size_t>(grid.cells_x) *
                                        static_cast<std::size_t>(grid.cells_y),
                                    0);
    const std::size_t taken = std::min(selected, detections.size());
    for (std::size_t i = 0; i < taken; ++i) {
        ++counts[keypoint_grid_cell(detections[i], width, height, grid)];
    }
    return counts;
}

/// Coverage statistics of the global strongest-first selection of `cap`
/// keypoints over the frame. `detections` is already sorted strongest-first.
KeypointSelectionCoverage selection_coverage(const std::vector<Detection>& detections,
                                             std::size_t cap, int width, int height,
                                             const KeypointGrid& grid) {
    KeypointSelectionCoverage coverage;
    coverage.detections = detections.size();
    coverage.selected = std::min(cap, detections.size());
    if (coverage.selected == 0) return coverage;
    coverage.measured = true;
    const std::vector<std::size_t> counts =
        keypoint_cell_counts(detections, coverage.selected, width, height, grid);
    coverage.cells = counts.size();
    std::size_t occupied1 = 0, occupied2 = 0, occupied4 = 0, occupied8 = 0, max_count = 0;
    double entropy = 0.0;
    const double total = static_cast<double>(coverage.selected);
    for (const std::size_t count : counts) {
        if (count == 0) continue;
        if (count >= 1) ++occupied1;
        if (count >= 2) ++occupied2;
        if (count >= 4) ++occupied4;
        if (count >= 8) ++occupied8;
        max_count = std::max(max_count, count);
        const double p = static_cast<double>(count) / total;
        entropy -= p * std::log(p);
    }
    const double cells = static_cast<double>(coverage.cells);
    coverage.occupied1 = static_cast<double>(occupied1) / cells;
    coverage.occupied2 = static_cast<double>(occupied2) / cells;
    coverage.occupied4 = static_cast<double>(occupied4) / cells;
    coverage.occupied8 = static_cast<double>(occupied8) / cells;
    coverage.entropy = coverage.cells > 1 ? entropy / std::log(cells) : 0.0;
    coverage.max_share = static_cast<double>(max_count) / total;
    coverage.max_response = detections.front().response;
    coverage.cap_response = detections[coverage.selected - 1].response;
    // The same spread over every detection, before the cap, for reference.
    const std::vector<std::size_t> all_counts =
        keypoint_cell_counts(detections, detections.size(), width, height, grid);
    std::size_t all_occupied = 0, all_max = 0;
    double all_entropy = 0.0;
    const double all_total = static_cast<double>(detections.size());
    for (const std::size_t count : all_counts) {
        if (count == 0) continue;
        ++all_occupied;
        all_max = std::max(all_max, count);
        const double p = static_cast<double>(count) / all_total;
        all_entropy -= p * std::log(p);
    }
    coverage.all_occupied1 = static_cast<double>(all_occupied) / cells;
    coverage.all_max_share = static_cast<double>(all_max) / all_total;
    coverage.all_entropy = coverage.cells > 1 ? all_entropy / std::log(cells) : 0.0;
    return coverage;
}

}  // namespace

void log_keypoint_coverage_summary(const char* task,
                                   const std::vector<KeypointSelectionCoverage>& coverage) {
    if (!Log::enabled(LogLevel::Info)) return;
    std::vector<double> occupied1, occupied2, occupied4, occupied8, entropy, max_share;
    for (const KeypointSelectionCoverage& c : coverage) {
        if (!c.measured) continue;
        occupied1.push_back(c.occupied1);
        occupied2.push_back(c.occupied2);
        occupied4.push_back(c.occupied4);
        occupied8.push_back(c.occupied8);
        entropy.push_back(c.entropy);
        max_share.push_back(c.max_share);
    }
    if (occupied1.empty()) return;
    // min/median/max of a set of values, as a scalar triple.
    const auto triple = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        std::ostringstream out;
        out.precision(4);
        out << values.front() << "/" << values[values.size() / 2] << "/" << values.back();
        return out.str();
    };
    log(LogLevel::Info)
        << task << ": keypoint selection coverage over " << occupied1.size()
        << " image(s), min/median/max: cells with >=1 selected " << triple(occupied1)
        << ", >=2 " << triple(occupied2) << ", >=4 " << triple(occupied4) << ", >=8 "
        << triple(occupied8) << "; normalised entropy " << triple(entropy)
        << "; max cell share " << triple(max_share);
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
                                       KeypointSelectionCoverage* coverage) {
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
    // a scanned film (WP-13.18b), so detection always sees pipeline pixels.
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
    // The device scale space is opt-in (see DogParams::use_gpu).
    DogParams dog_params;
    dog_params.use_gpu = platform::get_env("ALPHASHAPE_GPU_DOG") == "1";
    const DogDetector detector(dog_params);
    const ScaleSpace space = detector.build_scale_space(luminance);
    luminance = FloatImage();
    std::vector<Detection> detections = detector.detect(space);

    // Fiducial marks are at the same film position in every frame and would
    // form zero-parallax matches. A general border/mask belongs to the masks
    // milestone; this only covers the film frame's own geometry.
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
    if (coverage != nullptr) {
        *coverage = selection_coverage(detections, cap, width, height, grid);
    }
    // Measurement build: the spatial cull is disabled, so the global selection
    // is what every image uses; only the coverage statistic above is recorded.
    if (detections.size() > cap) detections.resize(cap);

    KeypointSet set;
    set.camera_id = frame.camera_id();
    MldbParams mldb_params;
    mldb_params.use_gpu = dog_params.use_gpu;  // same opt-in as the device scale space
    set.descriptors = compute_mldb(space, detections, mldb_params);
    set.keypoints.reserve(detections.size());
    for (const Detection& d : detections) set.keypoints.push_back(d.keypoint);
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

    // Measurement build: per-image values so the whole distribution is visible,
    // plus the required per-run min/median/max summary.
    if (Log::enabled(LogLevel::Info)) {
        for (std::size_t i = 0; i < coverages.size(); ++i) {
            const KeypointSelectionCoverage& c = coverages[i];
            if (!c.measured) continue;
            log(LogLevel::Info) << std::setprecision(6) << "KeypointCoverage DetectFeatures "
                                << frames[i]->camera_id() << " occupied1 " << c.occupied1
                                << " occupied2 " << c.occupied2 << " occupied4 " << c.occupied4
                                << " occupied8 " << c.occupied8 << " entropy " << c.entropy
                                << " maxshare " << c.max_share << " selected " << c.selected
                                << " cells " << c.cells << " total " << c.detections
                                << " allocc1 " << c.all_occupied1 << " allentropy "
                                << c.all_entropy << " allmaxshare " << c.all_max_share
                                << " capresp " << c.cap_response << " maxresp "
                                << c.max_response;
        }
    }
    log_keypoint_coverage_summary("DetectFeatures", coverages);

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
    progress.update("detect", 1.0);
}

}  // namespace alphashape
