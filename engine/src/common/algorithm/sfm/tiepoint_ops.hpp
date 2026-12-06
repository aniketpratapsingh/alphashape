#pragma once

// tiepoint_ops.hpp -- clean-up, thinning, filtering and quality criteria for the
// tie points (tracks) of a chunk.
//
// Every function here is a pure query over a `const Chunk&`: it decides which
// tracks to drop and says so with a per-track flag. The edit itself is staged by
// `plan_remove_tracks`, which returns one undoable command, so each user action
// (clean, thin, filter, gradual selection) is a single undo step. Nothing here
// runs unless a task or a script asks for it.
//
// Algorithms are standard ones: a median / MAD robust-sigma outlier rule (Huber
// 1981, Hampel 1974), a spatial hash for near-duplicate points, a per-camera
// quota ranked by track length and parallax (the same policy as
// match::limit_tracks), and the error-ellipsoid axis ratio of a triangulated
// point for the uncertainty criterion (Hartley & Zisserman, "Multiple View
// Geometry", ch. 12).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/commands/command.hpp"
#include "common/core/chunk.hpp"

namespace alphashape::sfm {

// --- Quality criteria (gradual selection) -----------------------------------

/// What a gradual-selection filter ranks tracks by. Larger is worse for every
/// criterion except ImageCount, where "above the threshold" is simply "seen by
/// more cameras".
enum class TiePointCriterion {
    ReprojectionError,          ///< worst reprojection error over the observations, pixels
    ReconstructionUncertainty,  ///< ratio of the longest to the shortest error-ellipsoid semi-axis
    ImageCount,                 ///< number of observations
    ProjectionAccuracy,         ///< mean keypoint scale of the observations, pixels
};

const char* tie_point_criterion_name(TiePointCriterion criterion);

/// Parses a criterion name, case-insensitively, with or without separators
/// ("ReprojectionError", "reprojection_error"). nullopt when unknown.
std::optional<TiePointCriterion> parse_tie_point_criterion(const std::string& text);

/// One value per track of the chunk, in track order. NaN means "no value": the
/// track has no triangulated point (all criteria but ImageCount) or none of its
/// observations resolves to an enabled camera with keypoints. An unbounded value
/// (a point behind a camera, a degenerate ray fan) is +infinity so that every
/// threshold selects it.
std::vector<double> tie_point_criterion_values(const Chunk& chunk, TiePointCriterion criterion);

/// Indices of the tracks whose value is strictly greater than `threshold`. A NaN
/// value is never selected.
std::vector<std::size_t> tracks_above_threshold(const std::vector<double>& values,
                                                double threshold);

// --- Clean-up -----------------------------------------------------------------

struct CleanTiePointsOptions {
    double max_reprojection_px = 4.0;   ///< drop a track whose worst error exceeds this (<= 0: off)
    int min_track_length = 2;           ///< drop tracks seen by fewer cameras
    int max_track_length = 0;           ///< drop tracks seen by more cameras (0 = no cap)
    bool remove_duplicates = true;      ///< collapse points closer than the duplicate distance
    double duplicate_distance_m = 0.0;  ///< world metres; 0 = auto (a tenth of the median point spacing)
    bool remove_outliers = true;        ///< robust-sigma rule on the reprojection errors
    double outlier_mad = 4.0;           ///< robust sigmas above the median error
};

/// Number of tracks removed per category. A track is counted once, in the first
/// category (in this order) that removes it.
struct CleanTiePointsReport {
    std::size_t total = 0;
    std::size_t removed_length = 0;
    std::size_t removed_reprojection = 0;
    std::size_t removed_outliers = 0;
    std::size_t removed_duplicates = 0;
    std::size_t kept = 0;
    double duplicate_distance = 0.0;  ///< chunk-local distance actually used (0 = rule not run)
};

/// Flag (true = remove) per track. Throws ValueError for a non-finite or
/// out-of-range option.
std::vector<bool> select_tracks_to_clean(const Chunk& chunk, const CleanTiePointsOptions& options,
                                         CleanTiePointsReport* report = nullptr);

// --- Thinning -------------------------------------------------------------------

struct ThinTiePointsOptions {
    std::size_t max_points_per_camera = 500;
    int min_track_length = 3;  ///< tracks seen by fewer cameras are never kept
};

/// Flag (true = remove) per track. Each camera ranks the tracks it observes by
/// length (longer first), then by the widest angle between the viewing rays of
/// the point (wider first), then by index, and selects its top
/// `max_points_per_camera`; a track survives when any camera selects it.
/// `max_points_per_camera` of 0 keeps every track that meets the length floor.
std::vector<bool> select_tracks_to_thin(const Chunk& chunk, const ThinTiePointsOptions& options);

// --- Filtering ------------------------------------------------------------------

/// Tracks that do not satisfy EVERY enabled rule are removed.
struct FilterTiePointsOptions {
    bool by_images = false;  ///< keep tracks observed by at least one of `images`
    std::vector<std::int32_t> images;
    bool by_group = false;  ///< keep tracks observed by at least one of `group_cameras`
    std::vector<std::int32_t> group_cameras;
    bool by_selection = false;  ///< keep tracks observed by at least one selected camera
    int count_min = 0;          ///< keep tracks with at least this many observations (0 = off)
    int count_max = 0;          ///< keep tracks with at most this many observations (0 = off)
};

/// Flag (true = remove) per track.
std::vector<bool> select_tracks_to_filter(const Chunk& chunk,
                                          const FilterTiePointsOptions& options);

// --- Applying -------------------------------------------------------------------

/// Number of set flags.
std::size_t count_flags(const std::vector<bool>& flags);

/// One undoable command that deletes the flagged tracks of `chunk` and records
/// `meta` (key, value pairs) in the chunk's meta. Null when no track is flagged.
/// Keypoints and pair matches are untouched. Throws ValueError when `remove` does
/// not have one entry per track.
std::unique_ptr<AbstractCommand> plan_remove_tracks(
    const Chunk& chunk, const std::vector<bool>& remove,
    const std::vector<std::pair<std::string, std::string>>& meta, const std::string& label);

}  // namespace alphashape::sfm
