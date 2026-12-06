#pragma once

// Camera-pair preselection: deciding which image pairs are worth matching at
// all. Three strategies:
//
//   * exhaustive_pairs   - every unordered pair (small projects)
//   * sequential_pairs   - each image with the next `window` in capture order
//   * reference_pairs    - GPS proximity (each image with its nearest neighbours)
//
// plus generic_pairs, a cheap low-resolution prematch used when no reference
// data exists.
//
// The GenericOptions defaults are OUR engineering choices: a coarse prematch over each image's largest-scale
// keypoints, keeping each image's strongest partners. They are documented as
// ours deliberately (see the spec).

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "common/core/types.hpp"

namespace alphashape::match {

/// An unordered camera pair, normalised so a < b.
struct CameraPair {
    std::int32_t a = -1;
    std::int32_t b = -1;

    bool operator==(const CameraPair&) const = default;
};

/// Every unordered pair, sorted lexicographically.
std::vector<CameraPair> exhaustive_pairs(const std::vector<std::int32_t>& camera_ids);

/// Each camera paired with the next `window` cameras in the given order.
std::vector<CameraPair> sequential_pairs(const std::vector<std::int32_t>& camera_ids, int window);

/// GPS neighbours. `locations` = (camera_id, (lon_deg, lat_deg, alt_m)); alt may
/// be NaN. Positions are converted to local metres around the centroid with a
/// local tangent-plane approximation (equirectangular with cos(lat0) and the
/// WGS84 mean radius); if either altitude is NaN the horizontal distance only is
/// used. Each camera is paired with its `neighbors` nearest; the result is the
/// symmetric union, sorted and de-duplicated. Cameras listed in `unreferenced`
/// (no GPS) are paired with EVERY camera, as the safe fallback.
std::vector<CameraPair> reference_pairs(
    const std::vector<std::pair<std::int32_t, Eigen::Vector3d>>& locations,
    const std::vector<std::int32_t>& unreferenced, int neighbors);

/// Above this many cameras, `unfiltered_pairs` logs a warning (the pair count
/// grows quadratically). Ours.
constexpr std::size_t kExhaustiveWarnCameras = 200;

/// Used as the capture distance when it is not given and no positions exist to
/// derive one from (see `auto_capture_distance`). Ours, in metres.
constexpr double kDefaultCaptureDistanceM = 100.0;

/// Preselection disabled (neither generic nor reference): every unordered pair,
/// i.e. `exhaustive_pairs`, but logs a warning when there are more than
/// `kExhaustiveWarnCameras` cameras.
std::vector<CameraPair> unfiltered_pairs(const std::vector<std::int32_t>& camera_ids);

/// Pairs present in both sorted, de-duplicated lists (the result is sorted).
/// Used when generic and reference preselection are both enabled.
std::vector<CameraPair> intersect_pairs(const std::vector<CameraPair>& x,
                                        const std::vector<CameraPair>& y);

/// A camera with a position in a local metric frame. `view_direction` is the
/// world-space viewing direction; a zero vector means "unknown" and disables the
/// view-angle test for any pair involving this camera. A NaN z means "altitude
/// unknown" and makes every distance involving the camera horizontal only.
struct PlacedCamera {
    std::int32_t id = -1;
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Vector3d view_direction = Eigen::Vector3d::Zero();
};

/// Reference preselection parameters. Defaults reproduce the plain
/// nearest-neighbour behaviour (no cone).
///
/// A pair (i, j) is a cone candidate when, with C the capture distance,
///     distance(i, j) <= C * cone_factor
/// and the angle between the two viewing directions is <= max_view_angle_deg.
/// Each camera then keeps its `neighbors` nearest cone candidates. A
/// `cone_factor` <= 0 disables the distance test; a `max_view_angle_deg` of 0
/// disables the angle test.
struct ReferenceOptions {
    int neighbors = 20;               ///< ours: nearest candidates kept per camera (>= 1)
    double capture_distance_m = 0.0;  ///< 0 = auto (see auto_capture_distance)
    double cone_factor = 0.0;         ///< 0 = no distance cone; 3.0 is a sensible value
    double max_view_angle_deg = 0.0;  ///< 0 = no angle test; 60 is a sensible value
};

/// Characteristic camera spacing: the median, over cameras, of the distance to
/// the nearest other camera (horizontal only where an altitude is NaN). Needs at
/// least two positions; otherwise, or when the median is zero / not finite,
/// returns `kDefaultCaptureDistanceM`.
double auto_capture_distance(const std::vector<PlacedCamera>& cameras);

/// Position-based neighbours over cameras already in a metric frame (for
/// example the aligned camera centres, which gives "estimated" preselection).
/// Cameras in `unplaced` are paired with every camera, as in the GPS overload.
/// A positive `capture_distance_m` is in the units of `position`.
std::vector<CameraPair> reference_pairs(const std::vector<PlacedCamera>& cameras,
                                        const std::vector<std::int32_t>& unplaced,
                                        const ReferenceOptions& options);

/// GPS overload with a cone. `locations` as for the plain overload; no viewing
/// directions are available, so only the distance cone applies.
std::vector<CameraPair> reference_pairs(
    const std::vector<std::pair<std::int32_t, Eigen::Vector3d>>& locations,
    const std::vector<std::int32_t>& unreferenced, const ReferenceOptions& options);

/// Camera centre in the world frame for a world->camera pose.
Eigen::Vector3d camera_center(const Transform& pose);
/// World-space viewing direction (the camera +z axis) for a world->camera pose.
Eigen::Vector3d camera_view_direction(const Transform& pose);

/// Generic preselection parameters. OURS: per image, `prematch_keypoints`
/// largest-scale keypoints are the coarse feature set; each image keeps its top
/// `pairs_per_image` partners by prematch score; pairs scoring below `min_score`
/// are dropped.
struct GenericOptions {
    int prematch_keypoints = 1000;  ///< ours: per image, keypoints with largest scale (coarse features)
    int pairs_per_image = 30;       ///< ours: keep each image's top-N partners by prematch score
    int min_score = 5;              ///< ours: pairs scoring below this are dropped
    /// Coarse-set selection. -1 (default) = legacy: the `prematch_keypoints`
    /// largest-scale keypoints. 0 = every keypoint, 1 = the largest-scale third,
    /// 2 = the largest-scale sixth; for levels >= 0 `prematch_keypoints` is
    /// ignored.
    int level = -1;
    /// After the level is applied, use only the first 1/`reduce` of the
    /// remaining (largest-scale first) keypoints. 1 (default) = no reduction.
    int reduce = 1;
};

/// Number of keypoints of an image with `keypoint_count` keypoints that the
/// prematch uses under `options`. Throws ValueError for an invalid level
/// (> 2 or < -1) or reduce (< 1).
std::size_t coarse_keypoint_count(std::size_t keypoint_count, const GenericOptions& options);

/// Generic preselection: cheap low-resolution prematch. For each candidate pair,
/// match only the `prematch_keypoints` largest-scale keypoints of each image
/// (match_descriptors, default options) and score the pair by match count. Each
/// image keeps its top `pairs_per_image` partners. The result is the union over
/// images, a subset of `candidates`. Keypoint sets are looked up by camera id; a
/// camera with no keypoint set contributes no pairs.
std::vector<CameraPair> generic_pairs(const std::vector<KeypointSet>& keypoint_sets,
                                      const std::vector<CameraPair>& candidates,
                                      const GenericOptions& options);

}  // namespace alphashape::match
