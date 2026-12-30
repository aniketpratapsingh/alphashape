#pragma once

// pose_outliers.hpp -- screen an aligned block for cameras whose pose is wrong,
// and repair or disable them.
//
// Structure-from-motion can register a camera with a grossly wrong pose in a
// small or weakly connected block: too few tracks tie it to the rest, and the
// solution it settles in is consistent with those few tracks but not with the
// scene. Its depth map then lands off the surface and pollutes the dense cloud.
//
// A camera is a pose outlier when
//   * the georeference screen flagged its reference as grossly inconsistent with
//     the fit (a large residual) AND the pose is not supported by the images
//     either: it reprojects above the bound, cannot be verified (too few tie
//     points), or re-resection finds a clearly better pose. A flagged camera
//     whose pose reprojects well is a bad tag, not a bad pose, and is left alone
//     whatever the options (PoseOutlierReport::consistent_references), or
//   * its reprojection error is far above the block's: the camera's median
//     reprojection error over its tie points exceeds
//     max(min_bound_px, median + k * 1.4826 * MAD) of the per-camera errors.
//     When more than a quarter of the scored cameras exceed it the block is bad
//     as a whole (a wrong lens, say) and no reprojection-based action is taken.
//
// For each outlier the step, in order:
//   1. (re_resect) re-resects the camera: every tie point it observes is
//      triangulated from the OTHER cameras only (so the outlier cannot drag the
//      points toward its own pose), a robust absolute-pose RANSAC finds a new
//      pose, and a pixel-space refinement polishes it on the inliers. The new
//      pose is kept only if, measured on those same points, its median error
//      is at most half the old one's and within the inlier threshold, and its
//      inlier count clearly exceeds the old one's.
//   2. (disable) otherwise disables the camera, so it is left out of depth maps,
//      the dense cloud, the mesh and the ortho. A disabled camera follows the
//      alignment convention: enabled = false and the identity pose.
//
// Tracks the camera observes are re-triangulated from the cameras that remain.
// A block without an outlier is not touched at all.

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "common/core/chunk.hpp"

namespace alphashape::sfm {

struct PoseOutlierOptions {
    bool re_resect = false;  ///< try to repair an outlier's pose
    bool disable = false;    ///< disable an outlier that was not repaired
    double inlier_px = 4.0;  ///< a tie point within this error counts as an inlier
    double mad_k = 5.0;      ///< MAD multiples above the median that mark an outlier
    double min_bound_px = 8.0;  ///< the reprojection bound never drops below this
    std::size_t min_observations = 12;  ///< tie points needed to score or re-resect a camera
    std::size_t min_scored = 8;         ///< scored cameras needed for the MAD bound
    /// When non-empty, only these cameras (by id) may be changed; every other
    /// camera keeps its pose bit for bit.
    std::vector<std::int32_t> only_cameras;
};

/// What was done to one camera.
struct PoseOutlierAction {
    enum class Kind : std::uint8_t {
        Resected,   ///< the pose was replaced
        Disabled,   ///< the camera was disabled
        Unchanged,  ///< flagged, but neither option applied
    };
    std::string label;
    Kind kind = Kind::Unchanged;
    std::string reason;  ///< why the camera was flagged
    /// Median reprojection error (px) of the old and the final pose; NaN when
    /// the camera had too few tie points to measure.
    double error_before_px = 0.0;
    double error_after_px = 0.0;
    std::size_t inliers_before = 0;
    std::size_t inliers_after = 0;
    double moved_m = 0.0;  ///< distance between the old and the new camera centre
};

struct PoseOutlierReport {
    std::vector<PoseOutlierAction> actions;
    /// Cameras flagged only by their reference (label, residual in metres) whose
    /// pose reprojects within the bound and was not improved by re-resection:
    /// left exactly as they were, and not listed in `actions`.
    std::vector<std::pair<std::string, double>> consistent_references;
    std::size_t cameras_scored = 0;
    double median_error_px = 0.0;  ///< median of the per-camera errors
    double bound_px = 0.0;         ///< the outlier bound that was applied
};

/// Screens the enabled cameras of `chunk` and applies `options` to each outlier.
/// `georef_rejected` is GeoreferenceReport::rejected_cameras (label, residual m).
/// Does nothing when neither re_resect nor disable is set. Deterministic.
PoseOutlierReport fix_pose_outliers(
    Chunk& chunk, const std::vector<std::pair<std::string, double>>& georef_rejected,
    const PoseOutlierOptions& options);

}  // namespace alphashape::sfm
