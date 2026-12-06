#pragma once

// Three-dimensional consistency check for a verified pair of cameras.
//
// The epipolar RANSAC in MatchPhotos only asks that a match lies near its
// epipolar line, which a wrong match along the line satisfies. Once two cameras
// have registered poses a stronger test exists: triangulate the match from the
// two poses and ask the point to reproject into BOTH images. This module
// applies that test to one pair. Poses come from an earlier alignment, so the
// test is deterministic: no sampling is involved and the result of a pair never
// depends on thread scheduling.
//
// Triangulation is the mid-point of the two viewing rays (Hartley & Zisserman,
// "Multiple View Geometry", ch. 12).

#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/core/types.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::match {

struct Ransac3dOptions {
    /// A match is consistent when its triangulated point reprojects within this
    /// many pixels of the observed keypoint in both images.
    double reprojection_px = 4.0;
    /// The pair is kept when at least this fraction of its matches is consistent...
    double min_support = 0.6;
    /// ...and at least this many matches are consistent.
    std::size_t min_inliers = 30;
};

/// One camera of the pair: its calibration and its world-to-camera pose (the
/// same convention as Camera::pose: X_cam = R * X_world + t).
struct PairView {
    const Calibration* calibration = nullptr;
    Transform pose = Transform::Identity();
    const KeypointSet* keypoints = nullptr;
};

struct Ransac3dResult {
    /// True when the pair passes both thresholds.
    bool keep = false;
    /// Per input match: 1 when it is reprojection-consistent.
    std::vector<std::uint8_t> consistent;
    std::size_t inliers = 0;
    /// inliers / matches (0 for an empty pair).
    double support = 0.0;
};

/// Test the matches of one pair (index_a refers to `view_a.keypoints`, index_b to
/// `view_b.keypoints`). Matches that cannot be triangulated (near-parallel rays,
/// a point behind a camera, an unprojectable point) count as inconsistent.
Ransac3dResult verify_pair_3d(const std::vector<KeypointMatch>& matches, const PairView& view_a,
                              const PairView& view_b, const Ransac3dOptions& options);

}  // namespace alphashape::match
