#pragma once

// Guided matching: use the triangulated tie points of an existing alignment to
// find more matches. Every tie point is projected into each aligned camera that
// does not yet observe it; the descriptor of one of its observations is then
// looked for among the keypoints inside a small window around the projection
// (nearest descriptor, ratio test against the second nearest in the window).
// Where the window holds no acceptable keypoint, a local detection restricted
// to the window supplies candidates and the best one is matched against the
// reference descriptor alone. Every new match is finally checked in 3-D
// (match/ransac_3d.hpp): it must triangulate from the two poses to a point that
// reprojects into both images, so a bad model cannot reinforce itself.
//
// Method: guided matching phase of Schoenberger & Frahm, "Structure-from-Motion
// Revisited", CVPR 2016.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <vector>

#include "common/algorithm/match/ransac_3d.hpp"
#include "common/core/types.hpp"
#include "common/tasks/task.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape {
class Chunk;
class Document;
}  // namespace alphashape

namespace alphashape::match {

struct GuidedOptions {
    /// Acceptance radius around the projection of the tie point, in pixels.
    double window_px = 16.0;
    /// Only tie points with at least this many observations (and a triangulated
    /// position) guide matching.
    int min_track_len = 3;
    /// Detect new keypoints where a window has no acceptable one.
    bool refill = true;
    /// A detected candidate closer than this to an existing keypoint is a
    /// duplicate and is ignored.
    double refill_min_distance_px = 8.0;
    /// Reference views per target camera: the nearest aligned cameras whose
    /// observation of the tie point may be used as the descriptor reference.
    int neighbors = 8;
    /// Ratio test inside the window (best < ratio * second best).
    float ratio = 0.8F;
    /// Largest accepted Hamming distance (of 504 bits), also applied when the
    /// window holds a single keypoint or a refilled candidate.
    int max_descriptor_distance = 160;
    /// 3-D consistency of each new match; only the per-match flag is used.
    Ransac3dOptions verify;
};

struct GuidedResult {
    std::size_t proposed = 0;            ///< (tie point, camera) projections tried
    std::size_t accepted_local = 0;      ///< matches to a keypoint that already existed
    std::size_t accepted_projected = 0;  ///< matches to a keypoint detected in the window
    std::size_t refilled = 0;            ///< keypoints added to the keypoint sets
};

/// An aligned camera: calibration and world-to-camera pose (X_cam = R X + t).
struct GuidedCamera {
    Calibration calibration;
    Transform pose = Transform::Identity();
};

/// Window in the detector's keypoint convention (top-left pixel centre = 0,0).
struct WindowRect {
    float x_min = 0.0F;
    float y_min = 0.0F;
    float x_max = 0.0F;
    float y_max = 0.0F;
};

struct WindowCandidate {
    Keypoint keypoint;
    Descriptor descriptor;
};

/// Detect and describe keypoints of one camera inside a window. Called only
/// where a window has no acceptable keypoint, camera by camera.
using WindowDetector =
    std::function<std::vector<WindowCandidate>(std::int32_t camera_id, const WindowRect& window)>;

/// Guided matching over in-memory data. `tracks` supply the triangulated points
/// and reference observations; new keypoints are appended to `keypoint_sets` and
/// new matches inserted into `matches` (kept sorted by camera pair, and by
/// index_a inside a pair). `detector` may be empty, which disables refill.
GuidedResult guided_match(const std::vector<Track>& tracks,
                          const std::map<std::int32_t, GuidedCamera>& cameras,
                          std::vector<KeypointSet>& keypoint_sets,
                          std::vector<PairMatches>& matches, const GuidedOptions& options,
                          const WindowDetector& detector, const Progress& progress);

/// Guided matching for a chunk: reads the aligned cameras and the triangulated
/// tracks from `chunk`, refills by detecting on the camera images, and works on
/// the caller's keypoint sets and matches (the chunk is not modified).
/// `apply_masks` drops refilled keypoints on masked-out pixels.
GuidedResult run_guided_matching(const Document& document, const Chunk& chunk,
                                 std::vector<KeypointSet>& keypoint_sets,
                                 std::vector<PairMatches>& matches, const GuidedOptions& options,
                                 bool apply_masks, const Progress& progress);

/// Number of aligned cameras and triangulated tracks guided matching could use.
struct GuidedAvailability {
    std::size_t aligned_cameras = 0;
    std::size_t triangulated_tracks = 0;
};
GuidedAvailability guided_availability(const Chunk& chunk);

}  // namespace alphashape::match
