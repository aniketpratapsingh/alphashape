#pragma once

// MatchPhotos: the second real pipeline stage: detect -> preselect -> match ->
// build tracks. Its parameter names mirror Metashape's public Python API so
// scripts read the same.
//
// The algorithm composes the pieces already built and reviewed:
//   * detect_keypoints_for_frame (feature/detect_features_task.hpp) — the same
//     detection DetectFeatures runs, applied only where a camera has none yet;
//   * preselection (match/preselection.hpp) — exhaustive / sequential /
//     reference / generic candidate pairs;
//   * match_descriptors (match/hamming_matcher.hpp) — 2-NN Hamming + ratio;
//   * estimate_essential_ransac (sfm/essential.hpp) — geometric verification;
//   * build_tracks / limit_tracks (match/tracks.hpp) — tie points.
//
// Matching needs no pixel geometry beyond the calibration: a keypoint becomes a
// bearing through Calibration::unproject(keypoint_to_pixel(kp)). The +0.5 in
// keypoint_to_pixel is the whole pixel-convention question, settled empirically
// in tests/test_detector.cpp.

#include "common/tasks/task.hpp"

namespace alphashape {

/// Epipolar inlier threshold in pixels for the fundamental-matrix check on an
/// estimated-lens pair: 0.0040 times the frame's longer side (19.6 px on a
/// 4896 px frame). The threshold is a pixel value that scales with image size,
/// not with the focal estimate: a corrected prior (5875 -> 3531 px) must not
/// silently shrink the tolerance. The fraction was chosen from full-block and
/// strip measurements recorded beside the constant in match_photos_task.cpp.
double estimated_lens_epipolar_threshold_px(int width, int height);

/// The tight pixel epipolar threshold used to re-verify estimated-lens pairs in
/// a sparse block: the estimated-lens threshold capped at 4 px. A dense block
/// keeps estimated_lens_epipolar_threshold_px; the sparse switch exists because
/// a sparse strip cannot tolerate the weak pairs the looser dense threshold
/// admits (measured: the 524-photo block registers 507/524 at the shipped
/// threshold versus 490/524 at the 4 px cap, while the 60-photo strip registers
/// 45/60 with the cap versus a much smaller count at the loose threshold).
double sparse_estimated_lens_epipolar_threshold_px(int width, int height);

class MatchPhotosTask : public AbstractTask {
public:
    std::string name() const override { return "MatchPhotos"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
