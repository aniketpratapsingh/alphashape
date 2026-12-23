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

/// The pixel epipolar threshold for verifying a pair on a sensor whose focal is
/// only a guess: 0.004 rad times the focal. `far_pair` marks a pair whose
/// cameras are far apart relative to the flight spacing (unlikely to overlap):
/// its threshold is capped at 4 px, because the fundamental matrix absorbs the
/// focal and the residual does not grow with it, while the uncapped angular
/// threshold reached 14 px on an 18 MP frame and admitted false long-baseline
/// pairs. Local pairs keep the angular threshold.
double estimated_lens_epipolar_threshold_px(double focal_px, bool far_pair = false);

class MatchPhotosTask : public AbstractTask {
public:
    std::string name() const override { return "MatchPhotos"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
