#pragma once

// sfm_eval.hpp -- compare an estimated camera block against a benchmark's
// reference cameras (COLMAP format).
//
// Procedure: cameras are paired by image stem; a robust similarity is fitted on
// the paired camera centres (ours -> reference); the reference 3-D points are
// mapped into our frame and projected through our aligned cameras to give the
// per-observation reprojection error against the reference 2-D measurements.
// A reference image counts as registered when we have a pose for it, its centre
// lies within `centre_tolerance` x scene extent of the reference and its median
// reprojection error is within `reproj_tolerance_px`.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "colmap_io.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::eval {

/// One camera of the estimate under evaluation.
struct EvalCamera {
    std::string name;  ///< file name or label; matched by stem
    bool registered = false;
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();  ///< world -> camera
    Calibration calibration;  ///< intrinsics at `calibration.width` x `.height`
};

struct SfmEvalOptions {
    double centre_tolerance = 0.1;       ///< x scene extent, registration test
    double reproj_tolerance_px = 5.0;    ///< registration test, median per camera
    double ransac_threshold = 0.02;      ///< x scene extent, alignment inlier
    std::uint64_t seed = 0x5eed;
};

struct CameraEval {
    std::string name;
    bool matched = false;     ///< we have a registered camera for this image
    bool registered = false;  ///< passes both registration tests
    double centre_error = 0.0;
    double rotation_error_deg = 0.0;
    double median_reproj_px = 0.0;  ///< 0 when the image has no usable points
    std::size_t reproj_count = 0;
};

struct SfmEvalResult {
    bool aligned = false;
    std::string note;  ///< why alignment failed, when it did
    std::size_t reference_images = 0;
    std::size_t matched_images = 0;
    std::size_t registered_images = 0;
    double registration_recall = 0.0;  ///< registered / reference_images
    double scene_extent = 0.0;         ///< bbox diagonal of reference centres
    double scale = 1.0;                ///< fitted similarity scale (ours -> ref)
    double centre_error_rms = 0.0;
    double centre_error_median = 0.0;
    double centre_error_relative = 0.0;  ///< rms / scene_extent
    double rotation_error_median_deg = 0.0;
    double rotation_error_mean_deg = 0.0;
    double median_reproj_px = 0.0;  ///< over every observation of matched cameras
    std::size_t reproj_observations = 0;
    std::vector<CameraEval> cameras;
};

/// Image name without directory and extension.
std::string image_stem(const std::string& name);

SfmEvalResult evaluate_sfm(const std::vector<EvalCamera>& ours, const ColmapModel& reference,
                           const SfmEvalOptions& options = {});

std::string format_text(const SfmEvalResult& result);
std::string format_json(const SfmEvalResult& result);

}  // namespace alphashape::eval
