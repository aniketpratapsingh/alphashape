#pragma once

// fundamental.hpp -- uncalibrated two-view verification from a fundamental matrix.
//
// Clean-room implementation from Hartley & Zisserman, "Multiple View Geometry in
// Computer Vision", 2nd ed., Ch. 11 (the normalized eight-point algorithm and
// isotropic Hartley normalization) and Fischler & Bolles (RANSAC, CACM 1981).
//
// Why a fundamental matrix beside the essential matrix: the pair check in
// MatchPhotos asks only whether correspondences are geometrically consistent,
// and a camera whose focal length is a rough prior (no EXIF focal, no XMP
// calibration) makes an essential-matrix residual grow with the relative
// rotation of the pair. A fundamental matrix absorbs any wrong intrinsic
// matrix exactly, so it verifies the pair regardless of calibration error.

#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

namespace alphashape::sfm {

struct FundamentalOptions {
    /// Symmetric epipolar distance in pixels (max of the point-to-epipolar-line
    /// distances of the two views).
    double threshold_px = 2.0;
    double confidence = 0.999;
    int max_iterations = 10000;
    int min_iterations = 50;
    /// When true the input is assumed ordered best-first (MatchPhotos orders the
    /// correspondences by descriptor distance) and the sampler starts on short
    /// prefixes and grows to the full set, so a high-precision prefix is found
    /// quickly (progressive sampling in the spirit of Chum & Matas, CVPR 2005).
    bool progressive = false;
    std::uint64_t seed = 0x5eed;
};

struct FundamentalResult {
    bool success = false;
    Eigen::Matrix3d F = Eigen::Matrix3d::Zero();
    std::vector<std::uint8_t> inliers;  ///< size == input, 1 = inlier
    std::size_t inlier_count = 0;
    int iterations = 0;
};

/// RANSAC over the normalized eight-point solver. F satisfies p2^T F p1 = 0;
/// the residual is the symmetric pixel distance to the epipolar lines.
/// Deterministic for a given seed.
FundamentalResult estimate_fundamental_ransac(const std::vector<Eigen::Vector2d>& p1,
                                              const std::vector<Eigen::Vector2d>& p2,
                                              const FundamentalOptions& options);

/// Symmetric pixel epipolar distance of one correspondence to F.
double fundamental_error_px(const Eigen::Matrix3d& F, const Eigen::Vector2d& p1,
                            const Eigen::Vector2d& p2);

}  // namespace alphashape::sfm
