#pragma once

// Per-image radiometric levelling: a gain and an offset per view and channel.
//
// Photographs of one surface differ in exposure and white balance, so the same
// surface point reads differently in two views. Given samples of the same point
// seen by two views, the relation between the two readings is close to affine
// (y = g x + o). The estimate is built in two steps:
//
//   1. Per view pair, a RANSAC line fit (Fischler and Bolles, 1981) over the
//      pair's samples picks the readings that agree on one affine relation and
//      drops the rest (moving objects, specular highlights, mis-registered
//      pixels). The inlier band is `tolerance` relative to the 0..255 range.
//   2. A global linear least-squares solve finds one (gain, offset) per view such
//      that g_a x_a + o_a == g_b x_b + o_b over all inlier samples. A weak prior
//      toward (1, 0) fixes the gauge; the result is rescaled so the mean gain of
//      the observed views is 1, which keeps the overall brightness.
//
// Everything is deterministic: the sampler is seeded and uses the portable
// random helpers, and the solves are fixed-order Eigen factorisations.

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace alphashape::texturing {

/// One reading of the same surface point in two views, one channel, 0..255.
struct RadiometrySample {
    std::int32_t a = 0;  ///< first view index
    std::int32_t b = 0;  ///< second view index
    float ca = 0.0F;     ///< value read in view a
    float cb = 0.0F;     ///< value read in view b
};

/// Corrected value = gain * value + offset, with offset in 0..255 units.
struct AffineLevel {
    double gain = 1.0;
    double offset = 0.0;
};

struct RadiometryOptions {
    /// Inlier band of the pair fit, as a fraction of the 0..255 range (the band
    /// half-width is tolerance / 2 of the range).
    double tolerance = 0.1;
    /// RANSAC hypotheses per view pair.
    int iterations = 200;
    /// Pairs with fewer inlier samples than this are ignored.
    int min_pair_samples = 12;
    /// Pairs with more samples than this are thinned by a fixed stride first.
    int max_pair_samples = 2000;
    std::uint32_t seed = 1;
};

/// Result of the robust line fit y = gain * x + offset (both on the 0..1 scale).
struct LineFit {
    bool valid = false;
    double gain = 1.0;
    double offset = 0.0;
    std::vector<std::uint8_t> inlier;  ///< parallel to the input points
    std::size_t inlier_count = 0;
};

/// RANSAC line fit over (x, y) points on the 0..1 scale. The inlier band
/// half-width is `half_band` (same scale). Invalid when no hypothesis with a
/// plausible slope (0.25..4) gathers at least `min_inliers` points.
LineFit fit_affine_ransac(const std::vector<std::pair<double, double>>& points,
                          double half_band, int iterations, std::size_t min_inliers,
                          std::uint32_t seed);

/// Solve one channel's levels for `view_count` views from pairwise samples.
/// Views that appear in no usable pair keep the identity level.
std::vector<AffineLevel> solve_radiometry(std::size_t view_count,
                                          const std::vector<RadiometrySample>& samples,
                                          const RadiometryOptions& options);

}  // namespace alphashape::texturing
