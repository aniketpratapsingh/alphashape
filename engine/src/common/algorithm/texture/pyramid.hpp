#pragma once

// Image pyramids and the multi-band blend core.
//
// A Gaussian pyramid repeatedly low-passes (5-tap binomial) and decimates by two.
// A Laplacian pyramid keeps the band-pass difference between each level and the
// expanded next-coarser level, with the coarsest Gaussian level as its base, so
// summing the expanded levels back reproduces the source exactly.
//
// multiband_blend() mixes several coloured contributions with per-pixel weights
// band by band (Burt and Adelson, "A multiresolution spline with application to
// image mosaics", ACM TOG 2(4), 1983): fine detail switches over a short
// distance, low frequencies over a long one, which hides seams without blurring
// texture. The functions here work on one channel at a time (FloatImage);
// multiband_blend() loops over the channels of an 8-bit Image.

#include <utility>
#include <vector>

#include "image/image.hpp"

namespace alphashape::texturing {

struct PyramidOptions {
    /// Number of levels including the full-resolution one. 0 = auto, see
    /// pyramid_level_count().
    int levels = 0;
};

/// Level count used for a width x height image: min(floor(log2(min(w,h))) - 2, 6),
/// never below 1. A positive `requested` is clamped to what the size supports
/// (the coarsest level must stay at least 1 pixel).
int pyramid_level_count(int width, int height, int requested);

/// One decimate-by-two step: 5-tap [1 4 6 4 1]/16 low-pass, edges clamp. The
/// output is ceil(w/2) x ceil(h/2).
FloatImage pyramid_reduce(const FloatImage& src);

/// One expand step to an explicit size: the inverse-direction interpolation
/// matching pyramid_reduce (zero-insert and 2x[1 4 6 4 1]/16, edges clamp).
FloatImage pyramid_expand(const FloatImage& src, int width, int height);

/// Gaussian pyramid, level 0 = `img`. Throws ValueError on an empty image.
std::vector<FloatImage> gaussian_pyramid(const FloatImage& img, const PyramidOptions& options = {});

/// Laplacian pyramid built from a Gaussian pyramid; the last entry is the
/// coarsest Gaussian level (the base).
std::vector<FloatImage> laplacian_pyramid(const std::vector<FloatImage>& gaussian);

/// Sum the expanded levels back into the full-resolution image.
FloatImage reconstruct_from_laplacian(const std::vector<FloatImage>& laplacian);

struct MultibandOptions {
    int levels = 0;                 ///< 0 = auto
    bool normalize_weights = true;  ///< divide each band by the summed weight
    float weight_floor = 1e-4F;     ///< summed weights below this contribute nothing
};

/// Streaming form of multiband_blend(): contributions are added one at a time
/// and each is released as soon as it is folded in, so memory is bounded by one
/// contribution plus the running per-level sums instead of growing with the
/// number of contributions. Adding contributions i = 0..n-1 in order and then
/// calling finish() produces exactly the bytes multiband_blend() produced for
/// the same list: every per-pixel float sum runs over the contributions in the
/// same order with the same expressions.
class MultibandAccumulator {
public:
    /// Throws ValueError on a non-positive size or a channel count other than 1 or 3.
    MultibandAccumulator(int width, int height, int channels, const MultibandOptions& options = {});

    /// Fold one contribution in. `img` and `weight` must match the accumulator's
    /// size (and `img` its channel count) or ValueError is thrown. Weights that
    /// are not positive and finite count as zero.
    void add(const Image& img, const FloatImage& weight);

    /// Number of contributions added so far.
    std::size_t count() const { return count_; }

    /// Write the blend into `out` (same size and channel count). Pixels whose
    /// weight sum is not positive are left untouched. Does nothing when no
    /// contribution was added.
    void finish(Image& out) const;

private:
    int width_;
    int height_;
    int channels_;
    MultibandOptions options_;
    std::size_t count_ = 0;
    /// num_[channel][level]: sum of weight * Laplacian band; den_[level]: sum of weights.
    std::vector<std::vector<FloatImage>> num_;
    std::vector<FloatImage> den_;
};

/// One image with its per-pixel weight (same size, 1 or 3 channels, weights >= 0).
using BlendContribution = std::pair<const Image*, const FloatImage*>;

/// Blend `contributions` into `out`. Pixels whose weight sum is not positive
/// are left untouched, so `out` may already hold a background. `out` must have
/// the contributions' size and channel count; any mismatch throws ValueError.
/// Deterministic: rows are independent within a level.
void multiband_blend(Image& out, const std::vector<BlendContribution>& contributions,
                     const MultibandOptions& options = {});

}  // namespace alphashape::texturing
