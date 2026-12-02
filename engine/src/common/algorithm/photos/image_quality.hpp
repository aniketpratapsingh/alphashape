#pragma once

// Per-photo image quality (WP-15.10).
//
// The measure is the variance of the Laplacian of the luminance, the
// focus measure of Pech-Pacheco et al. (2000), divided by the variance of
// the luminance itself. Both scale with the square of the image contrast, so
// the quotient is comparable across exposures. It is computed on a fixed working
// copy (long side at most kQualityWorkingLongSide), so the number does not
// depend on how many megapixels the camera has.
//
// The value is a relative measure: its scale depends on image content, which
// is why the task reports a rank in 0..1 over the analysed photos next to it.

#include <vector>

#include "image/image.hpp"

namespace alphashape {

/// Longest side of the working copy the sharpness is measured on.
inline constexpr int kQualityWorkingLongSide = 2048;

/// Rows per reduction block. Fixed, so the order of every floating-point sum
/// depends on the image only, never on the thread count.
inline constexpr int kQualityBlockRows = 32;

/// The working copy: `luminance` box-downsampled by the smallest power of two
/// that brings its long side to kQualityWorkingLongSide or below (the identity
/// when it already fits).
FloatImage quality_working_copy(const FloatImage& luminance);

/// Sharpness of a luminance image: var(Laplacian) / var(luminance), over the
/// interior pixels (the 4-neighbour Laplacian needs all four neighbours).
/// 0 for an image smaller than 3x3 or without contrast. Bit-identical for any
/// `threads` (>= 1): blocks of kQualityBlockRows rows are reduced in double
/// precision and combined in block order.
double image_sharpness(const FloatImage& luminance, int threads = 1);

/// Rank normalisation to [0, 1]: the smallest value maps to 0 and the largest to
/// 1, ties share their average rank, so rank r of n maps to r / (n - 1). A
/// non-finite value ranks lowest. One value maps to 0.5; empty maps to empty.
std::vector<double> rank_normalise(const std::vector<double>& values);

}  // namespace alphashape
