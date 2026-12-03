#pragma once

/// @file guided_filter.hpp
/// @brief Guided image filter and mask edge refinement (WP-15.9).
///
/// He, Sun and Tang, "Guided Image Filtering", ECCV 2010 (extended in IEEE TPAMI
/// 35(6), 2013). In a window of radius r around each pixel the output is a
/// linear function of the guide, q = a * I + b, where (a, b) minimise
/// |p - (a * I + b)|^2 + eps * a^2 over the window, p being the input. The
/// final value of a pixel averages (a, b) of every window that contains it.
///
/// Every window mean is a box mean over the square (2r + 1) x (2r + 1) window
/// clamped to the image (the divisor is the number of pixels actually inside),
/// computed with running sums, so the cost is O(N) whatever the radius.

#include "common/core/mask.hpp"
#include "image/image.hpp"

namespace alphashape::mask {

/// Box mean of a width x height row-major plane with the clamped window of
/// radius `radius` (>= 0). Throws ValueError for a negative radius, a
/// non-positive size or a plane that does not hold width * height values.
std::vector<float> box_mean(const std::vector<float>& plane, int width, int height, int radius);

/// Gray-guide guided filter. `guide` and `input` must have the same size
/// (ValueError otherwise), `radius` >= 0 and `eps` >= 0 (> 0 recommended: with
/// eps = 0 a flat window is undefined and produces its mean). The guide is
/// usually luminance in [0, 1], so eps = 1e-2 corresponds to a standard
/// deviation of 0.1.
FloatImage guided_filter(const FloatImage& guide, const FloatImage& input, int radius,
                         double eps);

/// Snaps the edge of a binary mask to the edges of `guide`: bytes >= 128 become
/// 1.0, others 0.0, the result is guided-filtered and thresholded at 0.5. The
/// guide must be the mask's size. The result keeps the mask's metadata and
/// holds only 0 and 255. Defaults are the AI-mode settings (radius 2, eps 1e-2).
Mask refine_edges(const Mask& binary, const FloatImage& guide, int radius = 2,
                  double eps = 1e-2);

}  // namespace alphashape::mask
