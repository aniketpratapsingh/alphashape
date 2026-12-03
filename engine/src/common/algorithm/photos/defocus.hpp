#pragma once

/// @file defocus.hpp
/// @brief Defocus detection (WP-15.9, M15 §4.6).
///
/// A pixel is defocused when its local fine-scale energy is small compared with
/// the contrast around it.
///
///   1. Difference of Gaussians, dog = G(sigma1) * L - G(sigma2) * L, of the
///      luminance L: a band-pass that sharp texture excites and blur removes.
///   2. Local energy, the square root of G(sigma2) * dog^2.
///   3. Local contrast, the standard deviation of L over a Gaussian window of
///      2 * sigma2, plus a floor of 0.02 so that flat, noise-only areas do not
///      read as sharp.
///   4. ratio = energy / contrast, then smoothed with a guided filter (He, Sun
///      and Tang 2010) whose guide is L, so that the response follows the
///      photo's own edges. That is the response map.
///   5. Threshold: defocused = response < relative_threshold * median(response).
///      A median of zero (a flat photo) masks nothing.
///   6. Cleanup: defocused components smaller than min_component_px are dropped,
///      the rest are dilated by 3 px, and sharp holes smaller than
///      min_component_px are filled.
///
/// Scale: every length in DefocusOptions is for a photo whose long side is
/// kDefocusReferenceLongSide pixels. A photo of another size has its sigmas,
/// radii and component size scaled by long_side / reference (areas by the
/// square), so a photo and its downsampled copy give the same regions. A photo
/// whose long side exceeds kDefocusMaxWorkingLongSide is first box-downsampled by
/// a power of two (the response and mask are brought back to the photo size).
///
/// A defocused region is, by construction, a textureless one: a sharp photo of
/// a uniform wall or a clear sky is flagged too. The mask is a selection aid,
/// not a depth-of-field measurement.

#include "common/core/mask.hpp"
#include "image/image.hpp"

namespace alphashape {

struct DefocusOptions {
    double dog_sigma1 = 1.0;           ///< fine Gaussian of the band-pass (> 0)
    double dog_sigma2 = 4.0;           ///< coarse Gaussian (> dog_sigma1)
    int guided_radius = 8;             ///< guided filter radius (>= 1)
    double guided_eps = 1e-2;          ///< guided filter regularisation (> 0)
    double relative_threshold = 0.35;  ///< fraction of the median response (0..1]
    int min_component_px = 64;         ///< smallest region kept (>= 0)
};

/// Long side the DefocusOptions lengths are defined for.
inline constexpr int kDefocusReferenceLongSide = 1024;
/// Photos longer than this are box-downsampled before the analysis.
inline constexpr int kDefocusMaxWorkingLongSide = 1536;

/// The ratio map described above, at the size of `luminance` (luminance in
/// [0, 1]; larger = sharper). Throws ValueError for an empty image or invalid
/// options.
FloatImage defocus_response(const FloatImage& luminance, const DefocusOptions& options = {});

/// The defocus mask in GenerateMasks polarity: 255 = sharp (kept), 0 = defocused
/// (masked out). Same size as `luminance`; camera_id -1, kind Generated, source
/// "defocus". Throws ValueError as defocus_response does.
Mask detect_defocus(const FloatImage& luminance, const DefocusOptions& options = {});

}  // namespace alphashape
