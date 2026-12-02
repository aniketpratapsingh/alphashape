#pragma once

/// @file mask_ops.hpp
/// @brief Mask algebra and morphology (WP-15.1, M15 §4.2).
///
/// Every operation reads a byte >= 128 as "set" and works on the raw bytes; the
/// `Mask::invert` polarity flag is not interpreted (except by `combine`, which
/// aligns the source to the destination's polarity, and `point_is_masked`).
/// All results are binary (0 or 255) except `blur`. Metadata (camera_id, kind,
/// source, revision, ...) is copied through unchanged by the functions that
/// return a Mask; `Chunk::set_mask` is what bumps the revision and refreshes
/// the cached coverage.
///
/// Morphology uses a square structuring element of side 2r + 1, computed with
/// the van Herk / Gil-Werman running extremum (O(1) per pixel per pass, two
/// separable passes). Outside the bitmap counts as "unset" for `dilate` and as
/// "set" for `erode`, so the image border never erodes a region.
///
/// `relax_coverage` is a morphological closing with a disc of the given radius
/// in the chamfer 3-4 metric (Borgefors 1986): it fills gaps and holes up to
/// about twice the radius without growing the mask anywhere else.

#include "common/core/mask.hpp"

namespace alphashape::mask {

enum class Op { Replace, Union, Intersection, Difference };

/// destination = op(destination, source). Both masks must have the same size
/// (ValueError otherwise). `source` is read in the destination's polarity.
/// Only `destination.data` changes (to 0/255 bytes).
void combine(Mask& destination, const Mask& source, Op op);

/// Every byte b becomes 255 - b.
Mask invert(const Mask& mask);

/// Square-element dilation / erosion by `radius_pixels` >= 0 (ValueError when
/// negative). Radius 0 only binarises.
Mask dilate(const Mask& mask, int radius_pixels);
Mask erode(const Mask& mask, int radius_pixels);

/// Box blur with edge clamping (window 2r + 1). Intermediate values are kept;
/// consumers threshold at 128.
Mask blur(const Mask& mask, int radius_pixels);

/// Fraction of pixels >= 128.
double coverage(const Mask& mask);

/// True when the pixel containing (u, v) is excluded from use, honouring
/// `Mask::invert`. A point outside the bitmap is never masked.
bool point_is_masked(const Mask& mask, double u, double v);

/// Closing with a chamfer disc of `max_radius_pixels` (>= 0): holes and gaps up
/// to roughly twice the radius are filled, larger ones stay open. The result
/// is a superset of the input.
Mask relax_coverage(const Mask& mask, int max_radius_pixels = 64);

}  // namespace alphashape::mask
