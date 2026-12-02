#pragma once

/// @file mask_application.hpp
/// @brief Which pipeline stages honour the masks, and the matching-stage mask
/// helpers (WP-15.2, M15 §4.1).
///
/// The per-stage switches live in chunk meta as `masks/apply/<stage>` ("1" or
/// "0") so scripts, the GUI and a saved project agree. A stage with no entry
/// takes its default: every stage honours masks except `mesh`, whose strict
/// volumetric use is opt-in.

#include <cstdint>

#include "common/core/chunk.hpp"
#include "common/core/mask.hpp"
#include "common/core/types.hpp"

namespace alphashape {

struct MaskApplication {
    bool matching = true;    // AL-11
    bool depth_maps = true;  // DP-13
    bool mesh = false;       // MS-12 (consumed in M18)
    bool texture = true;     // out-of-focus coupling, read by M19
    bool ortho = true;       // read by M20

    bool operator==(const MaskApplication&) const = default;
};

/// Reads `masks/apply/<stage>` from `meta`; a missing or unparsable entry keeps
/// the stage's default.
MaskApplication default_mask_application(const Meta& chunk_meta);

/// Writes all five `masks/apply/<stage>` entries.
void write_mask_application(Meta& chunk_meta, const MaskApplication& application);

namespace mask {

/// A camera whose masked-out share is at least this is skipped by matching.
inline constexpr double kSkipMaskedFraction = 0.99;
/// A camera whose masked-out share is at least this (and below the skip level)
/// logs a warning.
inline constexpr double kWarnMaskedFraction = 0.90;
/// `filter_mask` ring half-width in pixels.
inline constexpr int kBoundaryRingPx = 2;

/// Fraction of pixels the mask excludes, honouring `Mask::invert` (0 for an
/// empty mask).
double masked_fraction(const Mask& mask);

/// True when the detector keypoint (x, y) (pixel centres at integer
/// coordinates) of an `image_width` x `image_height` image lies on a masked-out
/// pixel. A mask of a different size is sampled by scaling the position.
bool keypoint_is_masked(const Mask& mask, double x, double y, int image_width, int image_height);

/// True when pixel (x, y) is within `ring` pixels (Chebyshev) of a pixel whose
/// used/unused state differs from its own. The bitmap border is not an edge.
bool near_mask_boundary(const Mask& mask, int x, int y, int ring = kBoundaryRingPx);

/// Same as `near_mask_boundary` for a detector keypoint position.
bool keypoint_near_mask_boundary(const Mask& mask, double x, double y, int image_width,
                                 int image_height, int ring = kBoundaryRingPx);

/// The mask the matching stage must honour for `camera_id`: null when
/// `apply_masks` is false, the chunk's `masks/apply/matching` is off, or the
/// camera has no (valid) mask.
const Mask* matching_mask(const Chunk& chunk, std::int32_t camera_id, bool apply_masks);

}  // namespace mask
}  // namespace alphashape
