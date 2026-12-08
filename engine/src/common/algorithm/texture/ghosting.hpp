#pragma once

// Ghost rejection for texturing.
//
// A moving car or a walking person appears in one photograph and not in the
// others that see the same surface, so a single-view or averaged texture keeps
// a smear of it. At each texel the baker has one colour sample per visible view.
// This module decides, from those samples alone, which views disagree with the
// majority.
//
// Formulation (our own, after robust multi-view consensus for de-ghosting,
// Jacobs, Loscos and Ward 2008, and Khan et al. 2006):
//   * every view contributes a fine sample (its photograph) and a coarse sample
//     (the photograph box-downsampled by `coarse_factor`, so small noise and
//     sub-pixel misregistration average out while a large object survives);
//   * at each scale the reference is the per-channel median of all views;
//   * a view's deviation is the largest absolute channel difference to that
//     median, divided by 255, fused over the two scales by taking the maximum;
//   * a view whose fused deviation exceeds `threshold` is a ghost at the texel.
// With fewer than `min_views` samples there is no consensus and nothing is
// flagged. If every view would be flagged the decision is dropped (all kept), so
// a texel never loses all of its data.

#include <array>
#include <cstdint>
#include <vector>

#include "image/image.hpp"

namespace alphashape::texturing {

struct GhostOptions {
    /// Fused deviation above which a view is a ghost at a texel (0..1 of full
    /// scale). Larger keeps more.
    float threshold = 0.25F;
    /// Box factor of the coarse scale (>= 1; 1 disables the coarse scale).
    int coarse_factor = 4;
    /// Smallest number of samples for which a consensus exists.
    int min_views = 3;
};

using ColourSample = std::array<double, 3>;

/// Flags per sample: 1 = ghost, 0 = keep. `fine` and `coarse` are parallel (the
/// same views in the same order); `coarse` may be empty to use the fine scale
/// only. Deterministic.
std::vector<std::uint8_t> ghost_flags(const std::vector<ColourSample>& fine,
                                      const std::vector<ColourSample>& coarse,
                                      const GhostOptions& options = {});

/// Box downsample of an 8-bit image by an integer factor (blocks that fall off
/// the edge are averaged over the pixels that exist). factor <= 1 returns a copy.
Image box_downsample(const Image& image, int factor);

}  // namespace alphashape::texturing
