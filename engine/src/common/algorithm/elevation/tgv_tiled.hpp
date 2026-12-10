#pragma once

// Tiled TGV^2 smoothing for DEMs too large to solve in one piece.
//
// tgv2_denoise needs a dozen double-precision fields the size of the grid, so a
// 4k x 4k DEM costs gigabytes. The tiled driver instead
//
//   1. solves a coarse version of the whole grid (a confidence-weighted block
//      average, at most about one tile in size) -- the "coarse solve" of a
//      two-level scheme, which fixes the low-frequency shape globally;
//   2. refines each overlapping tile with the ordinary solver. Observed cells
//      start from their own data (the convex problem then reaches the same
//      minimum as the untiled solve); unobserved cells start from the up-sampled
//      coarse solution, which is the low-frequency shape a tile cannot see on
//      its own; and
//   3. blends the tiles' results with a linear ramp across the overlap, so
//      peak solver memory is bounded by one tile whatever the grid size.
//
// A grid that fits inside one tile is handed straight to tgv2_denoise, so the
// result is then byte-identical to the untiled call.

#include <vector>

#include "common/algorithm/elevation/tgv_denoise.hpp"

namespace alphashape::elevation {

struct TgvTileOptions {
    /// Edge of one tile's core, in cells (>= 16).
    int tile = 512;
    /// Cells of overlap added on each interior side of a core, 0 <= overlap <=
    /// tile / 2. The blend ramp spans 2 * overlap cells; at overlap = tile / 2
    /// the ramp reaches full weight exactly at the tile centre, so the whole
    /// core is blended and the seam is spread over the widest possible band.
    /// 0 = hard seams.
    int overlap = 64;
    /// Seed unobserved cells from a coarse solve of the whole grid. Ignored when
    /// the caller passes an initial guess in `u`. Observed cells always start
    /// from their data, so the fine solve reaches the untiled minimum.
    bool coarse_solve = true;
};

/// Whether tgv2_denoise_tiled would split a width x height grid into tiles.
bool tgv_needs_tiling(int width, int height, const TgvTileOptions& tiles);

/// Tiled counterpart of tgv2_denoise with the same arguments and validation
/// (plus ValueError for out-of-range tile options). The result sums the
/// iterations of the coarse solve and every tile, `converged` holds only if every
/// solve converged, and `primal_energy` is the sum of the solves' own energies
/// (overlaps counted twice), so it is an indicator, not the global objective.
TgvResult tgv2_denoise_tiled(int width, int height, const std::vector<float>& f,
                             const std::vector<float>& confidence, std::vector<float>& u,
                             const TgvOptions& options = {},
                             const TgvTileOptions& tiles = {});

}  // namespace alphashape::elevation
