#pragma once

// Orthomosaic blending: turn a set of rectified tiles plus a label per cell
// into a single RGB raster.
//
//   * Disabled   copy the labelled tile's colour; the seams of the labelling
//                are visible as-is.
//   * Average    score-weighted mean of every valid tile at the cell.
//   * Mosaic     Burt & Adelson (1983) "A multiresolution spline with
//                application to image mosaics": a Laplacian pyramid of each
//                tile that labels some cell, a Gaussian pyramid of that tile's
//                binary label mask, and a level-by-level weighted blend whose
//                weights are restricted to cells where the tile is valid (and
//                renormalised so a cell with no valid contributor stays empty).
//
// The output carries the label field and the visibility mask.

#include <cstdint>
#include <string>
#include <vector>

#include "common/algorithm/ortho/orthorectify.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape::ortho {

namespace detail {

/// The original O(cells * passes) colour-extension flood, kept verbatim as the
/// oracle the frontier implementation is tested against. `v` is the plane's
/// row-major buffer (w * h floats); `valid` is the same grid's validity.
void fill_invalid_reference(std::vector<float>& v, int w, int h,
                            const std::vector<std::uint8_t>& valid, int max_passes);

/// The frontier (linear-time) colour extension. Same result as
/// fill_invalid_reference, byte for byte.
void fill_invalid_frontier(std::vector<float>& v, int w, int h,
                           const std::vector<std::uint8_t>& valid, int max_passes);

/// Resolve, for every cell, the cell its colour is copied from: itself when
/// valid, the source cell when the flood fills it, -1 when it is never filled.
/// `order`, when non-null, receives the filled cells in fill order, so applying
/// out[c] = out[src[c]] in that order reproduces the flood for any plane.
std::vector<std::int32_t> fill_invalid_sources(const std::vector<std::uint8_t>& valid,
                                               int w, int h, int max_passes,
                                               std::vector<std::int32_t>* order = nullptr);

/// fill_invalid_sources with page-backed result and order buffers, for the blend,
/// which resolves one per tile and frees it again (see page_allocator.hpp).
platform::PageVector<std::int32_t> fill_invalid_sources_paged(
    const std::vector<std::uint8_t>& valid, int w, int h, int max_passes,
    platform::PageVector<std::int32_t>* order);

}  // namespace detail

/// Metashape's public Blending names: MosaicBlending / AverageBlending /
/// DisabledBlending.
enum class Blending { Mosaic, Average, Disabled };

struct OrthoMosaic {
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> rgb;     ///< 3 * W * H
    std::vector<std::uint8_t> valid;   ///< W * H
    std::vector<std::int32_t> labels;  ///< W * H, index into tiles or -1
};

/// Blend `tiles` according to `labels` (one label per cell, -1 = none).
///
/// `pyramid_levels` pins the mosaic blend's pyramid depth: -1 (the default) picks
/// the depth from the grid, as before. Block-wise callers pass one value derived
/// from the WHOLE output grid so every block applies the same multiresolution
/// operator instead of a shallower one of its own.
/// `avoid` (optional, ghosting.hpp) is one tile-local deviant mask per tile.
/// Average blending leaves a deviant camera out of the mean unless it is the
/// only valid one (so a ghost cannot bleed into an averaged cell); Mosaic
/// blending needs no change, because a tile's blend weight is its label mask
/// and a non-winning tile already contributes nothing. Nullptr (the default)
/// preserves the previous behaviour exactly.
/// `use_gpu` (default false) runs the mosaic blend's per-tile pyramids on the
/// gpu:: layer (blend_gpu.hpp). It changes nothing unless set, only affects
/// Mosaic mode, agrees with the host result to a few grey levels, and falls
/// back to the host (counted in gpu::failure_count()) on any device failure.
OrthoMosaic blend(int width, int height, const std::vector<OrthoTile>& tiles,
                  const std::vector<std::int32_t>& labels, Blending mode,
                  int pyramid_levels = -1,
                  const std::vector<std::vector<std::uint8_t>>* avoid = nullptr,
                  bool use_gpu = false);

/// Blend the OPTIONAL per-band planes of `tiles` with the SAME labels and the
/// SAME operator blend() applies to the display colour, returning one 16-bit
/// plane per band. This is the multiband pass: it reuses the seam labels and
/// the blend weights the display mosaic already computed, so a band cell is
/// blended from exactly the cameras (and with exactly the weights) the display
/// cell was. `band_count` is the number of planes to produce; a tile with fewer
/// band planes contributes nothing to the missing ones.
///
/// The result is empty when `band_count` is 0 or no tile carries bands. A cell
/// is valid where the display mosaic is valid (the same `labels` and tile
/// validity), so the band planes line up with the display raster cell for cell.
std::vector<GeoRaster<std::uint16_t>> blend_bands(
    int width, int height, const std::vector<OrthoTile>& tiles,
    const std::vector<std::int32_t>& labels, Blending mode, int band_count,
    int pyramid_levels = -1);

/// The pyramid depth blend() would pick for a `width` x `height` grid. A block
/// plan uses this to pin the depth at the whole grid's value.
int pyramid_level_count(int width, int height);

/// How far a blend at `levels` can read, in cells, from an output cell: the
/// accumulated reach of the 5-tap blurs down the pyramid (level k reaches
/// 2 * 2^k cells, so the sum is 2 * (2^levels - 1)). A block processed with
/// `levels` needs at least this much margin for its interior to be blended with
/// exactly the operator the whole grid would apply.
int pyramid_support_cells(int levels);

/// Parse a blending mode from its lower-case name: "mosaic", "average",
/// "disabled". Throws ValueError on any other text.
Blending parse_blending(const std::string& text);

/// The lower-case name of `mode`, the inverse of parse_blending.
std::string to_string(Blending mode);

}  // namespace alphashape::ortho
