#pragma once

// Tiled PatchMatch: the search for one reference view, run one rectangle of the
// depth map at a time.
//
// A whole-image search holds, for the reference, several arrays per pixel (the
// hypothesis, the sampled window values, the bearings), which is the memory a
// large image cannot afford. The tiled search cuts the reference into square
// tiles of `tile` pixels, searches each tile together with a surrounding halo,
// and keeps only the tile's own (core) pixels, so only one tile's state is ever
// resident. The neighbour views are shared by every tile.
//
// Agreement with the whole-image search. Two things make a pixel come out the
// same tiled or not:
//
//   * The random draws. A pixel's stream is keyed by its index in the whole
//     image at each pyramid level (PatchMatchOptions::origin_x/y/whole_width),
//     never by its index in the tile, so it draws the same hypotheses.
//   * The halo. A half-sweep reads only pixels within 3 of the one it updates,
//     so after S half-sweeps a wrong value at the crop's border can have moved
//     3 * S pixels inward; the halo is that distance (summed over the pyramid
//     levels, each counted at the reference resolution) plus the window reach,
//     so every core pixel sees the neighbourhood it would see in the whole
//     image.
//
// What is not identical: a coarse-to-fine level seeds its perturbation radius
// from a statistic of the map it inherits (the median local inverse-depth
// spread), which a tile computes over its crop rather than over the whole map.
// The radius only steers where the random search looks, so the converged
// surface agrees to within the search's own noise, but it is not bit-identical.
//
// Only a Frame camera is tiled: the other models describe pixels through the
// image size, so a crop would need a different camera, not a shifted one.

#include <cstdint>
#include <vector>

#include "common/algorithm/stereo/patch_match.hpp"

namespace alphashape::stereo {

/// A half-open pixel rectangle [x0, x1) x [y0, y1) at the reference resolution.
struct TileRect {
    int x0 = 0;
    int y0 = 0;
    int x1 = 0;
    int y1 = 0;

    int width() const { return x1 - x0; }
    int height() const { return y1 - y0; }
};

/// True when `reference` can be searched in tiles (a Frame camera).
bool patch_match_tiling_supported(const PMView& reference);

/// The core rectangles that tile a `width` x `height` map in row-major order,
/// `tile` pixels on a side (edge tiles are smaller). `tile` must be positive.
std::vector<TileRect> plan_patch_match_tiles(int width, int height, int tile);

/// The halo, in reference pixels, around a tile's core that the search needs so
/// the core matches the whole-image search (see the file comment). At least
/// window_radius * window_step + 2.
int patch_match_tile_halo(int width, int height, const PatchMatchOptions& options);

/// The perturbation radius of every warm-started pyramid level of the WHOLE map,
/// coarsest warm level first (PatchMatchOptions::level_spans), computed without
/// ever holding a whole level: level k's radius is a statistic of the whole map
/// level k - 1 found, so the tiles run the levels up to k - 1 (with the radii
/// already known), contribute the local spreads of their core pixels at the
/// strided grid positions the whole-map statistic samples, and the median over
/// all tiles gives the radius. Equal to what the whole-map search derives.
/// `options.on_sweep` is called during these passes (use it to poll for
/// cancellation). Empty for a single-level search.
std::vector<double> patch_match_tile_spans(const PMView& reference,
                                           const std::vector<PMView>& neighbours,
                                           const PatchMatchOptions& options,
                                           const std::vector<TileRect>& tiles);

/// One tile of a search: the reference crop (core plus halo, aligned to the
/// pyramid) and everything needed to run it and cut the core back out.
class PatchMatchTile {
public:
    /// Throws ValueError when the reference cannot be tiled or `core` is not
    /// inside it. `options` supplies the pyramid and the window geometry.
    PatchMatchTile(const PMView& reference, const TileRect& core,
                   const PatchMatchOptions& options);

    PatchMatchTile(const PatchMatchTile&) = delete;
    PatchMatchTile& operator=(const PatchMatchTile&) = delete;

    /// The crop as a reference view; valid for this object's lifetime.
    const PMView& view() const { return view_; }

    /// `base` with the crop's position and the whole map's pyramid filled in.
    PatchMatchOptions options(const PatchMatchOptions& base) const;

    const TileRect& core() const { return core_; }
    const TileRect& crop() const { return crop_; }

    /// The core's pixels of a result over the crop.
    PatchMatchResult extract_core(const PatchMatchResult& crop_result) const;

private:
    TileRect core_;
    TileRect crop_;
    int whole_width_ = 0;
    int levels_ = 1;
    FloatImage image_;
    std::vector<std::uint8_t> mask_;
    PMView view_;
};

/// Searches one tile on the CPU and returns the core's result (width and height
/// of the core). Equivalent to building a PatchMatchTile, running
/// run_patch_match() on its view and extracting the core.
PatchMatchResult run_patch_match_tile(const PMView& reference,
                                      const std::vector<PMView>& neighbours,
                                      const PatchMatchOptions& options, const TileRect& core);

}  // namespace alphashape::stereo
