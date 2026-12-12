// fill_holes_detail.hpp -- the smooth RGBA hole fill that BuildOrthomosaic runs
// on the assembled raster, exposed so a unit test can drive it directly.

#ifndef ALPHASHAPE_COMMON_ALGORITHM_ORTHO_FILL_HOLES_DETAIL_HPP
#define ALPHASHAPE_COMMON_ALGORITHM_ORTHO_FILL_HOLES_DETAIL_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/elevation/interpolate.hpp"
#include "model/raster/tiled_raster_store.hpp"

namespace alphashape {
namespace ortho {
namespace detail {

/// Tile side and margin (cells) of the tiled smooth fill. Shared with the
/// planner's memory estimate in build_orthomosaic_task.cpp so the two never
/// drift apart.
inline constexpr int kFillTileCells = 2048;
inline constexpr int kFillTileMargin = 256;
/// The coarse fallback's downsampled grid is capped at this many cells, so its
/// own fill peak is a fixed (small) term regardless of the output size.
inline constexpr std::uint64_t kFillCoarseMaxCells = 16'000'000;
/// The store-backed fill's coarse grid cap: about 1/64 of a 67 M-cell grid, a few
/// MB of RGBA and a few tens of MB of accumulators, so the out-of-core fill never
/// holds a grid-sized buffer. A hole wider than a window is completed from this
/// coarse level, so a very large hole is filled from a coarser source than the
/// in-memory fill uses.
inline constexpr std::uint64_t kFillStoreCoarseMaxCells = 1'048'576;

/// Complete every invalid (alpha == 0) cell that `options` selects, per colour
/// channel, then make the completed cells opaque.
///
/// The validity mask is snapshotted ONCE before any channel runs. Rebuilding it
/// from alpha per channel (as this used to) reads the alpha the previous channel
/// itself set, so after channel 0 every filled cell looked valid and its G and B
/// were never written: filled holes came out red.
inline void fill_smooth_rgba_holes(int width, int height, std::vector<std::uint8_t>& rgba,
                                   const elevation::HoleFillOptions& options) {
    if (width <= 0 || height <= 0) {
        throw ValueError("fill_smooth_rgba_holes: width and height must be positive");
    }
    const std::size_t cells =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (rgba.size() != cells * 4U) {
        throw ValueError("fill_smooth_rgba_holes: buffer size does not match width*height");
    }
    std::vector<std::uint8_t> was_valid(cells, 0);
    for (std::size_t i = 0; i < cells; ++i) {
        was_valid[i] = rgba[i * 4U + 3U] != 0 ? 1 : 0;
    }
    std::vector<float> values(cells, 0.0F);
    std::vector<std::uint8_t> channel_valid(cells, 0);
    for (int channel = 0; channel < 3; ++channel) {
        const std::size_t offset = static_cast<std::size_t>(channel);
        for (std::size_t i = 0; i < cells; ++i) {
            values[i] = static_cast<float>(rgba[i * 4U + offset]);
        }
        // fill_holes() sets valid[i] = 1 for the cells it filled; give it a
        // fresh copy so channel 0's result cannot leak into channel 1.
        channel_valid = was_valid;
        elevation::fill_holes(width, height, values, channel_valid, options);
        for (std::size_t i = 0; i < cells; ++i) {
            if (channel_valid[i] != 0) {
                const float c = std::clamp(values[i], 0.0F, 255.0F);
                rgba[i * 4U + offset] = static_cast<std::uint8_t>(std::lround(c));
            }
        }
    }
    // Only a cell the fill actually completed becomes opaque; a hole outside
    // `options` (exterior, or beyond max_distance) stays transparent.
    for (std::size_t i = 0; i < cells; ++i) {
        if (was_valid[i] == 0 && channel_valid[i] != 0) {
            rgba[i * 4U + 3U] = 255;
        }
    }
}

namespace tiled_fill_detail {

/// 1 bit per cell. The global masks below are this wide so a 671 M-cell grid
/// costs 84 MB each rather than 671 MB.
class BitGrid {
  public:
    BitGrid(int width, int height)
        : words_((static_cast<std::size_t>(width) * static_cast<std::size_t>(height) +
                  63U) /
                     64U,
                 0U) {}
    bool get(std::size_t i) const {
        return ((words_[i >> 6U] >> (i & 63U)) & 1ULL) != 0ULL;
    }
    void set(std::size_t i) { words_[i >> 6U] |= (1ULL << (i & 63U)); }

  private:
    std::vector<std::uint64_t> words_;
};

/// Scanline (span) flood fill of the 4-connected region of `walk` cells that
/// contains any of the `seed` cells, writing 1s into `out` (1 bit per cell).
/// A span stack, not a per-cell queue: the exterior of a big ortho can be
/// hundreds of millions of cells, and a queue of size_t would be gigabytes.
inline void flood_from_seeds(int width, int height, const BitGrid& walk,
                             const std::vector<std::size_t>& seeds, BitGrid& out) {
    struct Span {
        int x0;
        int x1;
        int y;
    };
    std::vector<Span> stack;
    const auto expand = [&](int x, int y) {
        const std::size_t base = static_cast<std::size_t>(y) *
                                 static_cast<std::size_t>(width);
        if (!walk.get(base + static_cast<std::size_t>(x)) ||
            out.get(base + static_cast<std::size_t>(x))) {
            return;
        }
        int x0 = x;
        while (x0 > 0 && walk.get(base + static_cast<std::size_t>(x0 - 1)) &&
               !out.get(base + static_cast<std::size_t>(x0 - 1))) {
            --x0;
        }
        int x1 = x;
        while (x1 + 1 < width && walk.get(base + static_cast<std::size_t>(x1 + 1)) &&
               !out.get(base + static_cast<std::size_t>(x1 + 1))) {
            ++x1;
        }
        for (int xx = x0; xx <= x1; ++xx) {
            out.set(base + static_cast<std::size_t>(xx));
        }
        stack.push_back(Span{x0, x1, y});
    };
    for (const std::size_t seed : seeds) {
        const int y = static_cast<int>(seed / static_cast<std::size_t>(width));
        const int x = static_cast<int>(seed % static_cast<std::size_t>(width));
        expand(x, y);
    }
    while (!stack.empty()) {
        const Span span = stack.back();
        stack.pop_back();
        for (const int ny : {span.y - 1, span.y + 1}) {
            if (ny < 0 || ny >= height) {
                continue;
            }
            const std::size_t base = static_cast<std::size_t>(ny) *
                                     static_cast<std::size_t>(width);
            int x = span.x0;
            while (x <= span.x1) {
                if (!walk.get(base + static_cast<std::size_t>(x)) ||
                    out.get(base + static_cast<std::size_t>(x))) {
                    ++x;
                    continue;
                }
                // Expand the WHOLE contiguous run, not just the part under the
                // parent span: a run that pokes out past the parent's ends is
                // still one connected region (it reaches the parent through the
                // overlap), and cutting it at the parent's edges would lose its
                // tail from the fill.
                int x0 = x;
                while (x0 > 0 && walk.get(base + static_cast<std::size_t>(x0 - 1)) &&
                       !out.get(base + static_cast<std::size_t>(x0 - 1))) {
                    --x0;
                }
                int x1 = x;
                while (x1 + 1 < width && walk.get(base + static_cast<std::size_t>(x1 + 1)) &&
                       !out.get(base + static_cast<std::size_t>(x1 + 1))) {
                    ++x1;
                }
                for (int xx = x0; xx <= x1; ++xx) {
                    out.set(base + static_cast<std::size_t>(xx));
                }
                stack.push_back(Span{x0, x1, ny});
                x = x1 + 1;
            }
        }
    }
}

}  // namespace tiled_fill_detail

/// Tiled natural-neighbour smooth fill.
///
/// The whole-grid fill_smooth_rgba_holes allocates ~21 B per cell on top of the
/// assembled RGBA (4 B) and its own validity planes; on a 671 M-cell grid that
/// is ~19.5 GB and is why native resolution does not fit a 16 GB machine. This
/// runs the SAME fill on one (tile + margin)-sized window at a time and copies
/// back only the tile's interior, so the fill's peak is bounded by the window.
///
/// Bit-exactness with the global fill for interior holes: a window is a
/// sub-rectangle of the original raster (holes restored to holes via the
/// original-hole mask, so a cell an earlier tile already filled cannot leak in
/// as data), every hole is fully inside a window unless it is wider than
/// `tile`+2*`margin`, and the natural-neighbour weights of an interior cell read
/// only its hole's own sources, which lie inside that window. A hole whose
/// nearest valid cell (or whose own extent) falls outside every window it
/// touches is completed from a coarse level instead.
///
/// The exterior nodata (outside the survey) is NEVER a fill target or a scatter
/// source: each window's region marks only the cells the global fill would
/// complete, so the huge border-connected nodata of a native-resolution ortho
/// costs nothing. A window's reach is also capped at `margin`, so a hole deeper
/// than `margin` is left for the coarse level rather than scattered from a
/// source whose nearest data lies outside the window (which was never bit-exact
/// anyway).
///
/// `tile`/`margin` are cells; the defaults match the planner's memory model.
inline void fill_smooth_rgba_holes_tiled(int width, int height,
                                         std::vector<std::uint8_t>& rgba,
                                         const elevation::HoleFillOptions& options,
                                         int tile = kFillTileCells,
                                         int margin = kFillTileMargin) {
    if (width <= 0 || height <= 0) {
        throw ValueError("fill_smooth_rgba_holes_tiled: width and height must be positive");
    }
    const std::size_t cells =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (rgba.size() != cells * 4U) {
        throw ValueError("fill_smooth_rgba_holes_tiled: buffer size does not match width*height");
    }
    if (tile <= 0 || margin < 0) {
        throw ValueError("fill_smooth_rgba_holes_tiled: tile must be positive, margin >= 0");
    }
    // One window covers the whole grid: the global fill is both cheaper (no
    // masks, no windows) and bit-identical by definition. Every small raster
    // takes this path, so its output is unchanged.
    if (width <= tile + 2 * margin && height <= tile + 2 * margin) {
        fill_smooth_rgba_holes(width, height, rgba, options);
        return;
    }

    const bool has_region = !options.region.empty();
    if (has_region && options.region.size() != cells) {
        throw ValueError("fill_smooth_rgba_holes_tiled: region size does not match width*height");
    }

    // The original validity, recorded once: a cell that was a hole STAYS a hole
    // for every window, even after an earlier tile wrote a filled value into it.
    // This is what makes the tiled result independent of tile order.
    tiled_fill_detail::BitGrid orig_hole(width, height);
    for (std::size_t i = 0; i < cells; ++i) {
        if (rgba[i * 4U + 3U] == 0) {
            orig_hole.set(i);
        }
    }

    // The global exterior: original nodata 4-connected to the raster border
    // through nodata. Only needed for interior_only without a region.
    tiled_fill_detail::BitGrid exterior(width, height);
    if (options.interior_only && !has_region) {
        std::vector<std::size_t> seeds;
        for (int x = 0; x < width; ++x) {
            for (const int y : {0, height - 1}) {
                const std::size_t i = static_cast<std::size_t>(y) *
                                          static_cast<std::size_t>(width) +
                                      static_cast<std::size_t>(x);
                if (orig_hole.get(i)) {
                    seeds.push_back(i);
                }
            }
        }
        for (int y = 0; y < height; ++y) {
            for (const int x : {0, width - 1}) {
                const std::size_t i = static_cast<std::size_t>(y) *
                                          static_cast<std::size_t>(width) +
                                      static_cast<std::size_t>(x);
                if (orig_hole.get(i)) {
                    seeds.push_back(i);
                }
            }
        }
        tiled_fill_detail::flood_from_seeds(width, height, orig_hole, seeds, exterior);
    }

    // A cell the full-grid fill would be allowed to complete: originally nodata,
    // and not blocked by the region / interior_only rule.
    const auto fillable = [&](std::size_t i) {
        if (!orig_hole.get(i)) {
            return false;
        }
        if (has_region) {
            return options.region[i] != 0;
        }
        if (options.interior_only) {
            return !exterior.get(i);
        }
        return true;
    };

    // Fast exit: nothing to fill (a fully covered ortho, or every hole exterior).
    bool any_fillable = false;
    for (std::size_t i = 0; i < cells && !any_fillable; ++i) {
        any_fillable = fillable(i);
    }
    if (!any_fillable) {
        return;
    }

    // Window fill options: the window has no border of its own, so interior_only
    // must be off. The region is rebuilt per window below (1 for every cell the
    // global fill would complete there, 0 elsewhere), so the window's source set
    // is exactly the global fill's and the exterior nodata is never scattered.
    elevation::HoleFillOptions window_opts = options;
    window_opts.interior_only = false;
    window_opts.region.clear();
    // Cap the window's reach at the margin. A source whose nearest-data distance
    // exceeds the margin can read sites outside the window, so it was never
    // bit-exact anyway; such cells are left for the coarse fallback. The cap
    // bounds a window's cost to ~pi*margin^2 per source cell instead of
    // ~pi*r^2 with r up to the whole raster.
    window_opts.max_distance =
        std::min(options.max_distance, static_cast<double>(margin));

    // Serial over tiles. Each tile writes only its own interior, so an OpenMP
    // loop would also be safe in OUTPUT, but a tile's MARGIN can overlap another
    // tile's interior; running concurrently would let a window read a half-written
    // neighbour. Serial keeps the input every window sees the same as the global
    // fill's, which is what makes the result bit-identical.
    for (int ty0 = 0; ty0 < height; ty0 += tile) {
        const int ty1 = std::min(height, ty0 + tile);
        for (int tx0 = 0; tx0 < width; tx0 += tile) {
            const int tx1 = std::min(width, tx0 + tile);
            bool tile_has_hole = false;
            for (int y = ty0; y < ty1 && !tile_has_hole; ++y) {
                const std::size_t base = static_cast<std::size_t>(y) *
                                         static_cast<std::size_t>(width);
                for (int x = tx0; x < tx1; ++x) {
                    if (fillable(base + static_cast<std::size_t>(x))) {
                        tile_has_hole = true;
                        break;
                    }
                }
            }
            if (!tile_has_hole) {
                continue;
            }
            const int wx0 = std::max(0, tx0 - margin);
            const int wy0 = std::max(0, ty0 - margin);
            const int wx1 = std::min(width, tx1 + margin);
            const int wy1 = std::min(height, ty1 + margin);
            const int ww = wx1 - wx0;
            const int wh = wy1 - wy0;
            std::vector<std::uint8_t> window(static_cast<std::size_t>(ww) *
                                             static_cast<std::size_t>(wh) * 4U);
            for (int y = 0; y < wh; ++y) {
                const std::size_t src = ((static_cast<std::size_t>(wy0) + static_cast<std::size_t>(y)) *
                                         static_cast<std::size_t>(width) +
                                         static_cast<std::size_t>(wx0)) * 4U;
                const std::size_t dst = static_cast<std::size_t>(y) *
                                        static_cast<std::size_t>(ww) * 4U;
                std::copy_n(rgba.begin() + static_cast<std::ptrdiff_t>(src),
                            static_cast<std::size_t>(ww) * 4U,
                            window.begin() + static_cast<std::ptrdiff_t>(dst));
                // Restore the original holes: a cell an earlier tile filled (and
                // that sits in this window's margin) must look nodata again, or
                // the window's EDT would take it as a data site.
                for (int x = 0; x < ww; ++x) {
                    const std::size_t gi = (static_cast<std::size_t>(wy0) +
                                            static_cast<std::size_t>(y)) *
                                               static_cast<std::size_t>(width) +
                                           static_cast<std::size_t>(wx0) +
                                           static_cast<std::size_t>(x);
                    if (orig_hole.get(gi)) {
                        window[(dst + static_cast<std::size_t>(x) * 4U) + 3U] = 0;
                    }
                }
            }
            // Region: 1 for every window cell the global fill would complete
            // (fillable handles the region / interior_only / neither cases), 0
            // elsewhere. This is what keeps the exterior nodata out of the
            // scatter: without it every nodata cell in the window would be a
            // source, and a corner window's exterior has r up to the raster size.
            // assign() reuses the vector's capacity across windows.
            window_opts.region.assign(static_cast<std::size_t>(ww) *
                                          static_cast<std::size_t>(wh),
                                      0U);
            for (int y = 0; y < wh; ++y) {
                const std::size_t gbase = (static_cast<std::size_t>(wy0) +
                                           static_cast<std::size_t>(y)) *
                                              static_cast<std::size_t>(width) +
                                          static_cast<std::size_t>(wx0);
                const std::size_t wbase = static_cast<std::size_t>(y) *
                                          static_cast<std::size_t>(ww);
                for (int x = 0; x < ww; ++x) {
                    window_opts.region[wbase + static_cast<std::size_t>(x)] =
                        fillable(gbase + static_cast<std::size_t>(x)) ? 1U : 0U;
                }
            }
            fill_smooth_rgba_holes(ww, wh, window, window_opts);
            // Copy back ONLY the tile's interior cells that were fillable holes
            // and that the window fill actually completed.
            for (int y = ty0; y < ty1; ++y) {
                const std::size_t gbase = static_cast<std::size_t>(y) *
                                          static_cast<std::size_t>(width);
                for (int x = tx0; x < tx1; ++x) {
                    const std::size_t gi = gbase + static_cast<std::size_t>(x);
                    if (!fillable(gi)) {
                        continue;
                    }
                    const std::size_t li =
                        ((static_cast<std::size_t>(y - wy0) *
                              static_cast<std::size_t>(ww) +
                          static_cast<std::size_t>(x - wx0))) *
                        4U;
                    if (window[li + 3U] != 255U) {
                        continue;
                    }
                    rgba[gi * 4U] = window[li];
                    rgba[gi * 4U + 1U] = window[li + 1U];
                    rgba[gi * 4U + 2U] = window[li + 2U];
                    rgba[gi * 4U + 3U] = 255U;
                }
            }
        }
    }

    // Anything still fillable after the tiles belongs to a hole wider than the
    // window (or with no valid site inside it). Complete it from a coarse level.
    bool any_left = false;
    for (std::size_t i = 0; i < cells && !any_left; ++i) {
        any_left = fillable(i) && rgba[i * 4U + 3U] == 0;
    }
    if (!any_left) {
        return;
    }

    // Integer downsample factor so the coarse grid holds at most
    // kFillCoarseMaxCells cells; its own fill peak is then a fixed small term.
    int factor = 1;
    const std::uint64_t max_coarse = kFillCoarseMaxCells;
    while (static_cast<std::uint64_t>(
               (static_cast<std::uint64_t>(width) + static_cast<std::uint64_t>(factor) - 1U) /
               static_cast<std::uint64_t>(factor)) *
               ((static_cast<std::uint64_t>(height) + static_cast<std::uint64_t>(factor) - 1U) /
                static_cast<std::uint64_t>(factor)) >
           max_coarse) {
        ++factor;
    }
    const int cw = static_cast<int>(
        (static_cast<std::uint64_t>(width) + static_cast<std::uint64_t>(factor) - 1U) /
        static_cast<std::uint64_t>(factor));
    const int ch = static_cast<int>(
        (static_cast<std::uint64_t>(height) + static_cast<std::uint64_t>(factor) - 1U) /
        static_cast<std::uint64_t>(factor));
    const std::size_t ccells = static_cast<std::size_t>(cw) * static_cast<std::size_t>(ch);
    std::vector<std::uint8_t> coarse(ccells * 4U, 0U);
    // The coarse region: 1 for every coarse cell that still holds a fillable
    // hole after the tiles, 0 elsewhere. It must outlive the accumulator block
    // because the coarse fill reads it. Without it the coarse exterior nodata
    // would be scattered exactly as the windows' was.
    std::vector<std::uint8_t> coarse_region(ccells, 0U);
    {
        // The downsample accumulators live only in this block: they are freed
        // before the coarse fill allocates its own planes, so the coarse stage's
        // peak is the larger of the two, not their sum. (The planner charges the
        // larger, see estimate_fill_holes_peak_bytes.)
        std::vector<double> sum_r(ccells, 0.0);
        std::vector<double> sum_g(ccells, 0.0);
        std::vector<double> sum_b(ccells, 0.0);
        std::vector<std::uint32_t> count(ccells, 0U);
        for (int y = 0; y < height; ++y) {
            const std::size_t base = static_cast<std::size_t>(y) *
                                     static_cast<std::size_t>(width);
            const std::size_t crow = static_cast<std::size_t>(y / factor) *
                                     static_cast<std::size_t>(cw);
            for (int x = 0; x < width; ++x) {
                const std::size_t gi = base + static_cast<std::size_t>(x);
                const std::size_t ci = crow + static_cast<std::size_t>(x / factor);
                // Mark the coarse cell BEFORE the orig_hole continue: a hole the
                // tiles left unfilled is exactly what the coarse level must fill.
                if (fillable(gi) && rgba[gi * 4U + 3U] == 0) {
                    coarse_region[ci] = 1U;
                }
                if (orig_hole.get(gi)) {
                    continue;  // average only originally-valid cells
                }
                sum_r[ci] += static_cast<double>(rgba[gi * 4U]);
                sum_g[ci] += static_cast<double>(rgba[gi * 4U + 1U]);
                sum_b[ci] += static_cast<double>(rgba[gi * 4U + 2U]);
                ++count[ci];
            }
        }
        for (std::size_t ci = 0; ci < ccells; ++ci) {
            if (count[ci] == 0U) {
                continue;  // no valid fine cell: coarse nodata, the fill will source it
            }
            const double inv = 1.0 / static_cast<double>(count[ci]);
            coarse[ci * 4U] = static_cast<std::uint8_t>(std::lround(sum_r[ci] * inv));
            coarse[ci * 4U + 1U] = static_cast<std::uint8_t>(std::lround(sum_g[ci] * inv));
            coarse[ci * 4U + 2U] = static_cast<std::uint8_t>(std::lround(sum_b[ci] * inv));
            coarse[ci * 4U + 3U] = 255U;
        }
    }
    // The coarse grid is `factor` times smaller, so a distance in fine cells is
    // `factor` times larger in coarse cells: scale max_distance so the same
    // physical reach applies. (The default is +inf, which stays +inf.) Built
    // from `options`, NOT window_opts, so the window's margin cap does not
    // apply: the coarse level is what completes holes deeper than the margin.
    // Its region marks only the coarse cells that still hold a fillable hole.
    elevation::HoleFillOptions coarse_opts = options;
    coarse_opts.interior_only = false;
    coarse_opts.region = std::move(coarse_region);
    if (std::isfinite(coarse_opts.max_distance)) {
        coarse_opts.max_distance = coarse_opts.max_distance / static_cast<double>(factor);
    }
    fill_smooth_rgba_holes(cw, ch, coarse, coarse_opts);
    for (std::size_t gi = 0; gi < cells; ++gi) {
        if (!fillable(gi) || rgba[gi * 4U + 3U] != 0) {
            continue;
        }
        const int x = static_cast<int>(gi % static_cast<std::size_t>(width));
        const int y = static_cast<int>(gi / static_cast<std::size_t>(width));
        const std::size_t ci = static_cast<std::size_t>(y / factor) *
                                   static_cast<std::size_t>(cw) +
                               static_cast<std::size_t>(x / factor);
        if (coarse[ci * 4U + 3U] != 255U) {
            continue;  // the coarse level had no data to source from either
        }
        rgba[gi * 4U] = coarse[ci * 4U];
        rgba[gi * 4U + 1U] = coarse[ci * 4U + 1U];
        rgba[gi * 4U + 2U] = coarse[ci * 4U + 2U];
        rgba[gi * 4U + 3U] = 255U;
    }
}

/// The same tiled smooth fill, run on an RGBA raster that lives in a tiled
/// store (the out-of-core orthomosaic) instead of one whole-grid buffer.
///
/// A grid that fits one window is read into memory, filled by the global path
/// and written back, so it is byte-identical to fill_smooth_rgba_holes_tiled on
/// the same pixels. A larger grid takes the windowed path: the original-hole and
/// exterior masks are bit-packed (1/4 B per cell together), each window is read
/// from the store, filled, and only its interior's completed holes are patched
/// back, and the coarse fallback streams the grid in row bands. At no point is
/// the whole raster resident.
inline void fill_smooth_rgba_holes_store(TiledRasterStore<std::uint8_t>& store,
                                         const elevation::HoleFillOptions& options,
                                         int tile = kFillTileCells,
                                         int margin = kFillTileMargin) {
    const int width = store.grid().width;
    const int height = store.grid().height;
    if (width <= 0 || height <= 0 || store.channels() != 4) {
        throw ValueError("fill_smooth_rgba_holes_store: the store must be a non-empty RGBA grid");
    }
    if (tile <= 0 || margin < 0) {
        throw ValueError("fill_smooth_rgba_holes_store: tile must be positive, margin >= 0");
    }
    const std::size_t cells =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (width <= tile + 2 * margin && height <= tile + 2 * margin) {
        std::vector<std::uint8_t> rgba(cells * 4U);
        store.read_window(0, 0, width, height, std::uint8_t{0}, rgba.data());
        fill_smooth_rgba_holes_tiled(width, height, rgba, options, tile, margin);
        store.write_window(0, 0, width, height, rgba.data());
        return;
    }
    if (!options.region.empty()) {
        throw ValueError("fill_smooth_rgba_holes_store: a region mask is not supported");
    }

    // Rows are streamed in bands of this many rows.
    constexpr int kBandRows = 128;
    const auto for_each_band = [&](const auto& fn) {
        std::vector<std::uint8_t> band(static_cast<std::size_t>(width) *
                                       static_cast<std::size_t>(kBandRows) * 4U);
        for (int y0 = 0; y0 < height; y0 += kBandRows) {
            const int rows = std::min(kBandRows, height - y0);
            store.read_window(0, y0, width, rows, std::uint8_t{0}, band.data());
            fn(y0, rows, band);
        }
    };

    tiled_fill_detail::BitGrid orig_hole(width, height);
    for_each_band([&](int y0, int rows, const std::vector<std::uint8_t>& band) {
        for (int r = 0; r < rows; ++r) {
            for (int x = 0; x < width; ++x) {
                const std::size_t li = (static_cast<std::size_t>(r) *
                                            static_cast<std::size_t>(width) +
                                        static_cast<std::size_t>(x)) * 4U;
                if (band[li + 3U] == 0) {
                    orig_hole.set((static_cast<std::size_t>(y0) + static_cast<std::size_t>(r)) *
                                      static_cast<std::size_t>(width) +
                                  static_cast<std::size_t>(x));
                }
            }
        }
    });

    tiled_fill_detail::BitGrid exterior(width, height);
    if (options.interior_only) {
        std::vector<std::size_t> seeds;
        for (int x = 0; x < width; ++x) {
            for (const int y : {0, height - 1}) {
                const std::size_t i = static_cast<std::size_t>(y) *
                                          static_cast<std::size_t>(width) +
                                      static_cast<std::size_t>(x);
                if (orig_hole.get(i)) {
                    seeds.push_back(i);
                }
            }
        }
        for (int y = 0; y < height; ++y) {
            for (const int x : {0, width - 1}) {
                const std::size_t i = static_cast<std::size_t>(y) *
                                          static_cast<std::size_t>(width) +
                                      static_cast<std::size_t>(x);
                if (orig_hole.get(i)) {
                    seeds.push_back(i);
                }
            }
        }
        tiled_fill_detail::flood_from_seeds(width, height, orig_hole, seeds, exterior);
    }
    const auto fillable = [&](std::size_t i) {
        if (!orig_hole.get(i)) {
            return false;
        }
        return !options.interior_only || !exterior.get(i);
    };

    bool any_fillable = false;
    for (std::size_t i = 0; i < cells && !any_fillable; ++i) {
        any_fillable = fillable(i);
    }
    if (!any_fillable) {
        return;
    }

    elevation::HoleFillOptions window_opts = options;
    window_opts.interior_only = false;
    window_opts.region.clear();
    window_opts.max_distance = std::min(options.max_distance, static_cast<double>(margin));

    for (int ty0 = 0; ty0 < height; ty0 += tile) {
        const int ty1 = std::min(height, ty0 + tile);
        for (int tx0 = 0; tx0 < width; tx0 += tile) {
            const int tx1 = std::min(width, tx0 + tile);
            bool tile_has_hole = false;
            for (int y = ty0; y < ty1 && !tile_has_hole; ++y) {
                const std::size_t base = static_cast<std::size_t>(y) *
                                         static_cast<std::size_t>(width);
                for (int x = tx0; x < tx1; ++x) {
                    if (fillable(base + static_cast<std::size_t>(x))) {
                        tile_has_hole = true;
                        break;
                    }
                }
            }
            if (!tile_has_hole) {
                continue;
            }
            const int wx0 = std::max(0, tx0 - margin);
            const int wy0 = std::max(0, ty0 - margin);
            const int wx1 = std::min(width, tx1 + margin);
            const int wy1 = std::min(height, ty1 + margin);
            const int ww = wx1 - wx0;
            const int wh = wy1 - wy0;
            std::vector<std::uint8_t> window(static_cast<std::size_t>(ww) *
                                             static_cast<std::size_t>(wh) * 4U);
            store.read_window(wx0, wy0, ww, wh, std::uint8_t{0}, window.data());
            window_opts.region.assign(static_cast<std::size_t>(ww) *
                                          static_cast<std::size_t>(wh),
                                      0U);
            for (int y = 0; y < wh; ++y) {
                const std::size_t gbase = (static_cast<std::size_t>(wy0) +
                                           static_cast<std::size_t>(y)) *
                                              static_cast<std::size_t>(width) +
                                          static_cast<std::size_t>(wx0);
                const std::size_t wbase = static_cast<std::size_t>(y) *
                                          static_cast<std::size_t>(ww);
                for (int x = 0; x < ww; ++x) {
                    const std::size_t gi = gbase + static_cast<std::size_t>(x);
                    // A cell an earlier tile filled must look nodata again, or
                    // the window's distance transform would take it as data.
                    if (orig_hole.get(gi)) {
                        window[(wbase + static_cast<std::size_t>(x)) * 4U + 3U] = 0;
                    }
                    window_opts.region[wbase + static_cast<std::size_t>(x)] =
                        fillable(gi) ? 1U : 0U;
                }
            }
            fill_smooth_rgba_holes(ww, wh, window, window_opts);
            // Patch back only the tile's interior holes the window completed.
            const int tw = tx1 - tx0;
            const int th = ty1 - ty0;
            std::vector<std::uint8_t> interior(static_cast<std::size_t>(tw) *
                                               static_cast<std::size_t>(th) * 4U);
            store.read_window(tx0, ty0, tw, th, std::uint8_t{0}, interior.data());
            for (int y = ty0; y < ty1; ++y) {
                for (int x = tx0; x < tx1; ++x) {
                    const std::size_t gi = static_cast<std::size_t>(y) *
                                               static_cast<std::size_t>(width) +
                                           static_cast<std::size_t>(x);
                    if (!fillable(gi)) {
                        continue;
                    }
                    const std::size_t li = (static_cast<std::size_t>(y - wy0) *
                                                static_cast<std::size_t>(ww) +
                                            static_cast<std::size_t>(x - wx0)) * 4U;
                    if (window[li + 3U] != 255U) {
                        continue;
                    }
                    const std::size_t oi = (static_cast<std::size_t>(y - ty0) *
                                                static_cast<std::size_t>(tw) +
                                            static_cast<std::size_t>(x - tx0)) * 4U;
                    interior[oi] = window[li];
                    interior[oi + 1U] = window[li + 1U];
                    interior[oi + 2U] = window[li + 2U];
                    interior[oi + 3U] = 255U;
                }
            }
            store.write_window(tx0, ty0, tw, th, interior.data());
        }
    }

    // Anything still fillable belongs to a hole wider than a window (or with no
    // valid site inside it): complete it from a coarse level, streaming bands.
    bool any_left = false;
    for_each_band([&](int y0, int rows, const std::vector<std::uint8_t>& band) {
        for (int r = 0; r < rows && !any_left; ++r) {
            for (int x = 0; x < width; ++x) {
                const std::size_t gi = (static_cast<std::size_t>(y0) +
                                        static_cast<std::size_t>(r)) *
                                           static_cast<std::size_t>(width) +
                                       static_cast<std::size_t>(x);
                if (fillable(gi) &&
                    band[(static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
                          static_cast<std::size_t>(x)) * 4U + 3U] == 0) {
                    any_left = true;
                    break;
                }
            }
        }
    });
    if (!any_left) {
        return;
    }

    int factor = 1;
    while (static_cast<std::uint64_t>(
               (static_cast<std::uint64_t>(width) + static_cast<std::uint64_t>(factor) - 1U) /
               static_cast<std::uint64_t>(factor)) *
               ((static_cast<std::uint64_t>(height) + static_cast<std::uint64_t>(factor) - 1U) /
                static_cast<std::uint64_t>(factor)) >
           kFillStoreCoarseMaxCells) {
        ++factor;
    }
    const int cw = static_cast<int>(
        (static_cast<std::uint64_t>(width) + static_cast<std::uint64_t>(factor) - 1U) /
        static_cast<std::uint64_t>(factor));
    const int ch = static_cast<int>(
        (static_cast<std::uint64_t>(height) + static_cast<std::uint64_t>(factor) - 1U) /
        static_cast<std::uint64_t>(factor));
    const std::size_t ccells = static_cast<std::size_t>(cw) * static_cast<std::size_t>(ch);
    std::vector<std::uint8_t> coarse(ccells * 4U, 0U);
    std::vector<std::uint8_t> coarse_region(ccells, 0U);
    {
        std::vector<double> sum_r(ccells, 0.0);
        std::vector<double> sum_g(ccells, 0.0);
        std::vector<double> sum_b(ccells, 0.0);
        std::vector<std::uint32_t> count(ccells, 0U);
        for_each_band([&](int y0, int rows, const std::vector<std::uint8_t>& band) {
            for (int r = 0; r < rows; ++r) {
                const int y = y0 + r;
                const std::size_t crow = static_cast<std::size_t>(y / factor) *
                                         static_cast<std::size_t>(cw);
                for (int x = 0; x < width; ++x) {
                    const std::size_t gi = static_cast<std::size_t>(y) *
                                               static_cast<std::size_t>(width) +
                                           static_cast<std::size_t>(x);
                    const std::size_t li = (static_cast<std::size_t>(r) *
                                                static_cast<std::size_t>(width) +
                                            static_cast<std::size_t>(x)) * 4U;
                    const std::size_t ci = crow + static_cast<std::size_t>(x / factor);
                    if (fillable(gi) && band[li + 3U] == 0) {
                        coarse_region[ci] = 1U;
                    }
                    if (orig_hole.get(gi)) {
                        continue;
                    }
                    sum_r[ci] += static_cast<double>(band[li]);
                    sum_g[ci] += static_cast<double>(band[li + 1U]);
                    sum_b[ci] += static_cast<double>(band[li + 2U]);
                    ++count[ci];
                }
            }
        });
        for (std::size_t ci = 0; ci < ccells; ++ci) {
            if (count[ci] == 0U) {
                continue;
            }
            const double inv = 1.0 / static_cast<double>(count[ci]);
            coarse[ci * 4U] = static_cast<std::uint8_t>(std::lround(sum_r[ci] * inv));
            coarse[ci * 4U + 1U] = static_cast<std::uint8_t>(std::lround(sum_g[ci] * inv));
            coarse[ci * 4U + 2U] = static_cast<std::uint8_t>(std::lround(sum_b[ci] * inv));
            coarse[ci * 4U + 3U] = 255U;
        }
    }
    elevation::HoleFillOptions coarse_opts = options;
    coarse_opts.interior_only = false;
    coarse_opts.region = std::move(coarse_region);
    if (std::isfinite(coarse_opts.max_distance)) {
        coarse_opts.max_distance = coarse_opts.max_distance / static_cast<double>(factor);
    }
    fill_smooth_rgba_holes(cw, ch, coarse, coarse_opts);
    // Patch the coarse result into the remaining holes, band by band.
    std::vector<std::uint8_t> band(static_cast<std::size_t>(width) *
                                   static_cast<std::size_t>(kBandRows) * 4U);
    for (int y0 = 0; y0 < height; y0 += kBandRows) {
        const int rows = std::min(kBandRows, height - y0);
        store.read_window(0, y0, width, rows, std::uint8_t{0}, band.data());
        bool changed = false;
        for (int r = 0; r < rows; ++r) {
            const int y = y0 + r;
            for (int x = 0; x < width; ++x) {
                const std::size_t gi = static_cast<std::size_t>(y) *
                                           static_cast<std::size_t>(width) +
                                       static_cast<std::size_t>(x);
                const std::size_t li = (static_cast<std::size_t>(r) *
                                            static_cast<std::size_t>(width) +
                                        static_cast<std::size_t>(x)) * 4U;
                if (!fillable(gi) || band[li + 3U] != 0) {
                    continue;
                }
                const std::size_t ci = static_cast<std::size_t>(y / factor) *
                                           static_cast<std::size_t>(cw) +
                                       static_cast<std::size_t>(x / factor);
                if (coarse[ci * 4U + 3U] != 255U) {
                    continue;
                }
                band[li] = coarse[ci * 4U];
                band[li + 1U] = coarse[ci * 4U + 1U];
                band[li + 2U] = coarse[ci * 4U + 2U];
                band[li + 3U] = 255U;
                changed = true;
            }
        }
        if (changed) {
            store.write_window(0, y0, width, rows, band.data());
        }
    }
}

}  // namespace detail
}  // namespace ortho
}  // namespace alphashape

#endif  // ALPHASHAPE_COMMON_ALGORITHM_ORTHO_FILL_HOLES_DETAIL_HPP
