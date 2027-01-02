// Orthomosaic blending: see blend.hpp for the contract.

#include "common/algorithm/ortho/blend.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/ortho/blend_gpu.hpp"
#include "gpu/gpu.hpp"

namespace alphashape::ortho {
namespace {

/// Read tile `tile`'s validity at output cell (col, row). A cropped tile is
/// exactly "not valid" outside its box, which is the zero the full-grid layout
/// used to hold there.
bool tile_valid(const OrthoTile& tile, int col, int row) {
    return tile.contains(col, row) && tile.valid[tile.index(col, row)] != 0;
}

/// The tile's colour at output cell (col, row), 0 outside its crop.
std::uint8_t tile_rgb(const OrthoTile& tile, int col, int row, int channel) {
    return tile.contains(col, row)
               ? tile.rgb[tile.index(col, row) * 3 + static_cast<std::size_t>(channel)]
               : std::uint8_t{0};
}

/// The tile's score at output cell (col, row), 0 outside its crop.
float tile_score(const OrthoTile& tile, int col, int row) {
    return tile.contains(col, row) ? tile.score[tile.index(col, row)] : 0.0F;
}

/// True when the ghosting filter marked tile `t` deviant at (col, row). A mask
/// that is absent or the wrong size is treated as "not deviant".
bool tile_deviant(const std::vector<std::vector<std::uint8_t>>* avoid, std::size_t t,
                  const OrthoTile& tile, int col, int row) {
    if (avoid == nullptr || t >= avoid->size()) {
        return false;
    }
    const std::vector<std::uint8_t>& mask = (*avoid)[t];
    const std::size_t index = tile.index(col, row);
    return index < mask.size() && mask[index] != 0;
}

/// A single-channel float plane on the output grid (or a pyramid level of it).
struct Plane {
    int w = 0;
    int h = 0;
    platform::PageVector<float> v;

    float& at(int x, int y) { return v[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)]; }
    float at(int x, int y) const { return v[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)]; }
};

Plane make_plane(int w, int h, float fill = 0.0F) {
    Plane p;
    p.w = w;
    p.h = h;
    p.v.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), fill);
    return p;
}

/// 5-tap Gaussian [1,4,6,4,1]/16, separable, edges clamp.
Plane blur5(const Plane& in) {
    const float k[5] = {1.0F / 16.0F, 4.0F / 16.0F, 6.0F / 16.0F, 4.0F / 16.0F,
                        1.0F / 16.0F};
    Plane tmp = make_plane(in.w, in.h);
    // Each output row reads only its own input row, so the rows are independent.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < in.h; ++y) {
        for (int x = 0; x < in.w; ++x) {
            float acc = 0.0F;
            for (int m = -2; m <= 2; ++m) {
                acc += k[m + 2] * in.at(std::clamp(x + m, 0, in.w - 1), y);
            }
            tmp.at(x, y) = acc;
        }
    }
    Plane out = make_plane(in.w, in.h);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < in.h; ++y) {
        for (int x = 0; x < in.w; ++x) {
            float acc = 0.0F;
            for (int m = -2; m <= 2; ++m) {
                acc += k[m + 2] * tmp.at(x, std::clamp(y + m, 0, in.h - 1));
            }
            out.at(x, y) = acc;
        }
    }
    return out;
}

/// Blur then decimate by two: size ceil(w/2) x ceil(h/2).
Plane reduce(const Plane& in) {
    const Plane blurred = blur5(in);
    Plane out = make_plane((in.w + 1) / 2, (in.h + 1) / 2);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < out.h; ++y) {
        for (int x = 0; x < out.w; ++x) {
            out.at(x, y) = blurred.at(std::min(2 * x, in.w - 1), std::min(2 * y, in.h - 1));
        }
    }
    return out;
}

/// Bilinear resize to (dw, dh), edges clamp. Used as the pyramid expand: the
/// Laplacian is defined against this same operator, so collapse is exact.
///
/// The mapping is the "insertion" one (output i -> input i * in.w/dw), which is
/// the exact counterpoint to reduce() taking input sample 2*x for output x: expand
/// puts output x back at input x*2, so the pyramid levels stay pixel-aligned. A
/// half-pixel-aligned map here would leave the coarse levels shifted and the
/// Laplacian would carry real gradients instead of fine detail.
Plane resize(const Plane& in, int dw, int dh) {
    Plane out = make_plane(dw, dh);
    const double sx = static_cast<double>(in.w) / static_cast<double>(dw);
    const double sy = static_cast<double>(in.h) / static_cast<double>(dh);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < dh; ++y) {
        const double fy = static_cast<double>(y) * sy;
        const int y0 = static_cast<int>(std::floor(fy));
        const double ay = fy - static_cast<double>(y0);
        for (int x = 0; x < dw; ++x) {
            const double fx = static_cast<double>(x) * sx;
            const int x0 = static_cast<int>(std::floor(fx));
            const double ax = fx - static_cast<double>(x0);
            const int cx0 = std::clamp(x0, 0, in.w - 1);
            const int cx1 = std::clamp(x0 + 1, 0, in.w - 1);
            const int cy0 = std::clamp(y0, 0, in.h - 1);
            const int cy1 = std::clamp(y0 + 1, 0, in.h - 1);
            const double top = (1.0 - ax) * static_cast<double>(in.at(cx0, cy0)) +
                               ax * static_cast<double>(in.at(cx1, cy0));
            const double bot = (1.0 - ax) * static_cast<double>(in.at(cx0, cy1)) +
                               ax * static_cast<double>(in.at(cx1, cy1));
            out.at(x, y) = static_cast<float>((1.0 - ay) * top + ay * bot);
        }
    }
    return out;
}

/// The deepest depth a PINNED run is honoured at. It is level_count()'s own cap,
/// because that is the deepest depth any whole grid can have: a caller pinning
/// more than that could only ever be asking for a shallower real grid's operator,
/// and honouring it would pad a small window to an absurd plane.
constexpr int kMaxPinnedLevels = 6;

/// The size the pyramid plane is padded to along one axis: `size` rounded UP to a
/// multiple of 2^levels, and nothing more.
///
/// Two things depend on it for layout independence.
///
///  * reduce() halves a size to ceil(n/2) and resize() (the expand) maps output x
///    to input x * in.w/out.w. With an exact halving at every level that ratio is
///    exactly 1/2, so the expand puts a coarse sample where reduce() took it from.
///    With an odd size somewhere down the chain the ratio is, e.g., 63/125 instead
///    of 1/2, and the expand drifts by a fraction of a coarse cell that grows with
///    the distance from the plane's origin. How much depends on the plane's own
///    size, so the same cell came out differently in a whole grid and in a block
///    window of it (about half the covered pixels, diffusely).
///  * The plane's far edge is where the coarse levels clamp. A window that ends at
///    the output border must clamp at the SAME coarse cell the whole grid does,
///    which is the one the grid's own padded size ends at. Padding it further (to
///    some minimum size) puts replicated, blurred samples where the whole grid has
///    a clamp, and the last coarse cell's neighbourhood (up to 2^levels cells
///    from the border) then differs. So there is no minimum: the blurs and the
///    decimation are well defined on a plane of a single coarse cell.
int padded_extent(int size, int levels) {
    const int unit = 1 << levels;
    return ((std::max(size, 1) + unit - 1) / unit) * unit;
}

/// Number of pyramid levels: floor(log2(min(W,H)/8)), capped at 6.
int level_count(int width, int height) {
    const int m = std::min(width, height);
    int levels = 0;
    while ((m >> (levels + 1)) >= 8 && levels < 6) {
        ++levels;
    }
    // Also stop when a level would be a single pixel.
    int w = width, h = height;
    int cap = 0;
    while (w > 1 && h > 1) {
        w = (w + 1) / 2;
        h = (h + 1) / 2;
        ++cap;
    }
    return std::min(levels, cap);
}

std::vector<Plane> gaussian_pyramid(Plane base, int levels) {
    std::vector<Plane> pyramid;
    pyramid.push_back(std::move(base));
    for (int k = 0; k < levels; ++k) {
        pyramid.push_back(reduce(pyramid.back()));
    }
    return pyramid;
}

/// Mask (weight) pyramid. Level 0 is softened with one Gaussian pass: a plain
/// binary level-0 mask hard-switches the finest Laplacian detail at the seam,
/// which is exactly the step the spline exists to remove. The coarser levels
/// come from the usual blur-and-decimate.
std::vector<Plane> weight_pyramid(Plane base, int levels) {
    std::vector<Plane> pyramid;
    pyramid.push_back(blur5(base));
    for (int k = 0; k < levels; ++k) {
        pyramid.push_back(reduce(pyramid.back()));
    }
    return pyramid;
}

/// Laplacian pyramid: L_k = G_k - expand(G_{k+1}), top level is G_top.
std::vector<Plane> laplacian_pyramid(const std::vector<Plane>& gauss) {
    std::vector<Plane> laplacian;
    for (std::size_t k = 0; k + 1 < gauss.size(); ++k) {
        const Plane up = resize(gauss[k + 1], gauss[k].w, gauss[k].h);
        Plane l = make_plane(gauss[k].w, gauss[k].h);
        for (std::size_t i = 0; i < l.v.size(); ++i) {
            l.v[i] = gauss[k].v[i] - up.v[i];
        }
        laplacian.push_back(std::move(l));
    }
    laplacian.push_back(gauss.back());
    return laplacian;
}

/// Edge-replicate a plane's real `w` x `h` top-left region into the rest of its
/// allocation (`p.w` x `p.h`).
///
/// A window at the OUTPUT border is narrower than the pyramid depth needs, so
/// blend() pads it (see there). Replicating rather than leaving zeros makes every
/// 5-tap tap that leaves the real region read the same value blur5()'s own clamp
/// would, so a padded plane's blurs over the real region are the whole grid's:
/// the whole grid clamps at the same border, so it reads that value too.
void replicate_edges(Plane& p, int w, int h) {
    if (w <= 0 || h <= 0 || w > p.w || h > p.h || (p.w == w && p.h == h)) {
        return;
    }
    for (int row = 0; row < h; ++row) {
        const float edge = p.at(w - 1, row);
        for (int col = w; col < p.w; ++col) {
            p.at(col, row) = edge;
        }
    }
    for (int row = h; row < p.h; ++row) {
        const std::size_t src = static_cast<std::size_t>(h - 1) * static_cast<std::size_t>(p.w);
        const std::size_t dst = static_cast<std::size_t>(row) * static_cast<std::size_t>(p.w);
        std::copy_n(p.v.begin() + static_cast<std::ptrdiff_t>(src), p.w,
                    p.v.begin() + static_cast<std::ptrdiff_t>(dst));
    }
}

/// Grow valid colour outward into the invalid cells of `p`, one ring per pass,
/// COPYING the nearest valid colour (a distance-ordered flood) rather than
/// averaging neighbours. The Gaussian pyramid of a plane that is zero outside the
/// tile's footprint would drag the coarse levels toward zero near every validity
/// edge, leaving a dark halo along the seam. Extending the real colour outward
/// keeps the multiscale decomposition free of that artificial step.
///
/// The growth COPIES rather than averages on purpose. Averaging neighbours makes
/// every ring a box-filter of the previous ring, i.e. a low-pass filter: the
/// filled region becomes a progressively smoother, darker (or brighter) average
/// of the boundary colour, and the coarse Laplacian levels then carry that
/// synthesised low-frequency field into the mosaic as a soft multi-metre blob
/// with blurred texture inside. Copying the nearest valid colour introduces no
/// new value at all -- the extension is a piecewise-constant continuation of the
/// real colour, so the coarse levels see the real boundary value and nothing
/// invented. Deterministic: each pass only reads the previous pass's state, and
/// cells are visited in scan order.
///
/// `max_passes` bounds how far the growth may travel (< 0 = unbounded). The blend
/// passes the pyramid's own reach, which is what makes the operator local; see
/// the comment at the call site for why the bound matters to block-wise runs.
///
/// The implementation is a frontier flood (see detail::fill_invalid_sources): it
/// visits each cell a constant number of times instead of rescanning the whole
/// window once per ring, which is what made this the dominant cost of a blend.

}  // namespace

namespace detail {

// The original flood, kept verbatim as the oracle the frontier version is
// tested against. It rescans the whole window once per ring, so it is
// O(cells * passes); the frontier version below is O(cells).
void fill_invalid_reference(std::vector<float>& v, int w, int h,
                            const std::vector<std::uint8_t>& valid, int max_passes) {
    std::vector<std::uint8_t> known(valid.begin(), valid.end());
    std::vector<std::uint8_t> next = known;
    std::size_t remaining = 0;
    for (std::size_t i = 0; i < known.size(); ++i) {
        if (known[i] == 0) {
            ++remaining;
        }
    }
    int passes = 0;
    while (remaining > 0 && (max_passes < 0 || passes < max_passes)) {
        ++passes;
        bool progressed = false;
        for (int row = 0; row < h; ++row) {
            for (int col = 0; col < w; ++col) {
                const std::size_t cell =
                    static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                    static_cast<std::size_t>(col);
                if (known[cell] != 0) {
                    continue;
                }
                // Copy the first known 8-neighbour in a fixed scan order. A
                // deterministic tie-break (not an average) is what keeps the
                // extension from synthesising a new low-frequency value.
                bool found = false;
                float value = 0.0F;
                for (int dy = -1; dy <= 1 && !found; ++dy) {
                    for (int dx = -1; dx <= 1 && !found; ++dx) {
                        if (dx == 0 && dy == 0) {
                            continue;
                        }
                        const int nx = col + dx;
                        const int ny = row + dy;
                        if (nx < 0 || ny < 0 || nx >= w || ny >= h) {
                            continue;
                        }
                        const std::size_t nc =
                            static_cast<std::size_t>(ny) * static_cast<std::size_t>(w) +
                            static_cast<std::size_t>(nx);
                        if (known[nc] != 0) {
                            value = v[nc];
                            found = true;
                        }
                    }
                }
                if (found) {
                    v[cell] = value;
                    next[cell] = 1;
                    --remaining;
                    progressed = true;
                }
            }
        }
        if (!progressed) {
            break;  // nothing valid to extend from
        }
        known = next;
    }
}

// Frontier flood. Why it equals fill_invalid_reference, pass for pass:
//
//   * The reference's pass d fills an unknown cell iff some 8-neighbour was
//     known after pass d-1 (valid, or filled at a pass <= d-1). A cell filled at
//     a pass < d-1 has all its unknown neighbours filled at pass (that pass + 1)
//     -- it was already known then -- so the only unknown cells that can be
//     filled at pass d are the unknown neighbours of the cells filled at pass
//     d-1, i.e. of the frontier F(d-1). (For d = 1, F(0) is every valid cell.)
//   * The reference visits cells in ascending index order and reads the first
//     known neighbour in dy = -1..1, dx = -1..1 order. Known cells are never
//     rewritten, so the value read is that neighbour's final value. Processing
//     the candidates in ascending index order and recording the immediate
//     neighbour as the source reproduces both the tie-break and the value.
//   * A candidate always has a known neighbour before pass d (the frontier cell
//     that queued it), so every candidate is filled; the frontier is exactly the
//     set of cells filled at pass d.
//
// The result is a source index per cell: itself when valid, the immediate
// neighbour it copies from when filled, -1 when never filled. Applying
// out[c] = out[src[c]] in fill order (the order cells were filled) reproduces
// the reference for any plane, because a source is always known before the cell
// that reads it.
template <template <class> class Alloc>
std::vector<std::int32_t, Alloc<std::int32_t>> fill_sources_impl(
    const std::vector<std::uint8_t>& valid, int w, int h, int max_passes,
    std::vector<std::int32_t, Alloc<std::int32_t>>* order) {
    using Ints = std::vector<std::int32_t, Alloc<std::int32_t>>;
    using Sizes = std::vector<std::size_t, Alloc<std::size_t>>;
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    const std::size_t ws = static_cast<std::size_t>(w);
    Ints src(n, -1);
    // pass[i] = the pass at which cell i became known (0 = valid), -1 = unknown.
    Ints pass(n, -1);
    Sizes frontier;
    for (std::size_t i = 0; i < n; ++i) {
        if (valid[i] != 0) {
            src[i] = static_cast<std::int32_t>(i);
            pass[i] = 0;
            frontier.push_back(i);
        }
    }
    if (order != nullptr) {
        order->clear();
    }
    // queued[i] = the pass at which cell i was last added as a candidate, so a
    // cell reached from several frontier cells is queued once per pass.
    Ints queued(n, -1);
    Sizes candidates;
    Sizes next;
    int d = 0;
    while (!frontier.empty() && (max_passes < 0 || d < max_passes)) {
        ++d;
        candidates.clear();
        for (const std::size_t cell : frontier) {
            const int col = static_cast<int>(cell % ws);
            const int row = static_cast<int>(cell / ws);
            for (int dy = -1; dy <= 1; ++dy) {
                const int ny = row + dy;
                if (ny < 0 || ny >= h) {
                    continue;
                }
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) {
                        continue;
                    }
                    const int nx = col + dx;
                    if (nx < 0 || nx >= w) {
                        continue;
                    }
                    const std::size_t nc =
                        static_cast<std::size_t>(ny) * ws + static_cast<std::size_t>(nx);
                    if (pass[nc] == -1 && queued[nc] != d) {
                        queued[nc] = d;
                        candidates.push_back(nc);
                    }
                }
            }
        }
        // Ascending index order is the reference's scan order.
        std::sort(candidates.begin(), candidates.end());
        next.clear();
        for (const std::size_t cell : candidates) {
            const int col = static_cast<int>(cell % ws);
            const int row = static_cast<int>(cell / ws);
            std::size_t found = n;  // n = "no source"
            for (int dy = -1; dy <= 1 && found == n; ++dy) {
                const int ny = row + dy;
                if (ny < 0 || ny >= h) {
                    continue;
                }
                for (int dx = -1; dx <= 1 && found == n; ++dx) {
                    if (dx == 0 && dy == 0) {
                        continue;
                    }
                    const int nx = col + dx;
                    if (nx < 0 || nx >= w) {
                        continue;
                    }
                    const std::size_t nc =
                        static_cast<std::size_t>(ny) * ws + static_cast<std::size_t>(nx);
                    // Known BEFORE this pass: valid, or filled at an earlier pass.
                    if (pass[nc] >= 0 && pass[nc] < d) {
                        found = nc;
                    }
                }
            }
            if (found != n) {
                src[cell] = static_cast<std::int32_t>(found);
                pass[cell] = d;
                next.push_back(cell);
                if (order != nullptr) {
                    order->push_back(static_cast<std::int32_t>(cell));
                }
            }
        }
        frontier.swap(next);
    }
    return src;
}

std::vector<std::int32_t> fill_invalid_sources(const std::vector<std::uint8_t>& valid,
                                               int w, int h, int max_passes,
                                               std::vector<std::int32_t>* order) {
    return fill_sources_impl<std::allocator>(valid, w, h, max_passes, order);
}

platform::PageVector<std::int32_t> fill_invalid_sources_paged(
    const std::vector<std::uint8_t>& valid, int w, int h, int max_passes,
    platform::PageVector<std::int32_t>* order) {
    return fill_sources_impl<platform::PageBackedAllocator>(valid, w, h, max_passes, order);
}

void fill_invalid_frontier(std::vector<float>& v, int w, int h,
                           const std::vector<std::uint8_t>& valid, int max_passes) {
    std::vector<std::int32_t> order;
    const std::vector<std::int32_t> src =
        fill_invalid_sources(valid, w, h, max_passes, &order);
    for (const std::int32_t cell : order) {
        v[static_cast<std::size_t>(cell)] = v[static_cast<std::size_t>(src[static_cast<std::size_t>(cell)])];
    }
}

}  // namespace detail

OrthoMosaic blend(int width, int height, const std::vector<OrthoTile>& tiles,
                  const std::vector<std::int32_t>& labels, Blending mode,
                  int pyramid_levels,
                  const std::vector<std::vector<std::uint8_t>>* avoid, bool use_gpu) {
    OrthoMosaic out;
    out.width = width;
    out.height = height;
    const std::size_t cells =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    out.rgb.assign(cells * 3, 0);
    out.valid.assign(cells, 0);
    out.labels = labels;
    out.labels.resize(cells, -1);
    if (width <= 0 || height <= 0 || tiles.empty()) {
        return out;
    }

    if (mode == Blending::Disabled) {
        for (std::size_t cell = 0; cell < cells; ++cell) {
            const std::int32_t label = out.labels[cell];
            if (label < 0 || label >= static_cast<std::int32_t>(tiles.size())) {
                continue;
            }
            const OrthoTile& tile = tiles[static_cast<std::size_t>(label)];
            const int col = static_cast<int>(cell % static_cast<std::size_t>(width));
            const int row = static_cast<int>(cell / static_cast<std::size_t>(width));
            if (!tile_valid(tile, col, row)) {
                continue;
            }
            for (int c = 0; c < 3; ++c) {
                out.rgb[cell * 3 + static_cast<std::size_t>(c)] = tile_rgb(tile, col, row, c);
            }
            out.valid[cell] = 1;
        }
        return out;
    }

    if (mode == Blending::Average) {
        for (std::size_t cell = 0; cell < cells; ++cell) {
            const int col = static_cast<int>(cell % static_cast<std::size_t>(width));
            const int row = static_cast<int>(cell / static_cast<std::size_t>(width));
            std::size_t valid_count = 0;
            if (avoid != nullptr) {
                for (const OrthoTile& tile : tiles) {
                    if (tile_valid(tile, col, row)) {
                        ++valid_count;
                    }
                }
            }
            double weight_sum = 0.0;
            double acc[3] = {0.0, 0.0, 0.0};
            const auto accumulate = [&](bool skip_deviant) {
                for (std::size_t t = 0; t < tiles.size(); ++t) {
                    const OrthoTile& tile = tiles[t];
                    if (!tile_valid(tile, col, row)) {
                        continue;
                    }
                    if (skip_deviant && valid_count > 1 &&
                        tile_deviant(avoid, t, tile, col, row)) {
                        continue;
                    }
                    const double w =
                        std::max(static_cast<double>(tile_score(tile, col, row)), 1e-6);
                    weight_sum += w;
                    for (int c = 0; c < 3; ++c) {
                        acc[c] += w * static_cast<double>(tile_rgb(tile, col, row, c));
                    }
                }
            };
            accumulate(true);
            if (weight_sum <= 0.0 && valid_count > 0) {
                // No valid camera survived the deviant filter. With a lone
                // valid camera the filter is not applied at all, so this is
                // the "all valid tiles are deviant" case: excluding them would
                // punch a hole, so the average keeps them -- the same "never
                // create a hole" rule the seam filter follows.
                accumulate(false);
            }
            if (weight_sum <= 0.0) {
                continue;
            }
            for (int c = 0; c < 3; ++c) {
                const double value = acc[c] / weight_sum;
                out.rgb[cell * 3 + static_cast<std::size_t>(c)] =
                    static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0, 255.0)));
            }
            out.valid[cell] = 1;
        }
        return out;
    }

    // -- Mosaic: Burt & Adelson multiresolution spline ----------------------
    // Only tiles that label some cell participate.
    std::vector<char> used(tiles.size(), 0);
    for (std::size_t cell = 0; cell < cells; ++cell) {
        const std::int32_t label = out.labels[cell];
        if (label >= 0 && label < static_cast<std::int32_t>(tiles.size())) {
            const int col = static_cast<int>(cell % static_cast<std::size_t>(width));
            const int row = static_cast<int>(cell / static_cast<std::size_t>(width));
            if (tile_valid(tiles[static_cast<std::size_t>(label)], col, row)) {
                used[static_cast<std::size_t>(label)] = 1;
            }
        }
    }

    int levels = level_count(width, height);
    if (pyramid_levels >= 0) {
        // A pinned depth is applied AS GIVEN, even when this grid is too small
        // to carry it (see the padding below). Clamping it down to the grid's
        // own level_count() is what made an edge block -- a window truncated at
        // the output border, e.g. 464 cells where the others are 1152 -- blend
        // with one level less than every other block, which shows up as a
        // systematic step where that block meets its neighbour.
        //
        // A pin at or below what the grid itself carries is applied unchanged,
        // so a caller that pins the grid's own depth (every block-wise run on a
        // grid that is not at the level-count cap) stays byte-identical to the
        // automatic path.
        levels = std::min(pyramid_levels, kMaxPinnedLevels);
    }

    // A pinned depth the window is too small to carry on its own is still applied:
    // each plane is padded (edge-replicated from its last row/column) to a
    // multiple of 2^levels, which is all the decimation needs and exactly what the
    // whole grid pads to at the same border (see padded_extent).
    const int pad_w = padded_extent(width, levels);
    const int pad_h = padded_extent(height, levels);

    // Per-channel fused Laplacian pyramid. The masks partition the COVERED cells
    // (each covered cell has exactly one label), so sum_t G_k(mask_t) = G_k(1) = 1
    // only where the whole neighbourhood is covered. Near a validity boundary --
    // the edge of a camera's footprint, a hole, the block border -- the summed
    // mask is G_k(coverage) < 1, and the classic spline's collapse (which divides
    // by nothing) then attenuates the low frequencies by exactly that deficit.
    // That is a soft darkening of the coarse bands, up to the pyramid's own reach
    // (126 cells at the 6-level cap, ~3 m at 2.33 cm), which reads as a dark
    // blurry blob with the fine detail still present -- the reported smudge.
    //
    // The fix is to normalise each level by the coverage pyramid: the fused
    // Laplacian is divided by G_k(coverage) before the collapse, so a cell whose
    // neighbourhood is only partly covered is reconstructed from the covered
    // fraction instead of being scaled down by it. This is the standard
    // normalised-convolution correction for a multiband spline over a masked
    // domain; it is exact (identity) wherever coverage is 1, so a fully covered
    // interior is byte-identical to the unnormalised spline.
    std::vector<std::vector<Plane>> num(3);
    for (int c = 0; c < 3; ++c) {
        num[static_cast<std::size_t>(c)].reserve(static_cast<std::size_t>(levels) + 1);
        for (int k = 0; k <= levels; ++k) {
            const int lw = std::max(1, (pad_w + (1 << k) - 1) >> k);
            const int lh = std::max(1, (pad_h + (1 << k) - 1) >> k);
            num[static_cast<std::size_t>(c)].push_back(make_plane(lw, lh));
        }
    }
    // How far the colour may be grown into a tile's invalid cells: exactly the
    // blend's own reach at this depth, so the operator stays LOCAL -- a cell
    // farther than this is never read by any pyramid level. Unbounded growth is
    // not local: a filled value near the interior becomes an average of averages
    // reaching arbitrarily far across the plane, so the same interior cell gets a
    // slightly different value when the plane is a block window instead of the
    // whole grid, and blocked blending drifts from whole-grid blending.
    //
    // The growth is additionally clipped to leave the cells it cannot reach at
    // their initial zero. This mirrors what the whole-grid path does, since a
    // cell that far from any valid sample has no colour to contribute either way;
    // the difference between the two paths is then confined to the clamp-blurred
    // pyramid margins, which is all that is left once the pyramid planes are padded to a multiple of 2^levels
    // (see padded_extent): a window then blends its interior exactly as the whole grid does.
    const int fill_passes = pyramid_support_cells(levels);

    /// The plane's real region edge-replicated out to the padded size.
    const auto pad_plane = [pad_w, pad_h](Plane real) {
        if (real.w == pad_w && real.h == pad_h) {
            return real;
        }
        Plane padded = make_plane(pad_w, pad_h);
        for (int row = 0; row < real.h; ++row) {
            std::copy_n(real.v.begin() +
                            static_cast<std::ptrdiff_t>(static_cast<std::size_t>(row) *
                                                       static_cast<std::size_t>(real.w)),
                        real.w,
                        padded.v.begin() +
                            static_cast<std::ptrdiff_t>(static_cast<std::size_t>(row) *
                                                       static_cast<std::size_t>(pad_w)));
        }
        replicate_edges(padded, real.w, real.h);
        return padded;
    };

    // The coverage pyramid: the SAME operator the per-tile label masks use
    // (weight_pyramid), applied to sum_t mask_t. Because blur5 and reduce are
    // linear and the label masks partition the labelled cells, this equals
    // sum_t mask_t^k exactly at every level, so it is the exact per-level
    // denominator the collapse needs. A cell is covered here iff its label names
    // a tile that is valid there -- the same test the per-tile mask uses.
    Plane coverage = make_plane(width, height);
    for (std::size_t cell = 0; cell < cells; ++cell) {
        const std::int32_t label = out.labels[cell];
        if (label < 0 || label >= static_cast<std::int32_t>(tiles.size())) {
            continue;
        }
        const int col = static_cast<int>(cell % static_cast<std::size_t>(width));
        const int row = static_cast<int>(cell / static_cast<std::size_t>(width));
        if (tile_valid(tiles[static_cast<std::size_t>(label)], col, row)) {
            coverage.v[cell] = 1.0F;
        }
    }
    const std::vector<Plane> coverage_pyr =
        weight_pyramid(pad_plane(std::move(coverage)), levels);

    // Accumulates every used tile into `num`: on the device when `device` is set,
    // otherwise on the host. Either way `num` holds the fused levels afterwards.
    const auto accumulate_tiles = [&](GpuMosaicAccumulator* device) {
        // Reused across tiles, so the blend never holds one validity copy per camera.
        std::vector<std::uint8_t> scratch_mask(cells, 0);

        for (std::size_t t = 0; t < tiles.size(); ++t) {
            if (used[t] == 0) {
                continue;
            }
            const OrthoTile& tile = tiles[t];

            // Per-channel plane (the tile's colour over its valid area, zero
            // elsewhere) and the binary label mask, built at the REAL window size and
            // padded afterwards. The pyramid's blur reads across the tile's validity
            // edge, so the plane cannot be cropped to the tile box without changing
            // the result.
            std::vector<Plane> gauss_ch(3);
            for (int c = 0; c < 3; ++c) {
                gauss_ch[static_cast<std::size_t>(c)] = make_plane(width, height);
            }
            Plane mask = make_plane(width, height);
            // One reusable validity mask for fill_invalid(): rewritten over the
            // tile's crop each iteration and cleared afterwards, so the blend holds
            // no per-tile full-grid copy at all.
            std::vector<std::uint8_t>& tile_mask = scratch_mask;
            for (int row = tile.y0; row < tile.y0 + tile.height; ++row) {
                for (int col = tile.x0; col < tile.x0 + tile.width; ++col) {
                    const std::size_t buf = tile.index(col, row);
                    if (tile.valid[buf] == 0) {
                        continue;
                    }
                    const std::size_t cell = static_cast<std::size_t>(row) *
                                                 static_cast<std::size_t>(width) +
                                             static_cast<std::size_t>(col);
                    for (int c = 0; c < 3; ++c) {
                        gauss_ch[static_cast<std::size_t>(c)].v[cell] = static_cast<float>(
                            tile.rgb[buf * 3 + static_cast<std::size_t>(c)]);
                    }
                    tile_mask[cell] = 1;
                    if (out.labels[cell] == static_cast<std::int32_t>(t)) {
                        mask.v[cell] = 1.0F;
                    }
                }
            }

            std::vector<Plane> mask_pyr;
            if (device == nullptr) {
                mask_pyr = weight_pyramid(pad_plane(std::move(mask)), levels);
            }
            // The colour extension is the same flood for all three channels: resolve
            // the source cell and fill order once, then copy each channel's values in
            // that order. Sources are always known before the cell that reads them,
            // so out[c] = out[src[c]] in fill order is the per-channel flood exactly.
            platform::PageVector<std::int32_t> fill_order;
            const platform::PageVector<std::int32_t> fill_src = detail::fill_invalid_sources_paged(
                tile_mask, width, height, fill_passes, &fill_order);
            if (device != nullptr) {
                // Device path: extend each channel's colour in place, hand the three
                // planes and the label mask to the accumulator, which builds both
                // pyramids and fuses them on the device.
                for (int c = 0; c < 3; ++c) {
                    platform::PageVector<float>& plane = gauss_ch[static_cast<std::size_t>(c)].v;
                    for (const std::int32_t cell : fill_order) {
                        plane[static_cast<std::size_t>(cell)] =
                            plane[static_cast<std::size_t>(fill_src[static_cast<std::size_t>(cell)])];
                    }
                }
                device->add_tile({gauss_ch[0].v.data(), gauss_ch[1].v.data(), gauss_ch[2].v.data()},
                                 mask.v.data(), width, height);
            } else {
                // The three channels are independent: each reads its own gauss_ch[c] and
                // writes its own num[c], and mask_pyr / fill_order / fill_src are shared
                // read-only. Running them in parallel changes no arithmetic order, so the
                // result is byte-identical.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for (int c = 0; c < 3; ++c) {
                    // Extend the tile's colour into its invalid region before the
                    // pyramid, so the coarse levels see no artificial zero step at the
                    // validity edge (see fill_invalid).
                    Plane filled = gauss_ch[static_cast<std::size_t>(c)];
                    for (const std::int32_t cell : fill_order) {
                        filled.v[static_cast<std::size_t>(cell)] =
                            filled.v[static_cast<std::size_t>(fill_src[static_cast<std::size_t>(cell)])];
                    }
                    const std::vector<Plane> g_ch =
                        gaussian_pyramid(pad_plane(std::move(filled)), levels);
                    const std::vector<Plane> lap = laplacian_pyramid(g_ch);
                    for (int k = 0; k <= levels; ++k) {
                        Plane& acc = num[static_cast<std::size_t>(c)][static_cast<std::size_t>(k)];
                        const Plane& l = lap[static_cast<std::size_t>(k)];
                        const Plane& w = mask_pyr[static_cast<std::size_t>(k)];
                        // Rows are independent; each cell's sum is unchanged.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                        for (int y = 0; y < acc.h; ++y) {
                            const std::size_t row = static_cast<std::size_t>(y) *
                                                    static_cast<std::size_t>(acc.w);
                            for (int x = 0; x < acc.w; ++x) {
                                const std::size_t i = row + static_cast<std::size_t>(x);
                                acc.v[i] += l.v[i] * w.v[i];
                            }
                        }
                    }
                }
            }
            // Clear the reused mask over the same crop it was written across: a
            // stale 1 from this tile would look like real colour to the next tile's
            // fill_invalid().
            for (int row = tile.y0; row < tile.y0 + tile.height; ++row) {
                const std::ptrdiff_t start =
                    static_cast<std::ptrdiff_t>(static_cast<std::size_t>(row) *
                                                static_cast<std::size_t>(width) +
                                                static_cast<std::size_t>(tile.x0));
                std::fill_n(tile_mask.begin() + start, static_cast<std::ptrdiff_t>(tile.width),
                            std::uint8_t{0});
            }
        }
    };

    const bool device_wanted = use_gpu && blend_gpu_supported(width, height, mode);
    if (device_wanted) {
        // The device accumulates every tile and the levels come back once at the end,
        // so a failure part-way leaves `num` untouched and the host redoes the lot.
        const bool ok = gpu::with_fallback<bool>(
            "BuildOrthomosaic mosaic blend",
            [&]() {
                GpuMosaicAccumulator device(pad_w, pad_h, levels);
                accumulate_tiles(&device);
                std::vector<std::array<std::vector<float>, 3>> fused = device.download();
                for (int c = 0; c < 3; ++c) {
                    for (int k = 0; k <= levels; ++k) {
                        const std::vector<float>& level =
                            fused[static_cast<std::size_t>(k)][static_cast<std::size_t>(c)];
                        num[static_cast<std::size_t>(c)][static_cast<std::size_t>(k)].v.assign(
                            level.begin(), level.end());
                    }
                }
                return true;
            },
            [&]() {
                accumulate_tiles(nullptr);
                return false;
            });
        (void)ok;
    } else {
        accumulate_tiles(nullptr);
    }


    // Normalise each fused level by the coverage pyramid. The masks partition
    // only the covered cells, so the fused level is coverage_k * L_k(C) rather
    // than L_k(C); dividing by coverage_k recovers the true low-frequency content
    // and removes the boundary darkening. Where coverage is 1 (any fully covered
    // neighbourhood) the divisor is exactly 1, so the interior is byte-identical
    // to the unnormalised spline. The floor bounds the amplification at a cell
    // whose neighbourhood is almost entirely uncovered (a thin sliver, which the
    // output validity drops anyway) so round-off there cannot blow up; it is far
    // below the 0.3-0.5 coverage a real hole produces, so the smudge is fully
    // corrected.
    constexpr float kMinCoverage = 0.1F;
    for (int c = 0; c < 3; ++c) {
        for (int k = 0; k <= levels; ++k) {
            Plane& acc = num[static_cast<std::size_t>(c)][static_cast<std::size_t>(k)];
            const Plane& cov = coverage_pyr[static_cast<std::size_t>(k)];
            // Rows are independent; each cell's division is unchanged.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int y = 0; y < acc.h; ++y) {
                const std::size_t row = static_cast<std::size_t>(y) *
                                        static_cast<std::size_t>(acc.w);
                for (int x = 0; x < acc.w; ++x) {
                    const std::size_t i = row + static_cast<std::size_t>(x);
                    const float divisor = std::max(cov.v[i], kMinCoverage);
                    acc.v[i] /= divisor;
                }
            }
        }
    }

    // Collapse each channel pyramid: top level plus the resized coarser sum.
    std::vector<Plane> result(3);
    for (int c = 0; c < 3; ++c) {
        const std::vector<Plane>& n = num[static_cast<std::size_t>(c)];
        Plane cur = n[static_cast<std::size_t>(levels)];
        for (int k = levels - 1; k >= 0; --k) {
            const Plane& nk = n[static_cast<std::size_t>(k)];
            const Plane up = resize(cur, nk.w, nk.h);
            Plane sum = make_plane(nk.w, nk.h);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int y = 0; y < sum.h; ++y) {
                const std::size_t row = static_cast<std::size_t>(y) *
                                        static_cast<std::size_t>(sum.w);
                for (int x = 0; x < sum.w; ++x) {
                    const std::size_t i = row + static_cast<std::size_t>(x);
                    sum.v[i] = nk.v[i] + up.v[i];
                }
            }
            cur = std::move(sum);
        }
        result[static_cast<std::size_t>(c)] = std::move(cur);
    }

    // Copy the base level out (real cells only: the base plane may be padded)
    // and mark validity where any tile is valid.
    for (std::size_t cell = 0; cell < cells; ++cell) {
        const int col = static_cast<int>(cell % static_cast<std::size_t>(width));
        const int row = static_cast<int>(cell / static_cast<std::size_t>(width));
        bool valid = false;
        for (const OrthoTile& tile : tiles) {
            if (tile_valid(tile, col, row)) {
                valid = true;
                break;
            }
        }
        if (!valid) {
            continue;
        }
        const std::size_t plane_cell = static_cast<std::size_t>(row) *
                                           static_cast<std::size_t>(pad_w) +
                                       static_cast<std::size_t>(col);
        for (int c = 0; c < 3; ++c) {
            const double value =
                static_cast<double>(result[static_cast<std::size_t>(c)].v[plane_cell]);
            out.rgb[cell * 3 + static_cast<std::size_t>(c)] =
                static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0, 255.0)));
        }
        out.valid[cell] = 1;
    }
    return out;
}

std::vector<GeoRaster<std::uint16_t>> blend_bands(
    int width, int height, const std::vector<OrthoTile>& tiles,
    const std::vector<std::int32_t>& labels, Blending mode, int band_count,
    int pyramid_levels) {
    std::vector<GeoRaster<std::uint16_t>> out;
    if (band_count <= 0 || width <= 0 || height <= 0 || tiles.empty()) {
        return out;
    }
    const std::size_t cells =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    // The label field, padded to the grid exactly as blend() does, so a band
    // cell is decided by the same label the display cell was.
    std::vector<std::int32_t> cell_labels = labels;
    cell_labels.resize(cells, -1);

    out.resize(static_cast<std::size_t>(band_count));
    for (GeoRaster<std::uint16_t>& plane : out) {
        plane.grid.width = width;
        plane.grid.height = height;
        plane.channels = 1;
        plane.data.assign(cells, 0);
    }

    // A tile's band value at (col,row), 0 when the tile has no such band.
    const auto tile_band = [](const OrthoTile& tile, int col, int row, int band) -> double {
        if (band < 0 || static_cast<std::size_t>(band) >= tile.bands.size()) {
            return 0.0;
        }
        return static_cast<double>(tile.bands[static_cast<std::size_t>(band)][tile.index(col, row)]);
    };

    if (mode == Blending::Disabled) {
        for (std::size_t cell = 0; cell < cells; ++cell) {
            const std::int32_t label = cell_labels[cell];
            if (label < 0 || label >= static_cast<std::int32_t>(tiles.size())) {
                continue;
            }
            const OrthoTile& tile = tiles[static_cast<std::size_t>(label)];
            const int col = static_cast<int>(cell % static_cast<std::size_t>(width));
            const int row = static_cast<int>(cell / static_cast<std::size_t>(width));
            if (!tile_valid(tile, col, row)) {
                continue;
            }
            for (int b = 0; b < band_count; ++b) {
                out[static_cast<std::size_t>(b)].data[cell] = static_cast<std::uint16_t>(
                    std::lround(std::clamp(tile_band(tile, col, row, b), 0.0, 65535.0)));
            }
        }
        return out;
    }

    if (mode == Blending::Average) {
        for (std::size_t cell = 0; cell < cells; ++cell) {
            const int col = static_cast<int>(cell % static_cast<std::size_t>(width));
            const int row = static_cast<int>(cell / static_cast<std::size_t>(width));
            double weight_sum = 0.0;
            std::vector<double> acc(static_cast<std::size_t>(band_count), 0.0);
            for (const OrthoTile& tile : tiles) {
                if (!tile_valid(tile, col, row)) {
                    continue;
                }
                const double w = std::max(static_cast<double>(tile_score(tile, col, row)), 1e-6);
                weight_sum += w;
                for (int b = 0; b < band_count; ++b) {
                    acc[static_cast<std::size_t>(b)] += w * tile_band(tile, col, row, b);
                }
            }
            if (weight_sum <= 0.0) {
                continue;
            }
            for (int b = 0; b < band_count; ++b) {
                const double value = acc[static_cast<std::size_t>(b)] / weight_sum;
                out[static_cast<std::size_t>(b)].data[cell] = static_cast<std::uint16_t>(
                    std::lround(std::clamp(value, 0.0, 65535.0)));
            }
        }
        return out;
    }

    // -- Mosaic: the same multiresolution spline blend() applies to colour, run
    // once per band. The label masks, the coverage normalisation and the
    // pyramid depth are identical to the display pass, so a band cell is
    // blended from the same cameras with the same weights.
    std::vector<char> used(tiles.size(), 0);
    for (std::size_t cell = 0; cell < cells; ++cell) {
        const std::int32_t label = cell_labels[cell];
        if (label >= 0 && label < static_cast<std::int32_t>(tiles.size())) {
            const int col = static_cast<int>(cell % static_cast<std::size_t>(width));
            const int row = static_cast<int>(cell / static_cast<std::size_t>(width));
            if (tile_valid(tiles[static_cast<std::size_t>(label)], col, row)) {
                used[static_cast<std::size_t>(label)] = 1;
            }
        }
    }

    int levels = level_count(width, height);
    if (pyramid_levels >= 0) {
        levels = std::min(pyramid_levels, kMaxPinnedLevels);
    }
    const int pad_w = padded_extent(width, levels);
    const int pad_h = padded_extent(height, levels);

    const auto pad_plane = [pad_w, pad_h](Plane real) {
        if (real.w == pad_w && real.h == pad_h) {
            return real;
        }
        Plane padded = make_plane(pad_w, pad_h);
        for (int row = 0; row < real.h; ++row) {
            std::copy_n(real.v.begin() +
                            static_cast<std::ptrdiff_t>(static_cast<std::size_t>(row) *
                                                       static_cast<std::size_t>(real.w)),
                        real.w,
                        padded.v.begin() +
                            static_cast<std::ptrdiff_t>(static_cast<std::size_t>(row) *
                                                       static_cast<std::size_t>(pad_w)));
        }
        replicate_edges(padded, real.w, real.h);
        return padded;
    };

    // The coverage pyramid, identical to blend()'s: the exact per-level
    // denominator the collapse needs.
    Plane coverage = make_plane(width, height);
    for (std::size_t cell = 0; cell < cells; ++cell) {
        const std::int32_t label = cell_labels[cell];
        if (label < 0 || label >= static_cast<std::int32_t>(tiles.size())) {
            continue;
        }
        const int col = static_cast<int>(cell % static_cast<std::size_t>(width));
        const int row = static_cast<int>(cell / static_cast<std::size_t>(width));
        if (tile_valid(tiles[static_cast<std::size_t>(label)], col, row)) {
            coverage.v[cell] = 1.0F;
        }
    }
    const std::vector<Plane> coverage_pyr =
        weight_pyramid(pad_plane(std::move(coverage)), levels);
    const int fill_passes = pyramid_support_cells(levels);

    // Per-band fused Laplacian accumulators.
    std::vector<std::vector<Plane>> num(static_cast<std::size_t>(band_count));
    for (int b = 0; b < band_count; ++b) {
        std::vector<Plane>& acc = num[static_cast<std::size_t>(b)];
        acc.reserve(static_cast<std::size_t>(levels) + 1);
        for (int k = 0; k <= levels; ++k) {
            const int lw = std::max(1, (pad_w + (1 << k) - 1) >> k);
            const int lh = std::max(1, (pad_h + (1 << k) - 1) >> k);
            acc.push_back(make_plane(lw, lh));
        }
    }

    std::vector<std::uint8_t> scratch_mask(cells, 0);
    for (std::size_t t = 0; t < tiles.size(); ++t) {
        if (used[t] == 0) {
            continue;
        }
        const OrthoTile& tile = tiles[t];
        // The tile's label mask (shared by every band) and its per-band value
        // planes, built at the real window size and padded afterwards.
        Plane mask = make_plane(width, height);
        std::vector<Plane> band_planes(static_cast<std::size_t>(band_count));
        for (int b = 0; b < band_count; ++b) {
            band_planes[static_cast<std::size_t>(b)] = make_plane(width, height);
        }
        std::vector<std::uint8_t>& tile_mask = scratch_mask;
        for (int row = tile.y0; row < tile.y0 + tile.height; ++row) {
            for (int col = tile.x0; col < tile.x0 + tile.width; ++col) {
                const std::size_t buf = tile.index(col, row);
                if (tile.valid[buf] == 0) {
                    continue;
                }
                const std::size_t cell = static_cast<std::size_t>(row) *
                                             static_cast<std::size_t>(width) +
                                         static_cast<std::size_t>(col);
                for (int b = 0; b < band_count; ++b) {
                    band_planes[static_cast<std::size_t>(b)].v[cell] =
                        static_cast<float>(tile_band(tile, col, row, b));
                }
                tile_mask[cell] = 1;
                if (cell_labels[cell] == static_cast<std::int32_t>(t)) {
                    mask.v[cell] = 1.0F;
                }
            }
        }
        const std::vector<Plane> mask_pyr = weight_pyramid(pad_plane(std::move(mask)), levels);
        platform::PageVector<std::int32_t> fill_order;
        const platform::PageVector<std::int32_t> fill_src = detail::fill_invalid_sources_paged(
            tile_mask, width, height, fill_passes, &fill_order);
        for (int b = 0; b < band_count; ++b) {
            Plane filled = band_planes[static_cast<std::size_t>(b)];
            // Fill in pass order, so a cell's source is already filled.
            for (const std::int32_t cell : fill_order) {
                filled.v[static_cast<std::size_t>(cell)] =
                    filled.v[static_cast<std::size_t>(fill_src[static_cast<std::size_t>(cell)])];
            }
            const std::vector<Plane> g_ch = gaussian_pyramid(pad_plane(std::move(filled)), levels);
            const std::vector<Plane> lap = laplacian_pyramid(g_ch);
            for (int k = 0; k <= levels; ++k) {
                Plane& acc = num[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)];
                const Plane& l = lap[static_cast<std::size_t>(k)];
                const Plane& w = mask_pyr[static_cast<std::size_t>(k)];
                for (std::size_t i = 0; i < acc.v.size(); ++i) {
                    acc.v[i] += l.v[i] * w.v[i];
                }
            }
        }
        for (int row = tile.y0; row < tile.y0 + tile.height; ++row) {
            const std::ptrdiff_t start =
                static_cast<std::ptrdiff_t>(static_cast<std::size_t>(row) *
                                            static_cast<std::size_t>(width) +
                                            static_cast<std::size_t>(tile.x0));
            std::fill_n(tile_mask.begin() + start, static_cast<std::ptrdiff_t>(tile.width),
                        std::uint8_t{0});
        }
    }

    constexpr float kMinCoverage = 0.1F;
    for (int b = 0; b < band_count; ++b) {
        for (int k = 0; k <= levels; ++k) {
            Plane& acc = num[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)];
            const Plane& cov = coverage_pyr[static_cast<std::size_t>(k)];
            for (std::size_t i = 0; i < acc.v.size(); ++i) {
                acc.v[i] /= std::max(cov.v[i], kMinCoverage);
            }
        }
    }

    // Collapse each band pyramid and copy the base level out.
    for (int b = 0; b < band_count; ++b) {
        const std::vector<Plane>& n = num[static_cast<std::size_t>(b)];
        Plane cur = n[static_cast<std::size_t>(levels)];
        for (int k = levels - 1; k >= 0; --k) {
            const Plane& nk = n[static_cast<std::size_t>(k)];
            const Plane up = resize(cur, nk.w, nk.h);
            Plane sum = make_plane(nk.w, nk.h);
            for (std::size_t i = 0; i < sum.v.size(); ++i) {
                sum.v[i] = nk.v[i] + up.v[i];
            }
            cur = std::move(sum);
        }
        GeoRaster<std::uint16_t>& plane = out[static_cast<std::size_t>(b)];
        for (std::size_t cell = 0; cell < cells; ++cell) {
            const int col = static_cast<int>(cell % static_cast<std::size_t>(width));
            const int row = static_cast<int>(cell / static_cast<std::size_t>(width));
            bool valid = false;
            for (const OrthoTile& tile : tiles) {
                if (tile_valid(tile, col, row)) {
                    valid = true;
                    break;
                }
            }
            if (!valid) {
                continue;
            }
            const std::size_t plane_cell = static_cast<std::size_t>(row) *
                                               static_cast<std::size_t>(pad_w) +
                                           static_cast<std::size_t>(col);
            const double value = static_cast<double>(cur.v[plane_cell]);
            plane.data[cell] = static_cast<std::uint16_t>(
                std::lround(std::clamp(value, 0.0, 65535.0)));
        }
    }
    return out;
}

int pyramid_level_count(int width, int height) { return level_count(width, height); }

int pyramid_support_cells(int levels) {
    // Level k of the pyramid is a 5-tap Gaussian (radius 2) applied to a plane
    // that is 2^k times decimated relative to the output, so one blur at level k
    // moves information 2 * 2^k cells at output resolution. The Laplacian and the
    // collapse mirror the same stencil, hence the factor of two over the sum of
    // the per-level reaches.
    if (levels <= 0) {
        return 0;
    }
    const int capped = std::min(levels, 16);  // 2^16 cells is far past any grid
    return 2 * ((1 << capped) - 1);
}

Blending parse_blending(const std::string& text) {
    if (text == "mosaic") {
        return Blending::Mosaic;
    }
    if (text == "average") {
        return Blending::Average;
    }
    if (text == "disabled") {
        return Blending::Disabled;
    }
    throw ValueError("unknown blending mode \"" + text +
                     "\" (expected \"mosaic\", \"average\" or \"disabled\")");
}

std::string to_string(Blending mode) {
    switch (mode) {
        case Blending::Mosaic:
            return "mosaic";
        case Blending::Average:
            return "average";
        case Blending::Disabled:
            return "disabled";
    }
    return "mosaic";
}

}  // namespace alphashape::ortho
