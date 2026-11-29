// Orthomosaic blending: see blend.hpp for the contract.

#include "common/algorithm/ortho/blend.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include "base/utils/error.hpp"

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
    std::vector<float> v;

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

/// Bilinear resize of a CROP of a plane, using the FULL plane's ratios so the
/// arithmetic is bit-identical to resizing the whole plane and taking the crop.
///
/// `in` is the crop's level-k plane (its origin is `ox >> k`, `oy >> k` in the
/// full level-k grid). `full_w`/`full_h` are the full level-k plane's size, and
/// `dw`/`dh` the full level-(k-1) plane's size. Output cell (x, y) is the full
/// plane's cell (ox >> (k-1) + x, oy >> (k-1) + y); its source is the full
/// plane's `floor(global * sx)` with the same clamp, mapped back into the crop.
Plane resize_crop(const Plane& in, int full_w, int full_h, int dw, int dh, int ox, int oy) {
    Plane out = make_plane(dw, dh);
    const double sx = static_cast<double>(full_w) / static_cast<double>(dw);
    const double sy = static_cast<double>(full_h) / static_cast<double>(dh);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < dh; ++y) {
        const double fy = static_cast<double>(oy + y) * sy;
        const int y0 = static_cast<int>(std::floor(fy));
        const double ay = fy - static_cast<double>(y0);
        for (int x = 0; x < dw; ++x) {
            const double fx = static_cast<double>(ox + x) * sx;
            const int x0 = static_cast<int>(std::floor(fx));
            const double ax = fx - static_cast<double>(x0);
            const int cx0 = std::clamp(x0, 0, full_w - 1) - ox;
            const int cx1 = std::clamp(x0 + 1, 0, full_w - 1) - ox;
            const int cy0 = std::clamp(y0, 0, full_h - 1) - oy;
            const int cy1 = std::clamp(y0 + 1, 0, full_h - 1) - oy;
            const double top = (1.0 - ax) * static_cast<double>(in.at(cx0, cy0)) +
                               ax * static_cast<double>(in.at(cx1, cy0));
            const double bot = (1.0 - ax) * static_cast<double>(in.at(cx0, cy1)) +
                               ax * static_cast<double>(in.at(cx1, cy1));
            out.at(x, y) = static_cast<float>((1.0 - ay) * top + ay * bot);
        }
    }
    return out;
}

/// The cell count the deepest pyramid level must still hold. level_count()
/// stops before a level would decimate below this, so a grid that can carry
/// `levels` levels has min(width, height) >= kLevelMinCells << levels.
constexpr int kLevelMinCells = 8;

/// The deepest depth a PINNED run is honoured at. It is level_count()'s own cap,
/// because that is the deepest depth any whole grid can have: a caller pinning
/// more than that could only ever be asking for a shallower real grid's operator,
/// and honouring it would pad a small window to an absurd plane.
constexpr int kMaxPinnedLevels = 6;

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

/// Laplacian pyramid of a CROP of a plane. `gauss` holds the crop's Gaussian
/// levels (level k is the crop of the full level-k plane at origin
/// (ox >> k, oy >> k)); `full_w`/`full_h` are the full level-k plane's sizes.
/// The expand uses resize_crop, so each level's Laplacian is the full plane's
/// Laplacian over the crop, bit for bit.
std::vector<Plane> laplacian_pyramid_crop(const std::vector<Plane>& gauss,
                                          const std::vector<int>& full_w,
                                          const std::vector<int>& full_h, int ox, int oy) {
    std::vector<Plane> laplacian;
    for (std::size_t k = 0; k + 1 < gauss.size(); ++k) {
        const Plane up = resize_crop(gauss[k + 1], full_w[k + 1], full_h[k + 1], gauss[k].w,
                                     gauss[k].h, ox >> k, oy >> k);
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
std::vector<std::int32_t> fill_invalid_sources(const std::vector<std::uint8_t>& valid,
                                               int w, int h, int max_passes,
                                               std::vector<std::int32_t>* order) {
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    const std::size_t ws = static_cast<std::size_t>(w);
    std::vector<std::int32_t> src(n, -1);
    // pass[i] = the pass at which cell i became known (0 = valid), -1 = unknown.
    std::vector<std::int32_t> pass(n, -1);
    std::vector<std::size_t> frontier;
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
    std::vector<std::int32_t> queued(n, -1);
    std::vector<std::size_t> candidates;
    std::vector<std::size_t> next;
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
                  const std::vector<std::vector<std::uint8_t>>* avoid) {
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

    // A depth of `levels` decimates the finest plane down to
    // ceil(size / 2^levels) cells, and level_count()'s own rule is that every
    // level keeps at least kLevelMinCells across. A window smaller than that
    // cannot carry the depth, so it is PADDED (edge-replicated from its last
    // row/column) to the size the depth needs. This is what keeps an edge block
    // on the same operator as its neighbours: the depth is the whole grid's, and
    // the padding only supplies the cells the pyramid has to read.
    //
    // The replication is the clamp blur5() applies anyway: a window at the
    // output border has no cells past it and its border taps read the border
    // value, exactly as a replica does, so the levels inside the real region are
    // unchanged by extending the plane.
    const int pad_w = std::max(width, kLevelMinCells << levels);
    const int pad_h = std::max(height, kLevelMinCells << levels);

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
    // pyramid margins, which is the residual the block-wise test measures.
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

    // A tile contributes only within its labelled cells' bounding box grown by
    // the pyramid's reach: no level of its Laplacian or mask pyramid reads a
    // cell farther than that from a labelled cell, so the rest of the window is
    // dead weight. Build each tile's pyramids on a crop of the padded window
    // instead of the whole thing. The crop is grown by 3 * support + 16 (the
    // support is 2 * (2^levels - 1), so this is comfortably past the reach), its
    // origin is aligned to 2^levels so every level's decimation lands on the same
    // cells as the full plane's, and it is clamped to the padded window.
    //
    // The colour extension still runs on the FULL window: the flood's result at a
    // cell depends on the whole tile footprint, not just the crop, so cropping it
    // would change the bytes. It is linear-time now, so this is cheap; only the
    // pyramids (the expensive part) are cropped.
    const int crop_margin = 3 * pyramid_support_cells(levels) + 16;
    const int align = 1 << levels;

    // Reused across tiles: the tile's validity over the window, for the flood.
    std::vector<std::uint8_t> tile_mask(cells, 0);

    // The full padded plane's size at every level, so a crop's expand can use
    // the full plane's ratios (see resize_crop).
    std::vector<int> full_level_w(static_cast<std::size_t>(levels) + 1);
    std::vector<int> full_level_h(static_cast<std::size_t>(levels) + 1);
    for (int k = 0; k <= levels; ++k) {
        full_level_w[static_cast<std::size_t>(k)] = std::max(1, (pad_w + (1 << k) - 1) >> k);
        full_level_h[static_cast<std::size_t>(k)] = std::max(1, (pad_h + (1 << k) - 1) >> k);
    }

    for (std::size_t t = 0; t < tiles.size(); ++t) {
        if (used[t] == 0) {
            continue;
        }
        const OrthoTile& tile = tiles[t];

        // The tile's labelled cells' bounding box (the cells where this tile is
        // the winner). A used tile has at least one, but guard anyway.
        int lab_x0 = width;
        int lab_y0 = height;
        int lab_x1 = -1;
        int lab_y1 = -1;
        for (int row = tile.y0; row < tile.y0 + tile.height; ++row) {
            for (int col = tile.x0; col < tile.x0 + tile.width; ++col) {
                const std::size_t cell = static_cast<std::size_t>(row) *
                                             static_cast<std::size_t>(width) +
                                         static_cast<std::size_t>(col);
                if (out.labels[cell] == static_cast<std::int32_t>(t)) {
                    lab_x0 = std::min(lab_x0, col);
                    lab_y0 = std::min(lab_y0, row);
                    lab_x1 = std::max(lab_x1, col);
                    lab_y1 = std::max(lab_y1, row);
                }
            }
        }
        if (lab_x1 < 0) {
            continue;
        }

        // The crop box in the padded window, aligned and clamped. When the crop
        // would be most of the window, use the whole window: the bookkeeping is
        // not worth it and the full path is the reference.
        int cx0 = std::max(0, lab_x0 - crop_margin);
        int cy0 = std::max(0, lab_y0 - crop_margin);
        int cx1 = std::min(pad_w, lab_x1 + 1 + crop_margin);
        int cy1 = std::min(pad_h, lab_y1 + 1 + crop_margin);
        cx0 -= cx0 % align;
        cy0 -= cy0 % align;
        cx1 = std::min(pad_w, cx1 + ((align - cx1 % align) % align));
        cy1 = std::min(pad_h, cy1 + ((align - cy1 % align) % align));
        const int cw = cx1 - cx0;
        const int ch = cy1 - cy0;
        const bool full = (cw >= pad_w && ch >= pad_h) ||
                          (static_cast<long long>(cw) * ch * 100 >=
                           static_cast<long long>(pad_w) * pad_h * 60);
        const int ox = full ? 0 : cx0;
        const int oy = full ? 0 : cy0;
        const int pw = full ? pad_w : cw;
        const int ph = full ? pad_h : ch;
        // The crop's REAL region: the part of the crop inside the window. The
        // full plane's real region is the window, edge-replicated out to the
        // padded size; the crop must replicate from the same window edge, not
        // from its own crop edge, or the padding differs and the bytes drift.
        const int rw = std::min(pw, width - ox);
        const int rh = std::min(ph, height - oy);

        // The tile's colour over the FULL window (zero elsewhere) and its
        // validity, for the colour extension. The flood's result at a cell
        // depends on the whole footprint, so it runs on the window; the filled
        // planes are then cropped for the pyramids.
        std::vector<Plane> gauss_ch(3);
        for (int c = 0; c < 3; ++c) {
            gauss_ch[static_cast<std::size_t>(c)] = make_plane(width, height);
        }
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
            }
        }

        // The binary label mask, built at the crop's real size (it is only read
        // by the pyramid, which is cropped).
        Plane mask = make_plane(rw, rh);
        for (int row = oy; row < oy + rh; ++row) {
            for (int col = ox; col < ox + rw; ++col) {
                const std::size_t cell = static_cast<std::size_t>(row) *
                                             static_cast<std::size_t>(width) +
                                         static_cast<std::size_t>(col);
                if (out.labels[cell] == static_cast<std::int32_t>(t)) {
                    mask.v[static_cast<std::size_t>(row - oy) *
                               static_cast<std::size_t>(rw) +
                           static_cast<std::size_t>(col - ox)] = 1.0F;
                }
            }
        }

        // The crop's real region edge-replicated out to the padded size. The
        // crop is already the padded size when it is the whole window; a smaller
        // crop is padded to the same per-level sizes the full plane would have,
        // so the pyramid levels line up cell for cell.
        const auto pad_crop = [pw, ph](Plane real) {
            if (real.w == pw && real.h == ph) {
                return real;
            }
            Plane padded = make_plane(pw, ph);
            for (int row = 0; row < real.h; ++row) {
                std::copy_n(real.v.begin() +
                                static_cast<std::ptrdiff_t>(static_cast<std::size_t>(row) *
                                                           static_cast<std::size_t>(real.w)),
                            real.w,
                            padded.v.begin() +
                                static_cast<std::ptrdiff_t>(static_cast<std::size_t>(row) *
                                                           static_cast<std::size_t>(pw)));
            }
            replicate_edges(padded, real.w, real.h);
            return padded;
        };

        const std::vector<Plane> mask_pyr = weight_pyramid(pad_crop(std::move(mask)), levels);
        // The colour extension is the same flood for all three channels: resolve
        // the source cell and fill order once, then copy each channel's values in
        // that order. Sources are always known before the cell that reads them,
        // so out[c] = out[src[c]] in fill order is the per-channel flood exactly.
        std::vector<std::int32_t> fill_order;
        const std::vector<std::int32_t> fill_src =
            detail::fill_invalid_sources(tile_mask, width, height, fill_passes, &fill_order);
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
            // Crop the filled plane to the crop's real region, then pad it to the
            // full plane's per-level sizes.
            Plane cropped = make_plane(rw, rh);
            for (int row = 0; row < rh; ++row) {
                std::copy_n(filled.v.begin() +
                                static_cast<std::ptrdiff_t>(static_cast<std::size_t>(oy + row) *
                                                           static_cast<std::size_t>(width) +
                                                           static_cast<std::size_t>(ox)),
                            rw,
                            cropped.v.begin() +
                                static_cast<std::ptrdiff_t>(static_cast<std::size_t>(row) *
                                                           static_cast<std::size_t>(rw)));
            }
            const std::vector<Plane> g_ch =
                gaussian_pyramid(pad_crop(std::move(cropped)), levels);
            const std::vector<Plane> lap =
                laplacian_pyramid_crop(g_ch, full_level_w, full_level_h, ox, oy);
            for (int k = 0; k <= levels; ++k) {
                Plane& acc = num[static_cast<std::size_t>(c)][static_cast<std::size_t>(k)];
                const Plane& l = lap[static_cast<std::size_t>(k)];
                const Plane& w = mask_pyr[static_cast<std::size_t>(k)];
                // The crop's level-k origin in the full plane's level-k grid.
                const int lox = ox >> k;
                const int loy = oy >> k;
                // Rows are independent; each cell's sum is unchanged.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for (int y = 0; y < l.h; ++y) {
                    const int ay = loy + y;
                    if (ay < 0 || ay >= acc.h) {
                        continue;
                    }
                    const std::size_t acc_row = static_cast<std::size_t>(ay) *
                                                static_cast<std::size_t>(acc.w);
                    const std::size_t l_row = static_cast<std::size_t>(y) *
                                              static_cast<std::size_t>(l.w);
                    for (int x = 0; x < l.w; ++x) {
                        const int ax = lox + x;
                        if (ax < 0 || ax >= acc.w) {
                            continue;
                        }
                        const std::size_t ai = acc_row + static_cast<std::size_t>(ax);
                        const std::size_t li = l_row + static_cast<std::size_t>(x);
                        acc.v[ai] += l.v[li] * w.v[li];
                    }
                }
            }
        }
        // Clear the reused validity mask over the tile's crop: a stale 1 from
        // this tile would look like real colour to the next tile's flood.
        for (int row = tile.y0; row < tile.y0 + tile.height; ++row) {
            const std::ptrdiff_t start =
                static_cast<std::ptrdiff_t>(static_cast<std::size_t>(row) *
                                            static_cast<std::size_t>(width) +
                                            static_cast<std::size_t>(tile.x0));
            std::fill_n(tile_mask.begin() + start, static_cast<std::ptrdiff_t>(tile.width),
                        std::uint8_t{0});
        }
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
