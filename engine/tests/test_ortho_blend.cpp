// Mosaic blend: the linear-time colour extension and the whole blend must stay
// byte-identical to the implementation they replaced.
//
// Two oracles live here:
//   * detail::fill_invalid_reference -- the original per-ring rescan flood, kept
//     in the library so the frontier version can be compared against it.
//   * reference_blend_mosaic -- a verbatim copy of the Mosaic branch of blend()
//     as it stood before the speed work, so the optimised blend is pinned to it
//     byte for byte over random multi-tile layouts.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "base/utils/portable_rng.hpp"
#include "common/algorithm/ortho/blend.hpp"
#include "common/algorithm/ortho/orthorectify.hpp"

namespace alphashape {
namespace {

using ortho::Blending;
using ortho::OrthoMosaic;
using ortho::OrthoTile;

// ---------------------------------------------------------------------------
// reference_blend_mosaic: the Mosaic branch of blend() before the speed work,
// copied verbatim (only the namespace and the helper names differ). It is the
// byte-exact oracle the optimised blend is compared against.
// ---------------------------------------------------------------------------
namespace ref {

bool tile_valid(const OrthoTile& tile, int col, int row) {
    return tile.contains(col, row) && tile.valid[tile.index(col, row)] != 0;
}

struct Plane {
    int w = 0;
    int h = 0;
    std::vector<float> v;

    float& at(int x, int y) {
        return v[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                 static_cast<std::size_t>(x)];
    }
    float at(int x, int y) const {
        return v[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                 static_cast<std::size_t>(x)];
    }
};

Plane make_plane(int w, int h, float fill = 0.0F) {
    Plane p;
    p.w = w;
    p.h = h;
    p.v.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), fill);
    return p;
}

Plane blur5(const Plane& in) {
    const float k[5] = {1.0F / 16.0F, 4.0F / 16.0F, 6.0F / 16.0F, 4.0F / 16.0F,
                        1.0F / 16.0F};
    Plane tmp = make_plane(in.w, in.h);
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

Plane reduce(const Plane& in) {
    const Plane blurred = blur5(in);
    Plane out = make_plane((in.w + 1) / 2, (in.h + 1) / 2);
    for (int y = 0; y < out.h; ++y) {
        for (int x = 0; x < out.w; ++x) {
            out.at(x, y) = blurred.at(std::min(2 * x, in.w - 1), std::min(2 * y, in.h - 1));
        }
    }
    return out;
}

Plane resize(const Plane& in, int dw, int dh) {
    Plane out = make_plane(dw, dh);
    const double sx = static_cast<double>(in.w) / static_cast<double>(dw);
    const double sy = static_cast<double>(in.h) / static_cast<double>(dh);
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

constexpr int kLevelMinCells = 8;
constexpr int kMaxPinnedLevels = 6;

int level_count(int width, int height) {
    const int m = std::min(width, height);
    int levels = 0;
    while ((m >> (levels + 1)) >= 8 && levels < 6) {
        ++levels;
    }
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

std::vector<Plane> weight_pyramid(Plane base, int levels) {
    std::vector<Plane> pyramid;
    pyramid.push_back(blur5(base));
    for (int k = 0; k < levels; ++k) {
        pyramid.push_back(reduce(pyramid.back()));
    }
    return pyramid;
}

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

void fill_invalid(Plane& p, const std::vector<std::uint8_t>& valid, int max_passes) {
    const int w = p.w;
    const int h = p.h;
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
                            value = p.v[nc];
                            found = true;
                        }
                    }
                }
                if (found) {
                    p.v[cell] = value;
                    next[cell] = 1;
                    --remaining;
                    progressed = true;
                }
            }
        }
        if (!progressed) {
            break;
        }
        known = next;
    }
}

int pyramid_support_cells(int levels) {
    if (levels <= 0) {
        return 0;
    }
    const int capped = std::min(levels, 16);
    return 2 * ((1 << capped) - 1);
}

OrthoMosaic reference_blend_mosaic(int width, int height,
                                   const std::vector<OrthoTile>& tiles,
                                   const std::vector<std::int32_t>& labels,
                                   int pyramid_levels) {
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
        levels = std::min(pyramid_levels, kMaxPinnedLevels);
    }

    // Rounded up to a multiple of 2^levels, like the blend (see padded_extent there).
    const int pad_w = ((std::max(width, kLevelMinCells << levels) + (1 << levels) - 1) >> levels) << levels;
    const int pad_h = ((std::max(height, kLevelMinCells << levels) + (1 << levels) - 1) >> levels) << levels;

    std::vector<std::vector<Plane>> num(3);
    for (int c = 0; c < 3; ++c) {
        num[static_cast<std::size_t>(c)].reserve(static_cast<std::size_t>(levels) + 1);
        for (int k = 0; k <= levels; ++k) {
            const int lw = std::max(1, (pad_w + (1 << k) - 1) >> k);
            const int lh = std::max(1, (pad_h + (1 << k) - 1) >> k);
            num[static_cast<std::size_t>(c)].push_back(make_plane(lw, lh));
        }
    }
    const int fill_passes = pyramid_support_cells(levels);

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

    std::vector<std::uint8_t> scratch_mask(cells, 0);

    for (std::size_t t = 0; t < tiles.size(); ++t) {
        if (used[t] == 0) {
            continue;
        }
        const OrthoTile& tile = tiles[t];

        std::vector<Plane> gauss_ch(3);
        for (int c = 0; c < 3; ++c) {
            gauss_ch[static_cast<std::size_t>(c)] = make_plane(width, height);
        }
        Plane mask = make_plane(width, height);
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

        const std::vector<Plane> mask_pyr = weight_pyramid(pad_plane(std::move(mask)), levels);
        for (int c = 0; c < 3; ++c) {
            Plane filled = gauss_ch[static_cast<std::size_t>(c)];
            fill_invalid(filled, tile_mask, fill_passes);
            const std::vector<Plane> g_ch =
                gaussian_pyramid(pad_plane(std::move(filled)), levels);
            const std::vector<Plane> lap = laplacian_pyramid(g_ch);
            for (int k = 0; k <= levels; ++k) {
                Plane& acc = num[static_cast<std::size_t>(c)][static_cast<std::size_t>(k)];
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
    for (int c = 0; c < 3; ++c) {
        for (int k = 0; k <= levels; ++k) {
            Plane& acc = num[static_cast<std::size_t>(c)][static_cast<std::size_t>(k)];
            const Plane& cov = coverage_pyr[static_cast<std::size_t>(k)];
            for (std::size_t i = 0; i < acc.v.size(); ++i) {
                const float divisor = std::max(cov.v[i], kMinCoverage);
                acc.v[i] /= divisor;
            }
        }
    }

    std::vector<Plane> result(3);
    for (int c = 0; c < 3; ++c) {
        const std::vector<Plane>& n = num[static_cast<std::size_t>(c)];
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
        result[static_cast<std::size_t>(c)] = std::move(cur);
    }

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

}  // namespace ref

// ---------------------------------------------------------------------------
// fill_invalid: frontier == reference, bit-exact, over random masks.
// ---------------------------------------------------------------------------
TEST(OrthoBlend, FillInvalidFrontierMatchesReference) {
    std::mt19937 rng(0x5eed1234U);
    const int sizes[][2] = {{1, 1},  {2, 3},   {7, 5},   {16, 16}, {33, 17},
                            {64, 48}, {100, 37}, {128, 96}};
    const int densities[] = {0, 1, 5, 20, 50, 80, 100};  // percent valid
    const int passes[] = {0, 1, 5, 126, -1};
    for (const auto& size : sizes) {
        const int w = size[0];
        const int h = size[1];
        const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
        for (const int density : densities) {
            std::vector<std::uint8_t> valid(n, 0);
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint32_t roll = rng::uniform_below(rng, 99);
                valid[i] = roll < static_cast<std::uint32_t>(density) ? 1 : 0;
            }
            // A random float plane; the fill copies values, so any bits work.
            std::vector<float> base(n);
            for (std::size_t i = 0; i < n; ++i) {
                base[i] = static_cast<float>(rng::uniform_real(rng, -1000.0, 1000.0));
            }
            for (const int max_passes : passes) {
                std::vector<float> expected = base;
                ortho::detail::fill_invalid_reference(expected, w, h, valid, max_passes);
                std::vector<float> actual = base;
                ortho::detail::fill_invalid_frontier(actual, w, h, valid, max_passes);
                ASSERT_EQ(actual.size(), expected.size());
                for (std::size_t i = 0; i < n; ++i) {
                    // Bit-exact: compare the raw bits, not a tolerance.
                    ASSERT_EQ(std::memcmp(&actual[i], &expected[i], sizeof(float)), 0)
                        << "w=" << w << " h=" << h << " density=" << density
                        << " max_passes=" << max_passes << " cell=" << i;
                }
            }
        }
    }
}

// The source map must agree with the reference flood's own copy: applying
// out[c] = out[src[c]] in fill order reproduces the reference for a plane whose
// values are the cell indices (so a wrong source is visible as a wrong value).
TEST(OrthoBlend, FillInvalidSourcesMatchReference) {
    std::mt19937 rng(0xabcdef01U);
    const int sizes[][2] = {{9, 9}, {40, 23}, {64, 64}};
    const int densities[] = {3, 25, 60, 95};
    const int passes[] = {0, 1, 3, 126, -1};
    for (const auto& size : sizes) {
        const int w = size[0];
        const int h = size[1];
        const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
        for (const int density : densities) {
            std::vector<std::uint8_t> valid(n, 0);
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint32_t roll = rng::uniform_below(rng, 99);
                valid[i] = roll < static_cast<std::uint32_t>(density) ? 1 : 0;
            }
            std::vector<float> base(n);
            for (std::size_t i = 0; i < n; ++i) {
                base[i] = static_cast<float>(i);
            }
            for (const int max_passes : passes) {
                std::vector<float> expected = base;
                ortho::detail::fill_invalid_reference(expected, w, h, valid, max_passes);
                std::vector<std::int32_t> order;
                const std::vector<std::int32_t> src =
                    ortho::detail::fill_invalid_sources(valid, w, h, max_passes, &order);
                std::vector<float> actual = base;
                for (const std::int32_t cell : order) {
                    actual[static_cast<std::size_t>(cell)] =
                        actual[static_cast<std::size_t>(src[static_cast<std::size_t>(cell)])];
                }
                for (std::size_t i = 0; i < n; ++i) {
                    ASSERT_EQ(std::memcmp(&actual[i], &expected[i], sizeof(float)), 0)
                        << "w=" << w << " h=" << h << " density=" << density
                        << " max_passes=" << max_passes << " cell=" << i;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Mosaic golden: the optimised blend == the verbatim reference, byte for byte.
// ---------------------------------------------------------------------------

/// A random multi-tile layout: `tiles` cameras, each a random crop box inside the
/// window with a random valid footprint (holes included), random colours and
/// scores. Labels are assigned to a random valid tile per cell, with -1 holes.
struct RandomLayout {
    int width = 0;
    int height = 0;
    std::vector<OrthoTile> tiles;
    std::vector<std::int32_t> labels;
};

RandomLayout make_random_layout(int width, int height, int tile_count, int density,
                                std::uint32_t seed) {
    std::mt19937 rng(seed);
    RandomLayout layout;
    layout.width = width;
    layout.height = height;
    const std::size_t cells = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    layout.tiles.resize(static_cast<std::size_t>(tile_count));
    for (OrthoTile& tile : layout.tiles) {
        // A random crop box, sometimes touching an edge. Each draw is its own
        // statement so the draw order is the source's, not the compiler's.
        const std::uint32_t edge_x0 = rng::uniform_below(rng, 99);
        const int x0 = edge_x0 < 30 ? 0 : static_cast<int>(rng::index_below(rng, static_cast<std::size_t>(width)));
        const std::uint32_t edge_y0 = rng::uniform_below(rng, 99);
        const int y0 = edge_y0 < 30 ? 0 : static_cast<int>(rng::index_below(rng, static_cast<std::size_t>(height)));
        const std::uint32_t edge_x1 = rng::uniform_below(rng, 99);
        const int x1 = edge_x1 < 30
                           ? width
                           : std::min(width, x0 + 1 + static_cast<int>(rng::index_below(rng, static_cast<std::size_t>(width))));
        const std::uint32_t edge_y1 = rng::uniform_below(rng, 99);
        const int y1 = edge_y1 < 30
                           ? height
                           : std::min(height, y0 + 1 + static_cast<int>(rng::index_below(rng, static_cast<std::size_t>(height))));
        tile.x0 = std::min(x0, x1 - 1);
        tile.y0 = std::min(y0, y1 - 1);
        tile.width = std::max(1, x1 - tile.x0);
        tile.height = std::max(1, y1 - tile.y0);
        const std::size_t n =
            static_cast<std::size_t>(tile.width) * static_cast<std::size_t>(tile.height);
        tile.rgb.assign(n * 3, 0);
        tile.valid.assign(n, 0);
        tile.score.assign(n, 0.0F);
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint32_t roll = rng::uniform_below(rng, 99);
            const bool v = roll < static_cast<std::uint32_t>(density);
            tile.valid[i] = v ? 1 : 0;
            tile.score[i] = v ? static_cast<float>(rng::uniform_real(rng, 0.05, 1.0)) : 0.0F;
            for (int c = 0; c < 3; ++c) {
                tile.rgb[i * 3 + static_cast<std::size_t>(c)] =
                    static_cast<std::uint8_t>(rng::uniform_below(rng, 255));
            }
        }
    }
    // Labels: pick a random tile that is valid at the cell, else -1.
    layout.labels.assign(cells, -1);
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            const std::size_t cell = static_cast<std::size_t>(row) *
                                         static_cast<std::size_t>(width) +
                                     static_cast<std::size_t>(col);
            const std::uint32_t hole = rng::uniform_below(rng, 99);
            if (hole < 10) {
                continue;  // a -1 hole
            }
            std::vector<std::int32_t> candidates;
            for (std::size_t t = 0; t < layout.tiles.size(); ++t) {
                const OrthoTile& tile = layout.tiles[t];
                if (tile.contains(col, row) && tile.valid[tile.index(col, row)] != 0) {
                    candidates.push_back(static_cast<std::int32_t>(t));
                }
            }
            if (!candidates.empty()) {
                const std::size_t which = rng::index_below(rng, candidates.size());
                layout.labels[cell] = candidates[which];
            }
        }
    }
    return layout;
}

void expect_mosaic_equal(const OrthoMosaic& actual, const OrthoMosaic& expected,
                         const std::string& what) {
    ASSERT_EQ(actual.width, expected.width) << what;
    ASSERT_EQ(actual.height, expected.height) << what;
    ASSERT_EQ(actual.rgb.size(), expected.rgb.size()) << what;
    ASSERT_EQ(actual.valid.size(), expected.valid.size()) << what;
    ASSERT_EQ(actual.labels.size(), expected.labels.size()) << what;
    for (std::size_t i = 0; i < expected.rgb.size(); ++i) {
        ASSERT_EQ(actual.rgb[i], expected.rgb[i]) << what << " rgb cell " << i;
    }
    for (std::size_t i = 0; i < expected.valid.size(); ++i) {
        ASSERT_EQ(actual.valid[i], expected.valid[i]) << what << " valid cell " << i;
    }
    for (std::size_t i = 0; i < expected.labels.size(); ++i) {
        ASSERT_EQ(actual.labels[i], expected.labels[i]) << what << " label cell " << i;
    }
}

TEST(OrthoBlend, MosaicMatchesReferenceOnRandomLayouts) {
    struct Case {
        int w;
        int h;
        int tiles;
        int density;
        int levels;  // -1 = automatic
        std::uint32_t seed;
    };
    const Case cases[] = {
        {333, 251, 4, 70, -1, 1U},   // odd size, automatic depth
        {333, 251, 3, 55, 6, 2U},    // odd size, pinned deep on a small window
        {64, 64, 2, 90, 6, 3U},      // small window, pinned 6 (pads)
        {128, 96, 5, 40, -1, 4U},    // sparse, holes
        {200, 200, 6, 80, 3, 5U},    // pinned shallow
        {97, 61, 3, 100, -1, 6U},    // fully valid, odd
        {256, 128, 4, 15, -1, 7U},   // very sparse
        {40, 40, 2, 60, 0, 8U},      // zero levels
    };
    for (const Case& c : cases) {
        const RandomLayout layout =
            make_random_layout(c.w, c.h, c.tiles, c.density, c.seed);
        const OrthoMosaic expected = ref::reference_blend_mosaic(
            c.w, c.h, layout.tiles, layout.labels, c.levels);
        const OrthoMosaic actual =
            ortho::blend(c.w, c.h, layout.tiles, layout.labels, Blending::Mosaic, c.levels);
        expect_mosaic_equal(actual, expected,
                            "case " + std::to_string(c.w) + "x" + std::to_string(c.h) +
                                " tiles=" + std::to_string(c.tiles) +
                                " density=" + std::to_string(c.density) +
                                " levels=" + std::to_string(c.levels));
    }
}

// A layout with tiles at the window edges and a -1 hole band, pinned deep, to
// exercise the padding and the fill bound together.
TEST(OrthoBlend, MosaicMatchesReferenceWithEdgeTilesAndHoles) {
    constexpr int kW = 333;
    constexpr int kH = 251;
    const std::size_t cells = static_cast<std::size_t>(kW) * static_cast<std::size_t>(kH);
    std::vector<OrthoTile> tiles(3);
    // Tile 0: the left edge strip. Tile 1: the right edge strip. Tile 2: a
    // centred box that leaves a hole band between it and the strips.
    const int boxes[3][4] = {{0, 0, 120, kH}, {kW - 120, 0, 120, kH}, {140, 60, 60, 120}};
    std::mt19937 rng(99U);
    for (std::size_t t = 0; t < tiles.size(); ++t) {
        OrthoTile& tile = tiles[t];
        tile.x0 = boxes[t][0];
        tile.y0 = boxes[t][1];
        tile.width = boxes[t][2];
        tile.height = boxes[t][3];
        const std::size_t n =
            static_cast<std::size_t>(tile.width) * static_cast<std::size_t>(tile.height);
        tile.rgb.assign(n * 3, 0);
        tile.valid.assign(n, 0);
        tile.score.assign(n, 0.0F);
        for (std::size_t i = 0; i < n; ++i) {
            tile.valid[i] = 1;
            tile.score[i] = 1.0F;
            for (int c = 0; c < 3; ++c) {
                tile.rgb[i * 3 + static_cast<std::size_t>(c)] =
                    static_cast<std::uint8_t>(rng::uniform_below(rng, 255));
            }
        }
    }
    std::vector<std::int32_t> labels(cells, -1);
    for (int row = 0; row < kH; ++row) {
        for (int col = 0; col < kW; ++col) {
            const std::size_t cell = static_cast<std::size_t>(row) *
                                         static_cast<std::size_t>(kW) +
                                     static_cast<std::size_t>(col);
            if (col < 120) {
                labels[cell] = 0;
            } else if (col >= kW - 120) {
                labels[cell] = 1;
            } else if (col >= 140 && col < 200 && row >= 60 && row < 180) {
                labels[cell] = 2;
            }
        }
    }
    const OrthoMosaic expected = ref::reference_blend_mosaic(kW, kH, tiles, labels, 6);
    const OrthoMosaic actual = ortho::blend(kW, kH, tiles, labels, Blending::Mosaic, 6);
    expect_mosaic_equal(actual, expected, "edge tiles + holes, pinned 6");
}

// A block window must blend its interior exactly as the whole grid does: the
// pyramid planes are anchored to the global grid (window origin a multiple of
// 2^levels) and padded to a multiple of 2^levels, so the expand ratio is exactly
// 1/2 at every level whatever the window size. Sizes are deliberately not
// multiples of 64, which is what made the coarse levels drift before.
TEST(OrthoBlend, WindowInteriorMatchesWholeGrid) {
    constexpr int kW = 1000;
    constexpr int kH = 700;
    constexpr int kLevels = 6;
    const auto cell_index = [](int y, int w, int x) {
        return static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
               static_cast<std::size_t>(x);
    };
    const auto colour = [](int x, int y, int channel) {
        std::uint32_t h = static_cast<std::uint32_t>(x) * 73856093U ^
                          static_cast<std::uint32_t>(y) * 19349663U ^
                          static_cast<std::uint32_t>(channel) * 83492791U;
        h ^= h >> 13U;
        h *= 0x5bd1e995U;
        h ^= h >> 15U;
        const double smooth = 128.0 + 90.0 * std::sin(0.013 * x + channel) *
                                          std::cos(0.021 * y - channel);
        return static_cast<std::uint8_t>(std::clamp(smooth + static_cast<double>(h % 24U) - 12.0,
                                                    0.0, 255.0));
    };
    // Two overlapping photographs (different gains), labelled by a vertical seam
    // at global x = 520. The window carries the same tiles cropped to its box.
    const auto make_tiles = [&](int wx0, int wx1) {
        std::vector<OrthoTile> tiles(2);
        const int spans[2][2] = {{0, 700}, {350, kW}};
        for (int t = 0; t < 2; ++t) {
            const int x0 = std::max(spans[t][0], wx0);
            const int x1 = std::min(spans[t][1], wx1);
            OrthoTile& tile = tiles[static_cast<std::size_t>(t)];
            tile.camera = t;
            tile.x0 = x0 - wx0;
            tile.y0 = 0;
            tile.width = std::max(0, x1 - x0);
            tile.height = kH;
            const std::size_t n = cell_index(kH, tile.width, 0);
            tile.rgb.resize(n * 3);
            tile.valid.assign(n, 1);
            tile.score.assign(n, 1.0F);
            for (int y = 0; y < kH; ++y) {
                for (int x = 0; x < tile.width; ++x) {
                    const std::size_t i = cell_index(y, tile.width, x);
                    for (int c = 0; c < 3; ++c) {
                        const int v = colour(x + x0, y, c) + (t == 0 ? 0 : 25);
                        tile.rgb[i * 3 + static_cast<std::size_t>(c)] =
                            static_cast<std::uint8_t>(std::min(v, 255));
                    }
                }
            }
        }
        return tiles;
    };
    const auto make_labels = [&](int wx0, int wx1) {
        const int w = wx1 - wx0;
        std::vector<std::int32_t> labels(cell_index(kH, w, 0));
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < w; ++x) {
                labels[cell_index(y, w, x)] = (x + wx0) < 520 ? 0 : 1;
            }
        }
        return labels;
    };
    const OrthoMosaic whole = ortho::blend(kW, kH, make_tiles(0, kW), make_labels(0, kW),
                                           Blending::Mosaic, kLevels);
    // Windows whose origins are multiples of 64 and whose widths are not.
    const int origins[][2] = {{128, 771}, {192, 833}, {64, 1000}};
    for (const auto& span : origins) {
        const int wx0 = span[0];
        const int wx1 = span[1];
        const OrthoMosaic win = ortho::blend(wx1 - wx0, kH, make_tiles(wx0, wx1),
                                             make_labels(wx0, wx1), Blending::Mosaic, kLevels);
        // Interior: farther than 2 * support + slack from a window edge that is
        // not the grid's own border.
        const int margin = 2 * ortho::pyramid_support_cells(kLevels) + 16;
        const int lo = wx0 == 0 ? 0 : wx0 + margin;
        const int hi = wx1 == kW ? kW : wx1 - margin;
        ASSERT_LT(lo, hi);
        std::size_t differing = 0;
        for (int y = 0; y < kH; ++y) {
            for (int x = lo; x < hi; ++x) {
                for (std::size_t c = 0; c < 3; ++c) {
                    const std::size_t a = cell_index(y, kW, x) * 3 + c;
                    const std::size_t b =
                        cell_index(y, wx1 - wx0, x - wx0) * 3 + c;
                    differing += whole.rgb[a] != win.rgb[b] ? 1U : 0U;
                }
            }
        }
        EXPECT_EQ(differing, 0U) << "window [" << wx0 << ", " << wx1 << ") differs from the whole grid";
    }
}

}  // namespace
}  // namespace alphashape
