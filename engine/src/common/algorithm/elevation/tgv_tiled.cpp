#include "common/algorithm/elevation/tgv_tiled.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>

#include "base/utils/error.hpp"

namespace alphashape::elevation {
namespace {

std::size_t index_of(int width, int x, int y) {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
           static_cast<std::size_t>(x);
}

void validate_tiles(const TgvTileOptions& tiles) {
    if (tiles.tile < 16) {
        throw ValueError("tgv tile must be at least 16 cells (got " +
                         std::to_string(tiles.tile) + ")");
    }
    if (tiles.overlap < 0 || tiles.overlap > tiles.tile / 2) {
        throw ValueError("tgv overlap must be within [0, tile / 2] (got " +
                         std::to_string(tiles.overlap) + ")");
    }
}

/// Core boundaries splitting [0, n) into `count` nearly equal parts.
std::vector<int> split_points(int n, int count) {
    std::vector<int> points(static_cast<std::size_t>(count) + 1U);
    for (int i = 0; i <= count; ++i) {
        points[static_cast<std::size_t>(i)] = static_cast<int>(
            (static_cast<long long>(n) * i) / count);
    }
    return points;
}

/// Linear ramp weight of position `x` in a region [a, b) whose sides at
/// `ramp_lo` / `ramp_hi` are interior (blended) edges; 1 elsewhere.
double ramp_weight(int x, int a, int b, int ramp, bool lo_interior, bool hi_interior) {
    double w = 1.0;
    if (ramp > 0) {
        if (lo_interior) {
            w = std::min(w, (static_cast<double>(x - a) + 0.5) / static_cast<double>(ramp));
        }
        if (hi_interior) {
            w = std::min(w, (static_cast<double>(b - 1 - x) + 0.5) / static_cast<double>(ramp));
        }
    }
    return w;
}

/// Coarse solve of the whole grid; fills `coarse_u` (size cw*ch, in fine-cell
/// height units) and returns the dimensions via cw/ch/scale.
struct CoarseField {
    int width = 0;
    int height = 0;
    int scale = 1;
    std::vector<float> u;  // heights in fine-cell units
};

bool coarse_solve(int width, int height, const std::vector<float>& f,
                  const std::vector<float>& confidence, const TgvOptions& options,
                  const TgvTileOptions& tiles, CoarseField& coarse, TgvResult& accumulated) {
    int scale = std::max((width + tiles.tile - 1) / tiles.tile,
                         (height + tiles.tile - 1) / tiles.tile);
    // Keep at least two coarse cells along each axis.
    while (scale > 1 && (width / scale < 2 || height / scale < 2)) {
        --scale;
    }
    if (scale < 2) {
        return false;
    }
    const int cw = (width + scale - 1) / scale;
    const int ch = (height + scale - 1) / scale;
    std::vector<float> cf(static_cast<std::size_t>(cw) * static_cast<std::size_t>(ch), 0.0F);
    std::vector<float> cc(cf.size(), 0.0F);
    for (int cy = 0; cy < ch; ++cy) {
        for (int cx = 0; cx < cw; ++cx) {
            double sum_cf = 0.0;
            double sum_c = 0.0;
            int count = 0;
            for (int y = cy * scale; y < std::min(height, (cy + 1) * scale); ++y) {
                for (int x = cx * scale; x < std::min(width, (cx + 1) * scale); ++x) {
                    ++count;
                    const double c = static_cast<double>(confidence[index_of(width, x, y)]);
                    if (c > 0.0) {
                        sum_c += c;
                        sum_cf += c * static_cast<double>(f[index_of(width, x, y)]);
                    }
                }
            }
            const std::size_t o = index_of(cw, cx, cy);
            if (sum_c > 0.0) {
                // Heights in COARSE-cell units, so slopes stay dimensionless.
                cf[o] = static_cast<float>(sum_cf / sum_c / static_cast<double>(scale));
                cc[o] = static_cast<float>(sum_c / static_cast<double>(count));
            }
        }
    }
    std::vector<float> cu;
    const TgvResult result = tgv2_denoise(cw, ch, cf, cc, cu, options);
    accumulated.iterations += result.iterations;
    accumulated.converged = accumulated.converged && result.converged;
    accumulated.primal_energy += result.primal_energy;
    coarse.width = cw;
    coarse.height = ch;
    coarse.scale = scale;
    coarse.u.resize(cu.size());
    for (std::size_t i = 0; i < cu.size(); ++i) {
        coarse.u[i] = cu[i] * static_cast<float>(scale);
    }
    return true;
}

/// Bilinear sample of the coarse field at the fine cell (x, y).
float coarse_sample(const CoarseField& coarse, int x, int y) {
    const double s = static_cast<double>(coarse.scale);
    const double fx = std::clamp((static_cast<double>(x) + 0.5) / s - 0.5, 0.0,
                                 static_cast<double>(coarse.width - 1));
    const double fy = std::clamp((static_cast<double>(y) + 0.5) / s - 0.5, 0.0,
                                 static_cast<double>(coarse.height - 1));
    const int x0 = static_cast<int>(std::floor(fx));
    const int y0 = static_cast<int>(std::floor(fy));
    const int x1 = std::min(x0 + 1, coarse.width - 1);
    const int y1 = std::min(y0 + 1, coarse.height - 1);
    const double tx = fx - static_cast<double>(x0);
    const double ty = fy - static_cast<double>(y0);
    const double top = (1.0 - tx) * static_cast<double>(coarse.u[index_of(coarse.width, x0, y0)]) +
                       tx * static_cast<double>(coarse.u[index_of(coarse.width, x1, y0)]);
    const double bottom =
        (1.0 - tx) * static_cast<double>(coarse.u[index_of(coarse.width, x0, y1)]) +
        tx * static_cast<double>(coarse.u[index_of(coarse.width, x1, y1)]);
    return static_cast<float>((1.0 - ty) * top + ty * bottom);
}

}  // namespace

bool tgv_needs_tiling(int width, int height, const TgvTileOptions& tiles) {
    return width > tiles.tile || height > tiles.tile;
}

TgvResult tgv2_denoise_tiled(int width, int height, const std::vector<float>& f,
                             const std::vector<float>& confidence, std::vector<float>& u,
                             const TgvOptions& options, const TgvTileOptions& tiles) {
    validate_tiles(tiles);
    if (!tgv_needs_tiling(width, height, tiles)) {
        return tgv2_denoise(width, height, f, confidence, u, options);
    }
    const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (width < 2 || height < 2 || f.size() != count || confidence.size() != count) {
        throw ValueError("tgv2_denoise_tiled: grid and array sizes disagree");
    }
    bool any_positive = false;
    double sum_f = 0.0;
    std::size_t observed = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (confidence[i] < 0.0F) {
            throw ValueError("tgv2_denoise_tiled: confidence must be non-negative");
        }
        if (confidence[i] > 0.0F) {
            any_positive = true;
            sum_f += static_cast<double>(f[i]);
            ++observed;
        }
    }
    if (!any_positive) {
        throw ValueError("tgv2_denoise_tiled: all confidences are zero");
    }
    const float mean_f = static_cast<float>(sum_f / static_cast<double>(observed));

    TgvResult total;
    total.converged = true;
    const bool warm_from_caller = u.size() == count;
    CoarseField coarse;
    bool have_coarse = false;
    if (!warm_from_caller && tiles.coarse_solve) {
        have_coarse = coarse_solve(width, height, f, confidence, options, tiles, coarse, total);
    }

    const int nx = (width + tiles.tile - 1) / tiles.tile;
    const int ny = (height + tiles.tile - 1) / tiles.tile;
    const std::vector<int> xs = split_points(width, nx);
    const std::vector<int> ys = split_points(height, ny);
    const int ramp = 2 * tiles.overlap;

    // Blend accumulator: `u` itself holds the weighted sum. The tiles form a
    // product grid and the ramp weight is separable, so the weight total at a
    // cell is the product of two 1-D totals -- no full-size weight field.
    std::vector<float> accum;
    std::vector<float>& sum_out = warm_from_caller ? accum : u;
    sum_out.assign(count, 0.0F);
    std::vector<double> total_x(static_cast<std::size_t>(width), 0.0);
    std::vector<double> total_y(static_cast<std::size_t>(height), 0.0);
    for (int tx = 0; tx < nx; ++tx) {
        const int a = std::max(0, xs[static_cast<std::size_t>(tx)] - tiles.overlap);
        const int b = std::min(width, xs[static_cast<std::size_t>(tx) + 1U] + tiles.overlap);
        for (int x = a; x < b; ++x) {
            total_x[static_cast<std::size_t>(x)] +=
                ramp_weight(x - a, 0, b - a, ramp, a > 0, b < width);
        }
    }
    for (int ty = 0; ty < ny; ++ty) {
        const int a = std::max(0, ys[static_cast<std::size_t>(ty)] - tiles.overlap);
        const int b = std::min(height, ys[static_cast<std::size_t>(ty) + 1U] + tiles.overlap);
        for (int y = a; y < b; ++y) {
            total_y[static_cast<std::size_t>(y)] +=
                ramp_weight(y - a, 0, b - a, ramp, a > 0, b < height);
        }
    }

    for (int ty = 0; ty < ny; ++ty) {
        for (int tx = 0; tx < nx; ++tx) {
            const int x0 = std::max(0, xs[static_cast<std::size_t>(tx)] - tiles.overlap);
            const int x1 = std::min(width, xs[static_cast<std::size_t>(tx) + 1U] + tiles.overlap);
            const int y0 = std::max(0, ys[static_cast<std::size_t>(ty)] - tiles.overlap);
            const int y1 = std::min(height, ys[static_cast<std::size_t>(ty) + 1U] + tiles.overlap);
            const int tw = x1 - x0;
            const int th = y1 - y0;
            const std::size_t tcount = static_cast<std::size_t>(tw) * static_cast<std::size_t>(th);
            std::vector<float> tf(tcount, 0.0F);
            std::vector<float> tc(tcount, 0.0F);
            std::vector<float> tu(tcount, 0.0F);
            bool tile_observed = false;
            for (int y = 0; y < th; ++y) {
                for (int x = 0; x < tw; ++x) {
                    const std::size_t src = index_of(width, x0 + x, y0 + y);
                    const std::size_t dst = index_of(tw, x, y);
                    tc[dst] = confidence[src];
                    if (confidence[src] > 0.0F) {
                        tf[dst] = f[src];
                        tile_observed = true;
                    }
                }
            }
            // Initial guess. A tile with observations starts exactly as the
            // untiled solver does (data where observed, the mean elsewhere), so
            // its convex solve reaches the untiled minimum; seeding it from the
            // coarse field instead makes the per-iteration change small at once
            // and the relative stopping rule fires before the fine detail is
            // recovered (measured 3.9e-3 of the range, versus 8e-8 from the
            // data). A tile with no observation at all has no data to start
            // from, so it takes the coarse global solution -- the low-frequency
            // shape a tile cannot see on its own, and the reason the coarse
            // solve exists.
            for (int y = 0; y < th; ++y) {
                for (int x = 0; x < tw; ++x) {
                    const std::size_t src = index_of(width, x0 + x, y0 + y);
                    const std::size_t dst = index_of(tw, x, y);
                    if (warm_from_caller) {
                        tu[dst] = u[src];
                    } else if (tile_observed) {
                        tu[dst] = confidence[src] > 0.0F ? f[src] : mean_f;
                    } else if (have_coarse) {
                        tu[dst] = coarse_sample(coarse, x0 + x, y0 + y);
                    } else {
                        tu[dst] = mean_f;
                    }
                }
            }
            if (tile_observed) {
                const TgvResult result = tgv2_denoise(tw, th, tf, tc, tu, options);
                total.iterations += result.iterations;
                total.converged = total.converged && result.converged;
                total.primal_energy += result.primal_energy;
            }
            // A tile with no observation keeps its warm start (the coarse
            // solution, or the mean height).
            const bool lo_x = x0 > 0;
            const bool hi_x = x1 < width;
            const bool lo_y = y0 > 0;
            const bool hi_y = y1 < height;
            for (int y = 0; y < th; ++y) {
                const double wy = ramp_weight(y, 0, th, ramp, lo_y, hi_y);
                for (int x = 0; x < tw; ++x) {
                    const double w = wy * ramp_weight(x, 0, tw, ramp, lo_x, hi_x);
                    const std::size_t dst = index_of(width, x0 + x, y0 + y);
                    sum_out[dst] += static_cast<float>(w * static_cast<double>(tu[index_of(tw, x, y)]));
                }
            }
        }
    }

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t i = index_of(width, x, y);
            const double w = total_x[static_cast<std::size_t>(x)] * total_y[static_cast<std::size_t>(y)];
            u[i] = w > 0.0 ? static_cast<float>(static_cast<double>(sum_out[i]) / w) : mean_f;
        }
    }
    return total;
}

}  // namespace alphashape::elevation
