#include "common/algorithm/stereo/tiled_patch_match.hpp"

#include <algorithm>
#include <limits>
#include <cstddef>
#include <cstdint>

#include "base/utils/error.hpp"

namespace alphashape::stereo {
namespace {

std::size_t si(int v) { return static_cast<std::size_t>(v); }

/// Pyramid levels of the whole-image search, and the iterations of each,
/// coarsest first.
std::vector<int> whole_plan(int width, int height, const PatchMatchOptions& options) {
    return patch_match_iteration_plan(width, height, options);
}

int round_up(int value, int multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

}  // namespace

bool patch_match_tiling_supported(const PMView& reference) {
    return reference.image != nullptr && reference.calibration.type == CameraType::Frame;
}

std::vector<TileRect> plan_patch_match_tiles(int width, int height, int tile) {
    if (tile <= 0) {
        throw ValueError("plan_patch_match_tiles: tile must be positive");
    }
    std::vector<TileRect> out;
    for (int y = 0; y < height; y += tile) {
        for (int x = 0; x < width; x += tile) {
            out.push_back(TileRect{x, y, std::min(x + tile, width), std::min(y + tile, height)});
        }
    }
    return out;
}

int patch_match_tile_halo(int width, int height, const PatchMatchOptions& options) {
    const std::vector<int> plan = whole_plan(width, height, options);
    // plan is coarsest first; level k from the finest reduces the image by 2^k,
    // so a reach of R pixels there is R * 2^k at the reference resolution.
    int reach = 0;
    const int levels = static_cast<int>(plan.size());
    for (int level = 0; level < levels; ++level) {
        const int from_finest = levels - 1 - level;
        reach += 3 * 2 * std::max(plan[si(level)], 0) * (1 << from_finest);
    }
    const int window = options.window_radius * options.window_step + 2;
    // A multiple of the coarsest reduction keeps the crop's edge on the grid.
    return round_up(window + reach, 1 << std::max(levels - 1, 0));
}

PatchMatchTile::PatchMatchTile(const PMView& reference, const TileRect& core,
                               const PatchMatchOptions& options)
    : core_(core) {
    if (!patch_match_tiling_supported(reference)) {
        throw ValueError("PatchMatchTile: only a frame camera can be searched in tiles");
    }
    const int width = reference.image->width();
    const int height = reference.image->height();
    if (core.x0 < 0 || core.y0 < 0 || core.x1 > width || core.y1 > height ||
        core.width() <= 0 || core.height() <= 0) {
        throw ValueError("PatchMatchTile: the tile lies outside the reference");
    }
    whole_width_ = width;
    levels_ = static_cast<int>(whole_plan(width, height, options).size());
    const int align = 1 << std::max(levels_ - 1, 0);
    const int halo = patch_match_tile_halo(width, height, options);
    // The coarsest level needs an interior (more than 2 * window_radius pixels on
    // a side), so a crop never shrinks below what that level needs.
    const int min_side = (2 * options.window_radius + 2) * align;

    const auto axis = [&](int lo, int hi, int size, int* out_lo, int* out_hi) {
        int a = std::max(lo - halo, 0);
        int b = std::min(hi + halo, size);
        if (b - a < min_side) {
            b = std::min(a + min_side, size);
        }
        a = a / align * align;  // origin on the pyramid's grid
        if (b - a < min_side) {
            a = std::max((b - min_side) / align * align, 0);
        }
        *out_lo = a;
        *out_hi = b;
    };
    axis(core.x0, core.x1, width, &crop_.x0, &crop_.x1);
    axis(core.y0, core.y1, height, &crop_.y0, &crop_.y1);

    const int cw = crop_.width();
    const int ch = crop_.height();
    image_ = FloatImage(cw, ch, 0.0F);
    for (int y = 0; y < ch; ++y) {
        for (int x = 0; x < cw; ++x) {
            image_.pixels()[si(y) * si(cw) + si(x)] =
                reference.image->pixels()[si(crop_.y0 + y) * si(width) + si(crop_.x0 + x)];
        }
    }
    view_ = reference;
    view_.image = &image_;
    view_.masked = nullptr;
    if (reference.masked != nullptr) {
        mask_.resize(si(cw) * si(ch));
        for (int y = 0; y < ch; ++y) {
            for (int x = 0; x < cw; ++x) {
                mask_[si(y) * si(cw) + si(x)] =
                    (*reference.masked)[si(crop_.y0 + y) * si(width) + si(crop_.x0 + x)];
            }
        }
        view_.masked = &mask_;
    }
    // The crop is the same camera looking through a smaller window: the pixel
    // (x, y) of the crop is the pixel (crop_.x0 + x, crop_.y0 + y) of the image,
    // and the principal point is an offset from the image centre.
    Calibration& calibration = view_.calibration;
    calibration.cx += static_cast<double>(width) * 0.5 - static_cast<double>(crop_.x0) -
                      static_cast<double>(cw) * 0.5;
    calibration.cy += static_cast<double>(height) * 0.5 - static_cast<double>(crop_.y0) -
                      static_cast<double>(ch) * 0.5;
    calibration.width = cw;
    calibration.height = ch;
    calibration.covariance = Eigen::MatrixXd();
    calibration.covariance_params.clear();
}

PatchMatchOptions PatchMatchTile::options(const PatchMatchOptions& base) const {
    PatchMatchOptions out = base;
    // The whole map's level count, asked for explicitly so a crop whose own
    // automatic plan would differ still runs the same pyramid.
    out.pyramid_levels = levels_;
    out.origin_x = crop_.x0;
    out.origin_y = crop_.y0;
    out.whole_width = whole_width_;
    return out;
}

PatchMatchResult PatchMatchTile::extract_core(const PatchMatchResult& crop_result) const {
    const int cw = crop_.width();
    PatchMatchResult out;
    out.width = core_.width();
    out.height = core_.height();
    const std::size_t count = si(out.width) * si(out.height);
    out.depth.resize(count);
    out.normals.resize(count * 3);
    out.cost.resize(count);
    for (int y = 0; y < out.height; ++y) {
        const int sy = core_.y0 - crop_.y0 + y;
        for (int x = 0; x < out.width; ++x) {
            const int sx = core_.x0 - crop_.x0 + x;
            const std::size_t src = si(sy) * si(cw) + si(sx);
            const std::size_t dst = si(y) * si(out.width) + si(x);
            out.depth[dst] = crop_result.depth[src];
            out.cost[dst] = crop_result.cost[src];
            for (int c = 0; c < 3; ++c) {
                out.normals[dst * 3 + si(c)] = crop_result.normals[src * 3 + si(c)];
            }
        }
    }
    return out;
}

PatchMatchResult run_patch_match_tile(const PMView& reference,
                                      const std::vector<PMView>& neighbours,
                                      const PatchMatchOptions& options, const TileRect& core) {
    const PatchMatchTile tile(reference, core, options);
    const PatchMatchResult crop_result =
        run_patch_match(tile.view(), neighbours, tile.options(options));
    return tile.extract_core(crop_result);
}

}  // namespace alphashape::stereo

namespace alphashape::stereo {

std::vector<double> patch_match_tile_spans(const PMView& reference,
                                           const std::vector<PMView>& neighbours,
                                           const PatchMatchOptions& options,
                                           const std::vector<TileRect>& tiles) {
    const int width = reference.image->width();
    const int height = reference.image->height();
    const int levels = static_cast<int>(whole_plan(width, height, options).size());
    std::vector<double> spans;
    if (levels <= 1) {
        return spans;
    }
    const double configured_span = 1.0 / options.depth_min - 1.0 / options.depth_max;
    const double floor_value = configured_span / 64.0;
    const int r = std::max(options.window_radius, 0);
    constexpr std::size_t kMaxWindows = 200000;  // as pyramid_search_span
    for (int k = 1; k < levels; ++k) {
        // The map of level k - 1, `f` halvings below the reference resolution.
        const int f = levels - k;
        const int lw = width >> f;
        const int lh = height >> f;
        const int x0 = r;
        const int x1 = lw - 1 - r;
        const int y0 = r;
        const int y1 = lh - 1 - r;
        double local = floor_value;  // no interior: the whole-map statistic's fallback
        if (x0 <= x1 && y0 <= y1) {
            const std::size_t interior = si(x1 - x0 + 1) * si(y1 - y0 + 1);
            int stride = 1;
            while (interior / (si(stride) * si(stride)) > kMaxWindows) {
                ++stride;
            }
            std::vector<double> spreads;
            for (const TileRect& rect : tiles) {
                const PatchMatchTile tile(reference, rect, options);
                PatchMatchOptions run = tile.options(options);
                run.level_spans = spans;
                run.stop_after_levels = k;
                const PatchMatchResult level_result = run_patch_match(tile.view(), neighbours, run);
                // The tile's core and crop in this level's pixels.
                const int cx0 = tile.core().x0 >> f;
                const int cy0 = tile.core().y0 >> f;
                const int cx1 = tile.core().x1 >= width ? lw : tile.core().x1 >> f;
                const int cy1 = tile.core().y1 >= height ? lh : tile.core().y1 >> f;
                const int ox = tile.crop().x0 >> f;
                const int oy = tile.crop().y0 >> f;
                const int rw = level_result.width;
                const int rh = level_result.height;
                // First grid position (x0 + i * stride) at or after the core's edge.
                const auto first = [&](int lo, int edge) {
                    return edge <= lo ? lo : lo + (edge - lo + stride - 1) / stride * stride;
                };
                for (int y = first(y0, cy0); y <= y1 && y < cy1; y += stride) {
                    for (int x = first(x0, cx0); x <= x1 && x < cx1; x += stride) {
                        const int px = x - ox;
                        const int py = y - oy;
                        if (px - r < 0 || py - r < 0 || px + r >= rw || py + r >= rh) {
                            continue;
                        }
                        if (!(level_result.depth[si(py) * si(rw) + si(px)] > 0.0F)) {
                            continue;
                        }
                        double low = std::numeric_limits<double>::infinity();
                        double high = 0.0;
                        int seen = 0;
                        for (int dy = -r; dy <= r; ++dy) {
                            for (int dx = -r; dx <= r; ++dx) {
                                const float d =
                                    level_result.depth[si(py + dy) * si(rw) + si(px + dx)];
                                if (!(d > 0.0F)) {
                                    continue;
                                }
                                const double inv = 1.0 / static_cast<double>(d);
                                low = std::min(low, inv);
                                high = std::max(high, inv);
                                ++seen;
                            }
                        }
                        if (seen >= 2 && high > low) {
                            spreads.push_back(high - low);
                        }
                    }
                }
            }
            if (!spreads.empty()) {
                const std::size_t mid = spreads.size() / 2;
                std::nth_element(spreads.begin(), spreads.begin() + static_cast<std::ptrdiff_t>(mid),
                                 spreads.end());
                local = std::clamp(spreads[mid], floor_value, 64.0 * floor_value);
            }
        }
        spans.push_back(std::min(configured_span, local));
    }
    return spans;
}

}  // namespace alphashape::stereo
