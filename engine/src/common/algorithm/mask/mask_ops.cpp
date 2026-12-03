#include "common/algorithm/mask/mask_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <string>
#include <vector>

#include "base/utils/error.hpp"

namespace alphashape::mask {
namespace {

void require_valid(const Mask& mask, const char* what) {
    if (!mask.is_valid()) {
        throw ValueError(std::string(what) + ": mask has inconsistent dimensions");
    }
}

void require_radius(int radius, const char* what) {
    if (radius < 0) {
        throw ValueError(std::string(what) + ": radius must be >= 0");
    }
}

/// Sliding window extremum of width w = 2r + 1 over `line` (length n), centred,
/// with `neutral` outside. van Herk / Gil-Werman: per block of w samples a
/// prefix extremum g and a suffix extremum h are built, and any window is the
/// combination of one h and one g value.
///
/// `buffer` holds scratch of at least 3 * (n + 2r + w) bytes.
template <bool kMax>
void window_extremum(const std::uint8_t* line, std::size_t stride, int n, int r,
                     std::uint8_t neutral, std::uint8_t* out, std::vector<std::uint8_t>& buffer) {
    const int w = 2 * r + 1;
    const int padded = n + 2 * r;
    const int blocks = (padded + w - 1) / w;
    const std::size_t total = static_cast<std::size_t>(blocks) * static_cast<std::size_t>(w);
    buffer.resize(3 * total);
    std::uint8_t* p = buffer.data();
    std::uint8_t* g = p + total;
    std::uint8_t* h = p + 2 * total;
    const auto pick = [](std::uint8_t a, std::uint8_t b) {
        if constexpr (kMax) {
            return a > b ? a : b;
        } else {
            return a < b ? a : b;
        }
    };
    for (std::size_t i = 0; i < total; ++i) {
        const long src = static_cast<long>(i) - r;
        p[i] = (src >= 0 && src < n) ? line[static_cast<std::size_t>(src) * stride] : neutral;
    }
    for (int b = 0; b < blocks; ++b) {
        const std::size_t base = static_cast<std::size_t>(b) * static_cast<std::size_t>(w);
        const std::uint8_t* pb = p + base;
        std::uint8_t* gb = g + base;
        std::uint8_t* hb = h + base;
        gb[0] = pb[0];
        for (int k = 1; k < w; ++k) {
            gb[k] = pick(gb[k - 1], pb[k]);
        }
        hb[w - 1] = pb[w - 1];
        for (int k = w - 2; k >= 0; --k) {
            hb[k] = pick(hb[k + 1], pb[k]);
        }
    }
    // Output i covers padded samples [i, i + w - 1].
    for (int i = 0; i < n; ++i) {
        out[i] = pick(h[i], g[i + w - 1]);
    }
}

/// Binarise to 0/255 then run the separable window extremum.
template <bool kMax>
Mask morph(const Mask& mask, int radius, const char* what) {
    require_valid(mask, what);
    require_radius(radius, what);
    Mask result = mask;
    const int width = mask.width;
    const int height = mask.height;
    std::vector<std::uint8_t> binary(mask.data.size());
    for (std::size_t i = 0; i < binary.size(); ++i) {
        binary[i] = static_cast<std::uint8_t>(mask_byte_set(mask.data[i]) ? 255 : 0);
    }
    if (radius == 0) {
        result.data = std::move(binary);
        return result;
    }
    const std::uint8_t neutral = static_cast<std::uint8_t>(kMax ? 0 : 255);
    std::vector<std::uint8_t> horizontal(binary.size());
#pragma omp parallel
    {
        std::vector<std::uint8_t> scratch;
#pragma omp for schedule(static)
        for (int y = 0; y < height; ++y) {
            const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
            window_extremum<kMax>(binary.data() + row, 1, width, radius, neutral,
                                  horizontal.data() + row, scratch);
        }
    }
    // Vertical pass: one column at a time through a contiguous temporary.
#pragma omp parallel
    {
        std::vector<std::uint8_t> scratch;
        std::vector<std::uint8_t> column(static_cast<std::size_t>(height));
#pragma omp for schedule(static)
        for (int x = 0; x < width; ++x) {
            window_extremum<kMax>(horizontal.data() + x, static_cast<std::size_t>(width),
                                  height, radius, neutral, column.data(), scratch);
            for (int y = 0; y < height; ++y) {
                result.data[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                            static_cast<std::size_t>(x)] = column[static_cast<std::size_t>(y)];
            }
        }
    }
    return result;
}

/// Chamfer 3-4 distance from every pixel to the nearest pixel with
/// `is_source[i] != 0` (two raster passes). Pixels with no source anywhere keep
/// the large sentinel. Units: 3 per axial step, 4 per diagonal step.
std::vector<std::int32_t> chamfer_distance(const std::vector<std::uint8_t>& is_source,
                                           int width, int height) {
    constexpr std::int32_t kFar = std::numeric_limits<std::int32_t>::max() / 4;
    std::vector<std::int32_t> d(is_source.size());
    for (std::size_t i = 0; i < d.size(); ++i) {
        d[i] = is_source[i] != 0 ? 0 : kFar;
    }
    const auto at = [&](int x, int y) -> std::int32_t& {
        return d[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                 static_cast<std::size_t>(x)];
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            std::int32_t v = at(x, y);
            if (x > 0) v = std::min(v, at(x - 1, y) + 3);
            if (y > 0) {
                v = std::min(v, at(x, y - 1) + 3);
                if (x > 0) v = std::min(v, at(x - 1, y - 1) + 4);
                if (x + 1 < width) v = std::min(v, at(x + 1, y - 1) + 4);
            }
            at(x, y) = v;
        }
    }
    for (int y = height - 1; y >= 0; --y) {
        for (int x = width - 1; x >= 0; --x) {
            std::int32_t v = at(x, y);
            if (x + 1 < width) v = std::min(v, at(x + 1, y) + 3);
            if (y + 1 < height) {
                v = std::min(v, at(x, y + 1) + 3);
                if (x + 1 < width) v = std::min(v, at(x + 1, y + 1) + 4);
                if (x > 0) v = std::min(v, at(x - 1, y + 1) + 4);
            }
            at(x, y) = v;
        }
    }
    return d;
}

}  // namespace

void combine(Mask& destination, const Mask& source, Op op) {
    require_valid(destination, "combine");
    require_valid(source, "combine");
    if (destination.width != source.width || destination.height != source.height) {
        throw ValueError("combine: masks differ in size");
    }
    const bool flip = destination.invert != source.invert;
    for (std::size_t i = 0; i < destination.data.size(); ++i) {
        const bool d = mask_byte_set(destination.data[i]);
        const bool s = (mask_byte_set(source.data[i])) != flip;
        bool r = false;
        switch (op) {
            case Op::Replace: r = s; break;
            case Op::Union: r = d || s; break;
            case Op::Intersection: r = d && s; break;
            case Op::Difference: r = d && !s; break;
        }
        destination.data[i] = static_cast<std::uint8_t>(r ? 255 : 0);
    }
}

Mask invert(const Mask& mask) {
    require_valid(mask, "invert");
    Mask result = mask;
    for (std::uint8_t& byte : result.data) {
        byte = static_cast<std::uint8_t>(255 - byte);
    }
    return result;
}

Mask dilate(const Mask& mask, int radius_pixels) {
    return morph<true>(mask, radius_pixels, "dilate");
}

Mask erode(const Mask& mask, int radius_pixels) {
    return morph<false>(mask, radius_pixels, "erode");
}

Mask blur(const Mask& mask, int radius_pixels) {
    require_valid(mask, "blur");
    require_radius(radius_pixels, "blur");
    Mask result = mask;
    if (radius_pixels == 0) {
        return result;
    }
    const int width = mask.width;
    const int height = mask.height;
    const int r = radius_pixels;
    const double inverse = 1.0 / static_cast<double>(2 * r + 1);
    std::vector<float> horizontal(mask.data.size());
#pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
        const auto sample = [&](int x) {
            return static_cast<long>(mask.data[row + static_cast<std::size_t>(
                                                   std::clamp(x, 0, width - 1))]);
        };
        long sum = 0;
        for (int k = -r; k <= r; ++k) {
            sum += sample(k);
        }
        for (int x = 0; x < width; ++x) {
            horizontal[row + static_cast<std::size_t>(x)] =
                static_cast<float>(static_cast<double>(sum) * inverse);
            sum += sample(x + r + 1) - sample(x - r);
        }
    }
#pragma omp parallel for schedule(static)
    for (int x = 0; x < width; ++x) {
        const auto sample = [&](int y) {
            return static_cast<double>(
                horizontal[static_cast<std::size_t>(std::clamp(y, 0, height - 1)) *
                               static_cast<std::size_t>(width) +
                           static_cast<std::size_t>(x)]);
        };
        double sum = 0.0;
        for (int k = -r; k <= r; ++k) {
            sum += sample(k);
        }
        for (int y = 0; y < height; ++y) {
            const double value = std::clamp(sum * inverse, 0.0, 255.0);
            result.data[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                        static_cast<std::size_t>(x)] =
                static_cast<std::uint8_t>(std::lround(value));
            sum += sample(y + r + 1) - sample(y - r);
        }
    }
    return result;
}

double coverage(const Mask& mask) { return mask_set_fraction(mask); }

bool point_is_masked(const Mask& mask, double u, double v) {
    if (!mask.is_valid() || !std::isfinite(u) || !std::isfinite(v)) {
        return false;
    }
    const double fx = std::floor(u);
    const double fy = std::floor(v);
    if (fx < 0.0 || fy < 0.0 || fx >= mask.width || fy >= mask.height) {
        return false;
    }
    const std::size_t index = static_cast<std::size_t>(fy) * static_cast<std::size_t>(mask.width) +
                              static_cast<std::size_t>(fx);
    const bool set = mask_byte_set(mask.data[index]);
    return !(set != mask.invert);
}

Mask relax_coverage(const Mask& mask, int max_radius_pixels) {
    require_valid(mask, "relax_coverage");
    require_radius(max_radius_pixels, "relax_coverage");
    // A morphological closing on an image padded with unset pixels. The
    // padding is one pixel wider than the radius, so the dilation can spread
    // past the border exactly as it would into unset image content, and the
    // padding beyond its reach erodes it back. Without the padding a dilation
    // that reached the border was never eroded there: a subject near an edge
    // was joined to the edge, and a small bitmap filled completely.
    const int width = mask.width;
    const int height = mask.height;
    const int pad = max_radius_pixels + 1;
    const int pw = width + 2 * pad;
    const int ph = height + 2 * pad;
    const auto padded_index = [&](int x, int y) {
        return static_cast<std::size_t>(y + pad) * static_cast<std::size_t>(pw) +
               static_cast<std::size_t>(x + pad);
    };
    std::vector<std::uint8_t> set(static_cast<std::size_t>(pw) * static_cast<std::size_t>(ph), 0);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                                  static_cast<std::size_t>(x);
            set[padded_index(x, y)] = static_cast<std::uint8_t>(mask_byte_set(mask.data[i]) ? 1 : 0);
        }
    }
    const std::int32_t limit = 3 * max_radius_pixels;
    // Dilate: every pixel within the radius of a set pixel.
    const std::vector<std::int32_t> to_set = chamfer_distance(set, pw, ph);
    std::vector<std::uint8_t> unset_after(set.size());
    for (std::size_t i = 0; i < set.size(); ++i) {
        unset_after[i] = static_cast<std::uint8_t>(to_set[i] > limit ? 1 : 0);
    }
    // Erode the dilation: keep a pixel only when no unset pixel lies within
    // the radius. Set pixels are always kept.
    const std::vector<std::int32_t> to_unset = chamfer_distance(unset_after, pw, ph);
    Mask result = mask;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                                  static_cast<std::size_t>(x);
            const std::size_t pi = padded_index(x, y);
            const bool closed = to_unset[pi] > limit;
            result.data[i] = static_cast<std::uint8_t>((set[pi] != 0 || closed) ? 255 : 0);
        }
    }
    return result;
}

}  // namespace alphashape::mask
