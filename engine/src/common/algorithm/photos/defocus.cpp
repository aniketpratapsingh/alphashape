#include "common/algorithm/photos/defocus.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/mask/guided_filter.hpp"
#include "common/algorithm/mask/mask_ops.hpp"
#include "image/operators/downsample.hpp"

namespace alphashape {

namespace {

/// Floor added to the local contrast (luminance in [0, 1]).
constexpr double kContrastFloor = 0.02;
/// A median response at or below this means a photo without texture.
constexpr float kFlatMedian = 1e-6F;

void validate(const FloatImage& luminance, const DefocusOptions& options) {
    if (luminance.empty()) {
        throw ValueError("defocus: the image is empty");
    }
    if (!(options.dog_sigma1 > 0.0) || !(options.dog_sigma2 > options.dog_sigma1)) {
        throw ValueError("defocus: need 0 < dog_sigma1 < dog_sigma2");
    }
    if (options.guided_radius < 1) {
        throw ValueError("defocus: guided_radius must be >= 1");
    }
    if (!(options.guided_eps > 0.0)) {
        throw ValueError("defocus: guided_eps must be > 0");
    }
    if (!(options.relative_threshold >= 0.0) || options.relative_threshold > 1.0) {
        throw ValueError("defocus: relative_threshold must lie in [0, 1]");
    }
    if (options.min_component_px < 0) {
        throw ValueError("defocus: min_component_px must be >= 0");
    }
}

/// Separable Gaussian blur with edge clamping; the kernel spans 3 sigma.
FloatImage gaussian_blur(const FloatImage& src, double sigma) {
    const int w = src.width();
    const int h = src.height();
    const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
    std::vector<double> kernel(static_cast<std::size_t>(2 * radius + 1));
    double total = 0.0;
    for (int k = -radius; k <= radius; ++k) {
        const double value = std::exp(-0.5 * static_cast<double>(k) * static_cast<double>(k) /
                                      (sigma * sigma));
        kernel[static_cast<std::size_t>(k + radius)] = value;
        total += value;
    }
    for (double& value : kernel) {
        value /= total;
    }

    FloatImage horizontal(w, h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            double sum = 0.0;
            for (int k = -radius; k <= radius; ++k) {
                const int sx = std::min(std::max(x + k, 0), w - 1);
                sum += kernel[static_cast<std::size_t>(k + radius)] *
                       static_cast<double>(src.at(sx, y));
            }
            horizontal.at(x, y) = static_cast<float>(sum);
        }
    }
    FloatImage out(w, h);
    std::vector<double> row(static_cast<std::size_t>(w));
    for (int y = 0; y < h; ++y) {
        std::fill(row.begin(), row.end(), 0.0);
        for (int k = -radius; k <= radius; ++k) {
            const int sy = std::min(std::max(y + k, 0), h - 1);
            const double weight = kernel[static_cast<std::size_t>(k + radius)];
            for (int x = 0; x < w; ++x) {
                row[static_cast<std::size_t>(x)] +=
                    weight * static_cast<double>(horizontal.at(x, sy));
            }
        }
        for (int x = 0; x < w; ++x) {
            out.at(x, y) = static_cast<float>(row[static_cast<std::size_t>(x)]);
        }
    }
    return out;
}

/// The response on the working copy plus how it relates to the photo.
struct Analysis {
    FloatImage response;
    int factor = 1;      ///< photo size / working size
    double scale = 1.0;  ///< working long side / kDefocusReferenceLongSide
};

Analysis analyse(const FloatImage& luminance, const DefocusOptions& options) {
    validate(luminance, options);
    int factor = 1;
    while (std::max(luminance.width(), luminance.height()) / factor > kDefocusMaxWorkingLongSide &&
           std::min(luminance.width(), luminance.height()) / (factor * 2) >= 1) {
        factor *= 2;
    }
    const FloatImage work = factor == 1 ? luminance : downsample_box(luminance, factor);
    Analysis result;
    result.factor = factor;
    result.scale = static_cast<double>(std::max(work.width(), work.height())) /
                   static_cast<double>(kDefocusReferenceLongSide);

    const double sigma1 = std::max(0.5, options.dog_sigma1 * result.scale);
    const double sigma2 = std::max(options.dog_sigma2 * result.scale, 1.5 * sigma1);
    const double window_sigma = 2.0 * sigma2;
    const int radius = std::max(
        1, static_cast<int>(std::lround(static_cast<double>(options.guided_radius) * result.scale)));

    const FloatImage fine = gaussian_blur(work, sigma1);
    const FloatImage coarse = gaussian_blur(work, sigma2);
    const std::size_t n = work.pixels().size();
    FloatImage band_energy(work.width(), work.height());
    for (std::size_t i = 0; i < n; ++i) {
        const float dog = fine.pixels()[i] - coarse.pixels()[i];
        band_energy.pixels()[i] = dog * dog;
    }
    const FloatImage energy = gaussian_blur(band_energy, sigma2);

    const FloatImage local_mean = gaussian_blur(work, window_sigma);
    FloatImage squared(work.width(), work.height());
    for (std::size_t i = 0; i < n; ++i) {
        squared.pixels()[i] = work.pixels()[i] * work.pixels()[i];
    }
    const FloatImage local_square = gaussian_blur(squared, window_sigma);

    FloatImage ratio(work.width(), work.height());
    for (std::size_t i = 0; i < n; ++i) {
        const double mean = static_cast<double>(local_mean.pixels()[i]);
        const double variance =
            std::max(0.0, static_cast<double>(local_square.pixels()[i]) - mean * mean);
        const double amplitude =
            std::sqrt(std::max(0.0, static_cast<double>(energy.pixels()[i])));
        ratio.pixels()[i] = static_cast<float>(amplitude / (std::sqrt(variance) + kContrastFloor));
    }
    result.response = mask::guided_filter(work, ratio, radius, options.guided_eps);
    for (float& value : result.response.pixels()) {
        value = std::max(value, 0.0F);
    }
    return result;
}

/// Flips every 4-connected component of `flags` equal to `value` that has fewer
/// than `min_pixels` pixels.
void flip_small_components(std::vector<std::uint8_t>& flags, int w, int h, std::uint8_t value,
                           std::size_t min_pixels) {
    if (min_pixels <= 1) {
        return;
    }
    std::vector<std::uint8_t> seen(flags.size(), 0);
    std::vector<std::size_t> stack;
    std::vector<std::size_t> component;
    const std::size_t width = static_cast<std::size_t>(w);
    for (std::size_t start = 0; start < flags.size(); ++start) {
        if (flags[start] != value || seen[start] != 0) {
            continue;
        }
        component.clear();
        stack.assign(1, start);
        seen[start] = 1;
        while (!stack.empty()) {
            const std::size_t at = stack.back();
            stack.pop_back();
            component.push_back(at);
            const std::size_t x = at % width;
            const std::size_t y = at / width;
            const auto visit = [&](std::size_t next) {
                if (flags[next] == value && seen[next] == 0) {
                    seen[next] = 1;
                    stack.push_back(next);
                }
            };
            if (x > 0) visit(at - 1);
            if (x + 1 < width) visit(at + 1);
            if (y > 0) visit(at - width);
            if (y + 1 < static_cast<std::size_t>(h)) visit(at + width);
        }
        if (component.size() < min_pixels) {
            for (const std::size_t at : component) {
                flags[at] = static_cast<std::uint8_t>(value == 0 ? 1 : 0);
            }
        }
    }
}

}  // namespace

FloatImage defocus_response(const FloatImage& luminance, const DefocusOptions& options) {
    Analysis analysis = analyse(luminance, options);
    if (analysis.factor == 1) {
        return std::move(analysis.response);
    }
    FloatImage out(luminance.width(), luminance.height());
    const float inverse = 1.0F / static_cast<float>(analysis.factor);
    for (int y = 0; y < out.height(); ++y) {
        for (int x = 0; x < out.width(); ++x) {
            out.at(x, y) = analysis.response.sample(
                (static_cast<float>(x) + 0.5F) * inverse - 0.5F,
                (static_cast<float>(y) + 0.5F) * inverse - 0.5F);
        }
    }
    return out;
}

Mask detect_defocus(const FloatImage& luminance, const DefocusOptions& options) {
    const Analysis analysis = analyse(luminance, options);
    const int w = analysis.response.width();
    const int h = analysis.response.height();
    const std::vector<float>& response = analysis.response.pixels();

    std::vector<float> sorted(response);
    std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(sorted.size() / 2),
                     sorted.end());
    const float median = sorted[sorted.size() / 2];

    // 1 = defocused, 0 = sharp, on the working copy.
    std::vector<std::uint8_t> flags(response.size(), 0);
    if (median > kFlatMedian) {
        const float threshold = static_cast<float>(options.relative_threshold) * median;
        for (std::size_t i = 0; i < response.size(); ++i) {
            flags[i] = response[i] < threshold ? 1 : 0;
        }
    }

    const double area_scale = analysis.scale * analysis.scale;
    const auto min_pixels = static_cast<std::size_t>(std::max<long long>(
        0, std::llround(static_cast<double>(options.min_component_px) * area_scale)));
    flip_small_components(flags, w, h, 1, min_pixels);

    // Dilate the defocused region by 3 px (at the reference size).
    const int grow = std::max(0, static_cast<int>(std::lround(3.0 * analysis.scale)));
    Mask defocused;
    defocused.width = w;
    defocused.height = h;
    defocused.data.resize(flags.size());
    for (std::size_t i = 0; i < flags.size(); ++i) {
        defocused.data[i] = flags[i] != 0 ? 255 : 0;
    }
    defocused = mask::dilate(defocused, grow);
    for (std::size_t i = 0; i < flags.size(); ++i) {
        flags[i] = mask_byte_set(defocused.data[i]) ? 1 : 0;
    }
    flip_small_components(flags, w, h, 0, min_pixels);

    Mask out;
    out.width = luminance.width();
    out.height = luminance.height();
    out.kind = MaskKind::Generated;
    out.source = "defocus";
    out.data.resize(static_cast<std::size_t>(out.width) * static_cast<std::size_t>(out.height));
    for (int y = 0; y < out.height; ++y) {
        const int sy = std::min(y / analysis.factor, h - 1);
        for (int x = 0; x < out.width; ++x) {
            const int sx = std::min(x / analysis.factor, w - 1);
            const std::uint8_t flag =
                flags[static_cast<std::size_t>(sy) * static_cast<std::size_t>(w) +
                      static_cast<std::size_t>(sx)];
            out.data[static_cast<std::size_t>(y) * static_cast<std::size_t>(out.width) +
                     static_cast<std::size_t>(x)] = flag != 0 ? 0 : 255;
        }
    }
    return out;
}

}  // namespace alphashape
