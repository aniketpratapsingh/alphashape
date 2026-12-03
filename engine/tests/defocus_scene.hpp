#pragma once

// Synthetic photographs with a known out-of-focus region (WP-15.9 tests).
//
// A scene is a smooth luminance base (two long sinusoids) plus a random texture
// of fixed standard deviation, i.e. a sharply focused subject everywhere. The
// requested rectangles are then replaced by a Gaussian-blurred copy of the same
// scene, which is what a lens does to the out-of-focus part of a photograph. The
// result is fully determined by the seed.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "base/utils/portable_rng.hpp"
#include "image/image.hpp"

namespace alphashape::scene {

/// Half-open pixel rectangle [x0, x1) x [y0, y1).
struct SceneRect {
    int x0 = 0;
    int y0 = 0;
    int x1 = 0;
    int y1 = 0;

    bool contains(int x, int y) const { return x >= x0 && x < x1 && y >= y0 && y < y1; }
    SceneRect grown(int margin) const { return {x0 - margin, y0 - margin, x1 + margin, y1 + margin}; }
};

inline FloatImage scene_gaussian_blur(const FloatImage& src, double sigma) {
    const int w = src.width();
    const int h = src.height();
    const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
    std::vector<double> kernel(static_cast<std::size_t>(2 * radius + 1));
    double total = 0.0;
    for (int k = -radius; k <= radius; ++k) {
        const double value =
            std::exp(-0.5 * static_cast<double>(k) * static_cast<double>(k) / (sigma * sigma));
        kernel[static_cast<std::size_t>(k + radius)] = value;
        total += value;
    }
    for (double& value : kernel) {
        value /= total;
    }
    FloatImage pass(w, h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            double sum = 0.0;
            for (int k = -radius; k <= radius; ++k) {
                sum += kernel[static_cast<std::size_t>(k + radius)] *
                       static_cast<double>(src.at(std::min(std::max(x + k, 0), w - 1), y));
            }
            pass.at(x, y) = static_cast<float>(sum);
        }
    }
    FloatImage out(w, h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            double sum = 0.0;
            for (int k = -radius; k <= radius; ++k) {
                sum += kernel[static_cast<std::size_t>(k + radius)] *
                       static_cast<double>(pass.at(x, std::min(std::max(y + k, 0), h - 1)));
            }
            out.at(x, y) = static_cast<float>(sum);
        }
    }
    return out;
}

/// A w x h scene. `texture_sigma` > 0 correlates the texture (Gaussian blur of the
/// noise, then re-normalised), 0 leaves it white. Pixels inside `blurred` come
/// from a copy blurred with `blur_sigma`.
inline FloatImage make_defocus_scene(int w, int h, unsigned seed, double texture_sigma,
                                     const std::vector<SceneRect>& blurred, double blur_sigma) {
    std::mt19937 engine(seed);
    FloatImage texture(w, h);
    for (float& value : texture.pixels()) {
        value = static_cast<float>(rng::unit_interval(engine) - 0.5);
    }
    if (texture_sigma > 0.0) {
        texture = scene_gaussian_blur(texture, texture_sigma);
    }
    double sum = 0.0;
    double sum_sq = 0.0;
    for (const float value : texture.pixels()) {
        sum += static_cast<double>(value);
        sum_sq += static_cast<double>(value) * static_cast<double>(value);
    }
    const double count = static_cast<double>(texture.pixels().size());
    const double mean = sum / count;
    const double deviation = std::sqrt(std::max(sum_sq / count - mean * mean, 1e-12));
    const double gain = 0.12 / deviation;  // texture standard deviation 0.12

    const double phase_x = rng::unit_interval(engine) * 6.0;
    const double phase_y = rng::unit_interval(engine) * 6.0;
    const double pi = 3.14159265358979323846;
    FloatImage sharp(w, h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const double base =
                0.5 + 0.10 * std::sin(2.0 * pi * static_cast<double>(x) / (0.8 * w) + phase_x) +
                0.08 * std::sin(2.0 * pi * static_cast<double>(y) / (0.9 * h) + phase_y);
            sharp.at(x, y) = static_cast<float>(
                base + gain * (static_cast<double>(texture.at(x, y)) - mean));
        }
    }
    if (blurred.empty()) {
        return sharp;
    }
    const FloatImage soft = scene_gaussian_blur(sharp, blur_sigma);
    FloatImage out = sharp;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (const SceneRect& rect : blurred) {
                if (rect.contains(x, y)) {
                    out.at(x, y) = soft.at(x, y);
                    break;
                }
            }
        }
    }
    return out;
}

}  // namespace alphashape::scene
