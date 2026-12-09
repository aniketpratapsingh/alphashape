#include "common/algorithm/texture/pyramid.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "base/utils/error.hpp"

namespace alphashape::texturing {
namespace {

constexpr float kTap[5] = {1.0F / 16.0F, 4.0F / 16.0F, 6.0F / 16.0F, 4.0F / 16.0F, 1.0F / 16.0F};

std::size_t idx(int x, int y, int w) {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x);
}

}  // namespace

int pyramid_level_count(int width, int height, int requested) {
    const int m = std::max(1, std::min(width, height));
    int log2m = 0;
    while ((1 << (log2m + 1)) <= m) {
        ++log2m;
    }
    const int auto_levels = std::max(1, std::min(log2m - 2, 6));
    // Hard limit: the coarsest level keeps at least one pixel.
    const int limit = log2m + 1;
    if (requested <= 0) {
        return auto_levels;
    }
    return std::min(requested, limit);
}

FloatImage pyramid_reduce(const FloatImage& src) {
    const int sw = src.width();
    const int sh = src.height();
    const int dw = (sw + 1) / 2;
    const int dh = (sh + 1) / 2;
    // Horizontal pass at full height, then vertical pass with decimation.
    FloatImage tmp(dw, sh);
    const float* sp = src.pixels().data();
    float* tp = tmp.pixels().data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < sh; ++y) {
        for (int x = 0; x < dw; ++x) {
            float acc = 0.0F;
            for (int m = -2; m <= 2; ++m) {
                acc += kTap[m + 2] * sp[idx(std::clamp(2 * x + m, 0, sw - 1), y, sw)];
            }
            tp[idx(x, y, dw)] = acc;
        }
    }
    FloatImage out(dw, dh);
    float* op = out.pixels().data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < dh; ++y) {
        for (int x = 0; x < dw; ++x) {
            float acc = 0.0F;
            for (int m = -2; m <= 2; ++m) {
                acc += kTap[m + 2] * tp[idx(x, std::clamp(2 * y + m, 0, sh - 1), dw)];
            }
            op[idx(x, y, dw)] = acc;
        }
    }
    return out;
}

FloatImage pyramid_expand(const FloatImage& src, int width, int height) {
    const int sw = src.width();
    const int sh = src.height();
    // Zero-inserted upsampling filtered by 2*[1 4 6 4 1]/16 per axis only ever
    // touches source samples at even positions: even outputs use taps (1,6,1),
    // odd outputs use taps (4,4), each scaled by 2/16 so a flat image stays flat.
    FloatImage tmp(width, sh);
    const float* sp = src.pixels().data();
    float* tp = tmp.pixels().data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < sh; ++y) {
        for (int x = 0; x < width; ++x) {
            float acc = 0.0F;
            for (int m = -2; m <= 2; ++m) {
                const int p = x + m;
                if ((p & 1) == 0) {
                    acc += 2.0F * kTap[m + 2] * sp[idx(std::clamp(p / 2, 0, sw - 1), y, sw)];
                }
            }
            tp[idx(x, y, width)] = acc;
        }
    }
    FloatImage out(width, height);
    float* op = out.pixels().data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float acc = 0.0F;
            for (int m = -2; m <= 2; ++m) {
                const int p = y + m;
                if ((p & 1) == 0) {
                    acc += 2.0F * kTap[m + 2] * tp[idx(x, std::clamp(p / 2, 0, sh - 1), width)];
                }
            }
            op[idx(x, y, width)] = acc;
        }
    }
    return out;
}

std::vector<FloatImage> gaussian_pyramid(const FloatImage& img, const PyramidOptions& options) {
    if (img.empty()) {
        throw ValueError("gaussian_pyramid: empty image");
    }
    const int levels = pyramid_level_count(img.width(), img.height(), options.levels);
    std::vector<FloatImage> out;
    out.reserve(static_cast<std::size_t>(levels));
    out.push_back(img);
    for (int i = 1; i < levels; ++i) {
        out.push_back(pyramid_reduce(out.back()));
    }
    return out;
}

std::vector<FloatImage> laplacian_pyramid(const std::vector<FloatImage>& gaussian) {
    std::vector<FloatImage> out;
    out.reserve(gaussian.size());
    for (std::size_t i = 0; i + 1 < gaussian.size(); ++i) {
        FloatImage up = pyramid_expand(gaussian[i + 1], gaussian[i].width(), gaussian[i].height());
        FloatImage band = gaussian[i];
        std::vector<float>& bp = band.pixels();
        const std::vector<float>& up_p = up.pixels();
        for (std::size_t k = 0; k < bp.size(); ++k) {
            bp[k] -= up_p[k];
        }
        out.push_back(std::move(band));
    }
    if (!gaussian.empty()) {
        out.push_back(gaussian.back());
    }
    return out;
}

FloatImage reconstruct_from_laplacian(const std::vector<FloatImage>& laplacian) {
    if (laplacian.empty()) {
        return {};
    }
    FloatImage cur = laplacian.back();
    for (std::size_t i = laplacian.size() - 1; i-- > 0;) {
        FloatImage up = pyramid_expand(cur, laplacian[i].width(), laplacian[i].height());
        std::vector<float>& up_p = up.pixels();
        const std::vector<float>& lp = laplacian[i].pixels();
        for (std::size_t k = 0; k < up_p.size(); ++k) {
            up_p[k] += lp[k];
        }
        cur = std::move(up);
    }
    return cur;
}

MultibandAccumulator::MultibandAccumulator(int width, int height, int channels,
                                           const MultibandOptions& options)
    : width_(width), height_(height), channels_(channels), options_(options) {
    if (width <= 0 || height <= 0) {
        throw ValueError("MultibandAccumulator: empty output size");
    }
    if (channels != 1 && channels != 3) {
        throw ValueError("MultibandAccumulator: channel count must be 1 or 3");
    }
    const int levels = pyramid_level_count(width, height, options.levels);
    int lw = width;
    int lh = height;
    den_.reserve(static_cast<std::size_t>(levels));
    for (int lv = 0; lv < levels; ++lv) {
        den_.emplace_back(lw, lh, 0.0F);
        lw = (lw + 1) / 2;
        lh = (lh + 1) / 2;
    }
    num_.resize(static_cast<std::size_t>(channels));
    for (std::vector<FloatImage>& per_channel : num_) {
        per_channel.reserve(den_.size());
        for (const FloatImage& d : den_) {
            per_channel.emplace_back(d.width(), d.height(), 0.0F);
        }
    }
}

void MultibandAccumulator::add(const Image& img, const FloatImage& weight) {
    if (img.width() != width_ || img.height() != height_ || img.channels() != channels_ ||
        weight.width() != width_ || weight.height() != height_) {
        throw ValueError("MultibandAccumulator: contribution size or channel count differs");
    }
    const PyramidOptions popt{options_.levels};

    // Weight pyramid, built once and shared by all channels.
    FloatImage wt = weight;
    for (float& v : wt.pixels()) {
        v = (v > 0.0F && std::isfinite(v)) ? v : 0.0F;
    }
    const std::vector<FloatImage> wpyr = gaussian_pyramid(wt, popt);
    wt = FloatImage();
    const std::size_t levels = wpyr.size();

    for (std::size_t lv = 0; lv < levels; ++lv) {
        std::vector<float>& dp = den_[lv].pixels();
        const std::vector<float>& wp = wpyr[lv].pixels();
        for (std::size_t k = 0; k < dp.size(); ++k) {
            dp[k] += wp[k];
        }
    }

    for (int c = 0; c < channels_; ++c) {
        FloatImage plane(width_, height_);
        for (int y = 0; y < height_; ++y) {
            for (int x = 0; x < width_; ++x) {
                plane.at(x, y) = static_cast<float>(img.at(x, y, c));
            }
        }
        const std::vector<FloatImage> lpyr = laplacian_pyramid(gaussian_pyramid(plane, popt));
        for (std::size_t lv = 0; lv < levels; ++lv) {
            std::vector<float>& np = num_[static_cast<std::size_t>(c)][lv].pixels();
            const std::vector<float>& wp = wpyr[lv].pixels();
            const std::vector<float>& lp = lpyr[lv].pixels();
            const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(np.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (std::ptrdiff_t k = 0; k < count; ++k) {
                const std::size_t u = static_cast<std::size_t>(k);
                np[u] += wp[u] * lp[u];
            }
        }
    }
    ++count_;
}

void MultibandAccumulator::finish(Image& out) const {
    if (out.empty()) {
        throw ValueError("MultibandAccumulator: output image is empty");
    }
    if (out.width() != width_ || out.height() != height_ || out.channels() != channels_) {
        throw ValueError("MultibandAccumulator: output size or channel count differs");
    }
    if (count_ == 0) {
        return;
    }
    const std::size_t levels = den_.size();
    for (int c = 0; c < channels_; ++c) {
        std::vector<FloatImage> blended;
        blended.reserve(levels);
        for (std::size_t lv = 0; lv < levels; ++lv) {
            const FloatImage& num = num_[static_cast<std::size_t>(c)][lv];
            const FloatImage& den = den_[lv];
            const int lw = den.width();
            const int lh = den.height();
            FloatImage band(lw, lh);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int y = 0; y < lh; ++y) {
                for (int x = 0; x < lw; ++x) {
                    const float n = num.at(x, y);
                    const float d = den.at(x, y);
                    if (options_.normalize_weights) {
                        band.at(x, y) = d >= options_.weight_floor ? n / d : 0.0F;
                    } else {
                        band.at(x, y) = n;
                    }
                }
            }
            blended.push_back(std::move(band));
        }
        const FloatImage result = reconstruct_from_laplacian(blended);
        for (int y = 0; y < height_; ++y) {
            for (int x = 0; x < width_; ++x) {
                // den_[0] is the summed clamped weight, accumulated in contribution order.
                if (den_[0].at(x, y) <= 0.0F) {
                    continue;
                }
                const float v = std::clamp(result.at(x, y), 0.0F, 255.0F);
                out.at(x, y, c) = static_cast<std::uint8_t>(std::lround(v));
            }
        }
    }
}

void multiband_blend(Image& out, const std::vector<BlendContribution>& contributions,
                     const MultibandOptions& options) {
    if (out.empty()) {
        throw ValueError("multiband_blend: output image is empty");
    }
    const int w = out.width();
    const int h = out.height();
    const int ch = out.channels();
    for (const BlendContribution& c : contributions) {
        if (c.first == nullptr || c.second == nullptr) {
            throw ValueError("multiband_blend: null contribution");
        }
        if (c.first->width() != w || c.first->height() != h || c.first->channels() != ch ||
            c.second->width() != w || c.second->height() != h) {
            throw ValueError("multiband_blend: contribution size or channel count differs from the output");
        }
    }
    if (contributions.empty()) {
        return;
    }
    MultibandAccumulator acc(w, h, ch, options);
    for (const BlendContribution& c : contributions) {
        acc.add(*c.first, *c.second);
    }
    acc.finish(out);
}

}  // namespace alphashape::texturing
