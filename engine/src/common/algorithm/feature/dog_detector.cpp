#include "common/algorithm/feature/dog_detector.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numbers>

#if defined(__x86_64__) || defined(_M_X64)
#define ALPHASHAPE_BLUR_X86 1
#include <immintrin.h>
#endif
#if defined(ALPHASHAPE_BLUR_X86) && (defined(__GNUC__) || defined(__clang__))
#define ALPHASHAPE_BLUR_TARGET(spec) __attribute__((target(spec)))
#else
#define ALPHASHAPE_BLUR_TARGET(spec)
#endif

#include <Eigen/Dense>

#include "base/utils/error.hpp"
#include "base/utils/omp.hpp"
#include "common/algorithm/feature/dog_gpu.hpp"
#include "common/algorithm/match/hamming_kernels.hpp"
#include "gpu/gpu.hpp"

namespace alphashape {

namespace {

constexpr float kTwoPi = 2.0F * std::numbers::pi_v<float>;

FloatImage downsample_half_impl(const FloatImage& in) {
    FloatImage out(std::max(1, in.width() / 2), std::max(1, in.height() / 2));
    for (int y = 0; y < out.height(); ++y) {
        const float* row = in.pixels().data() + static_cast<std::size_t>(2 * y) * static_cast<std::size_t>(in.width());
        float* dst = out.pixels().data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(out.width());
        for (int x = 0; x < out.width(); ++x) dst[x] = row[2 * x];
    }
    return out;
}

FloatImage subtract(const FloatImage& a, const FloatImage& b) {
    FloatImage out(a.width(), a.height());
    const float* __restrict pa = a.pixels().data();
    const float* __restrict pb = b.pixels().data();
    float* __restrict po = out.pixels().data();
    const std::size_t n = out.pixels().size();
    for (std::size_t i = 0; i < n; ++i) po[i] = pa[i] - pb[i];
    return out;
}

bool is_extremum(const std::vector<FloatImage>& dogs, int s, int x, int y, float v) {
    for (int ds = -1; ds <= 1; ++ds) {
        const FloatImage& level = dogs[static_cast<std::size_t>(s + ds)];
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (ds == 0 && dx == 0 && dy == 0) continue;
                const float n = level.at(x + dx, y + dy);
                if (v > 0.0F ? n > v : n < v) return false;
            }
        }
    }
    return true;
}


// ---- row kernels for the separable blur --------------------------------------
// out[x] = sum over j (ascending) of kernel[j] * src[j][x], starting from 0.0F.
// Each output pixel adds its taps one multiply-add at a time in tap order, so
// every implementation below returns the same bits as the scalar definition.

using WeightedSumFn = void (*)(const float* const* src, const float* kernel, int taps, int width,
                               float* out);

void weighted_sum_portable(const float* const* src, const float* kernel, int taps, int width,
                           float* __restrict out) {
    for (int x = 0; x < width; ++x) out[x] = 0.0F;
    for (int j = 0; j < taps; ++j) {
        const float weight = kernel[j];
        const float* __restrict s = src[j];
        for (int x = 0; x < width; ++x) out[x] += weight * s[x];
    }
}

#if defined(ALPHASHAPE_BLUR_X86) && !defined(__FMA__)
// Separate multiply and add (no fused multiply-add): the plain scalar build
// rounds the product before the sum, and so must this one.
ALPHASHAPE_BLUR_TARGET("avx2")
void weighted_sum_avx2(const float* const* src, const float* kernel, int taps, int width,
                       float* out) {
    int x = 0;
    for (; x + 16 <= width; x += 16) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (int j = 0; j < taps; ++j) {
            const __m256 weight = _mm256_set1_ps(kernel[j]);
            const float* s = src[j] + x;
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(weight, _mm256_loadu_ps(s)));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(weight, _mm256_loadu_ps(s + 8)));
        }
        _mm256_storeu_ps(out + x, acc0);
        _mm256_storeu_ps(out + x + 8, acc1);
    }
    for (; x + 8 <= width; x += 8) {
        __m256 acc = _mm256_setzero_ps();
        for (int j = 0; j < taps; ++j) {
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_set1_ps(kernel[j]), _mm256_loadu_ps(src[j] + x)));
        }
        _mm256_storeu_ps(out + x, acc);
    }
    for (; x < width; ++x) {
        float acc = 0.0F;
        for (int j = 0; j < taps; ++j) acc += kernel[j] * src[j][x];
        out[x] = acc;
    }
}
WeightedSumFn weighted_sum_avx2_entry() { return weighted_sum_avx2; }
#else
WeightedSumFn weighted_sum_avx2_entry() { return weighted_sum_portable; }
#endif

std::atomic<int>& blur_cap() {
    static std::atomic<int> cap{static_cast<int>(BlurIsa::Avx2)};
    return cap;
}

}  // namespace

std::vector<float> gaussian_kernel(float sigma) {
    const int radius = std::max(1, static_cast<int>(std::ceil(3.0F * sigma)));
    std::vector<float> kernel(static_cast<std::size_t>(2 * radius + 1));
    float sum = 0.0F;
    for (int i = -radius; i <= radius; ++i) {
        const float w = std::exp(-static_cast<float>(i * i) / (2.0F * sigma * sigma));
        kernel[static_cast<std::size_t>(i + radius)] = w;
        sum += w;
    }
    for (float& w : kernel) w /= sum;
    return kernel;
}

int dog_octave_count(int width, int height, const DogParams& params) {
    // Stop while the smallest octave still has room for the border and a 3x3x3
    // neighbourhood.
    const int min_side = std::min(width, height);
    int octaves = 0;
    for (int side = min_side; side >= 2 * params.border + 3 && octaves < params.max_octaves; side /= 2) {
        ++octaves;
    }
    return octaves;
}

std::vector<float> dog_level_sigmas(const DogParams& params) {
    const int s_count = params.scales_per_octave;
    const float k = std::pow(2.0F, 1.0F / static_cast<float>(s_count));
    std::vector<float> sigmas;
    sigmas.reserve(static_cast<std::size_t>(s_count + 3));
    sigmas.push_back(std::sqrt(params.base_sigma * params.base_sigma -
                               params.assumed_blur * params.assumed_blur));
    float previous = params.base_sigma;
    for (int i = 1; i < s_count + 3; ++i) {
        const float total = params.base_sigma * std::pow(k, static_cast<float>(i));
        sigmas.push_back(std::sqrt(total * total - previous * previous));
        previous = total;
    }
    return sigmas;
}

FloatImage dog_downsample_half(const FloatImage& in) { return downsample_half_impl(in); }

std::vector<BlurIsa> gaussian_blur_available_isas() {
    std::vector<BlurIsa> isas{BlurIsa::Portable};
#if defined(ALPHASHAPE_BLUR_X86) && !defined(__FMA__)
    for (const match::HammingIsa isa : match::hamming_available_isas()) {
        if (isa == match::HammingIsa::Avx2) isas.push_back(BlurIsa::Avx2);
    }
#endif
    return isas;
}

BlurIsa gaussian_blur_set_isa_cap(BlurIsa isa) {
    return static_cast<BlurIsa>(blur_cap().exchange(static_cast<int>(isa)));
}

BlurIsa gaussian_blur_active_isa() {
    const int cap = blur_cap().load();
    BlurIsa best = BlurIsa::Portable;
    for (const BlurIsa isa : gaussian_blur_available_isas()) {
        if (static_cast<int>(isa) <= cap && static_cast<int>(isa) > static_cast<int>(best)) best = isa;
    }
    return best;
}

FloatImage gaussian_blur_isa(BlurIsa isa, const FloatImage& image, float sigma) {
    if (sigma <= 0.0F || image.empty()) {
        return image;
    }
    const std::vector<float> kernel = gaussian_kernel(sigma);
    const int radius = static_cast<int>(kernel.size() / 2);
    const int taps = static_cast<int>(kernel.size());
    const int w = image.width();
    const int h = image.height();
    const WeightedSumFn sum_rows = isa == BlurIsa::Avx2 ? weighted_sum_avx2_entry() : weighted_sum_portable;

    // Both passes are parallel over output rows: each row reads (never writes)
    // its neighbours and writes only its own output row, and every pixel adds
    // its taps in the same order as the one-pixel-at-a-time definition
    // (acc = 0; acc += kernel[i] * sample[i], i ascending), so the result is
    // bit-identical whatever the thread count or instruction set.
    FloatImage tmp(w, h);
    FloatImage out(w, h);
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel
#endif
    {
        std::vector<float> pad(static_cast<std::size_t>(w + 2 * radius));
        std::vector<const float*> src(static_cast<std::size_t>(taps));
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int y = 0; y < h; ++y) {
            const float* row = image.pixels().data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
            // Edge-clamped copy of the row, so every tap is a plain load.
            std::fill_n(pad.begin(), radius, row[0]);
            std::copy_n(row, w, pad.begin() + radius);
            std::fill_n(pad.begin() + radius + w, radius, row[w - 1]);
            for (int j = 0; j < taps; ++j) src[static_cast<std::size_t>(j)] = pad.data() + j;
            sum_rows(src.data(), kernel.data(), taps, w, tmp.pixels().data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(w));
        }
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int y = 0; y < h; ++y) {
            for (int j = 0; j < taps; ++j) {
                const int yy = std::clamp(y + j - radius, 0, h - 1);
                src[static_cast<std::size_t>(j)] = tmp.pixels().data() + static_cast<std::size_t>(yy) * static_cast<std::size_t>(w);
            }
            sum_rows(src.data(), kernel.data(), taps, w, out.pixels().data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(w));
        }
    }
    return out;
}

FloatImage gaussian_blur(const FloatImage& image, float sigma) {
    return gaussian_blur_isa(gaussian_blur_active_isa(), image, sigma);
}

DogDetector::DogDetector(DogParams params) : params_(params) {
    if (params_.scales_per_octave < 1) throw ValueError("scales_per_octave must be >= 1");
    if (params_.base_sigma <= params_.assumed_blur) throw ValueError("base_sigma must exceed assumed_blur");
}

ScaleSpace DogDetector::build_scale_space(const FloatImage& luminance) const {
    ScaleSpace space;
    space.scales_per_octave = params_.scales_per_octave;
    space.base_sigma = params_.base_sigma;
    if (dog_octave_count(luminance.width(), luminance.height(), params_) == 0) {
        return space;  // image too small to detect anything
    }
    // The device path runs when it supports this image and falls back to the
    // host build (counted and logged by with_fallback) when it throws.
    if (params_.use_gpu && dog_gpu_supported(luminance.width(), luminance.height(), params_)) {
        return gpu::with_fallback<ScaleSpace>(
            "DoG scale space",
            [&] { return build_scale_space_device(luminance, params_); },
            [&] { return build_scale_space_cpu(luminance); });
    }
    return build_scale_space_cpu(luminance);
}

ScaleSpace DogDetector::build_scale_space_cpu(const FloatImage& luminance) const {
    const int s_count = params_.scales_per_octave;
    ScaleSpace space;
    space.scales_per_octave = s_count;
    space.base_sigma = params_.base_sigma;

    const int octaves = dog_octave_count(luminance.width(), luminance.height(), params_);
    if (octaves == 0) {
        return space;  // image too small to detect anything
    }

    const std::vector<float> sigmas = dog_level_sigmas(params_);
    FloatImage base = gaussian_blur(luminance, sigmas[0]);

    for (int o = 0; o < octaves; ++o) {
        std::vector<FloatImage> levels;
        levels.reserve(static_cast<std::size_t>(s_count + 3));
        levels.push_back(std::move(base));  // base is reassigned below
        for (int i = 1; i < s_count + 3; ++i) {
            levels.push_back(gaussian_blur(levels.back(), sigmas[static_cast<std::size_t>(i)]));
        }
        std::vector<FloatImage> dogs;
        dogs.reserve(static_cast<std::size_t>(s_count + 2));
        for (std::size_t i = 0; i + 1 < levels.size(); ++i) {
            dogs.push_back(subtract(levels[i + 1], levels[i]));
        }
        // Level S has twice the base blur, so halving it gives the next
        // octave's base at exactly base_sigma in the new pixel units.
        base = downsample_half_impl(levels[static_cast<std::size_t>(s_count)]);
        space.gaussians.push_back(std::move(levels));
        space.dogs.push_back(std::move(dogs));
    }
    return space;
}

std::vector<Detection> DogDetector::detect(const ScaleSpace& space) const {
    std::vector<Detection> out;
    const int s_count = space.scales_per_octave;
    const float prelim = 0.5F * params_.contrast_threshold / static_cast<float>(s_count);
    const float r = params_.edge_ratio;

    for (int o = 0; o < space.octaves(); ++o) {
        const auto& dogs = space.dogs[static_cast<std::size_t>(o)];
        const int w = dogs[0].width();
        const int h = dogs[0].height();
        const float octave_factor = std::ldexp(1.0F, o);

        for (int s = 1; s <= s_count; ++s) {
            const FloatImage& level = dogs[static_cast<std::size_t>(s)];
            for (int y = params_.border; y < h - params_.border; ++y) {
                for (int x = params_.border; x < w - params_.border; ++x) {
                    const float v = level.at(x, y);
                    if (std::abs(v) <= prelim || !is_extremum(dogs, s, x, y, v)) continue;

                    // Subpixel refinement: fit a quadratic in (x, y, scale) and
                    // move to the neighbour sample while the offset exceeds 0.5.
                    int xi = x, yi = y, si = s;
                    Eigen::Vector3f offset = Eigen::Vector3f::Zero();
                    Eigen::Vector3f grad = Eigen::Vector3f::Zero();
                    bool converged = false;
                    for (int it = 0; it < params_.refine_iterations; ++it) {
                        const FloatImage& prev = dogs[static_cast<std::size_t>(si - 1)];
                        const FloatImage& cur = dogs[static_cast<std::size_t>(si)];
                        const FloatImage& next = dogs[static_cast<std::size_t>(si + 1)];
                        const float c = cur.at(xi, yi);
                        grad << 0.5F * (cur.at(xi + 1, yi) - cur.at(xi - 1, yi)),
                            0.5F * (cur.at(xi, yi + 1) - cur.at(xi, yi - 1)),
                            0.5F * (next.at(xi, yi) - prev.at(xi, yi));
                        const float dxx = cur.at(xi + 1, yi) + cur.at(xi - 1, yi) - 2.0F * c;
                        const float dyy = cur.at(xi, yi + 1) + cur.at(xi, yi - 1) - 2.0F * c;
                        const float dss = next.at(xi, yi) + prev.at(xi, yi) - 2.0F * c;
                        const float dxy = 0.25F * (cur.at(xi + 1, yi + 1) - cur.at(xi - 1, yi + 1) -
                                                   cur.at(xi + 1, yi - 1) + cur.at(xi - 1, yi - 1));
                        const float dxs = 0.25F * (next.at(xi + 1, yi) - next.at(xi - 1, yi) -
                                                   prev.at(xi + 1, yi) + prev.at(xi - 1, yi));
                        const float dys = 0.25F * (next.at(xi, yi + 1) - next.at(xi, yi - 1) -
                                                   prev.at(xi, yi + 1) + prev.at(xi, yi - 1));
                        Eigen::Matrix3f hess;
                        hess << dxx, dxy, dxs, dxy, dyy, dys, dxs, dys, dss;
                        offset = -hess.colPivHouseholderQr().solve(grad);
                        if (!offset.allFinite()) break;
                        if (offset.cwiseAbs().maxCoeff() < 0.5F) {
                            converged = true;
                            break;
                        }
                        xi += static_cast<int>(std::lround(offset.x()));
                        yi += static_cast<int>(std::lround(offset.y()));
                        si += static_cast<int>(std::lround(offset.z()));
                        if (si < 1 || si > s_count || xi < params_.border || xi >= w - params_.border ||
                            yi < params_.border || yi >= h - params_.border) {
                            break;
                        }
                    }
                    if (!converged) continue;

                    const FloatImage& cur = dogs[static_cast<std::size_t>(si)];
                    const float contrast = cur.at(xi, yi) + 0.5F * grad.dot(offset);
                    if (std::abs(contrast) * static_cast<float>(s_count) < params_.contrast_threshold) continue;

                    // Edge rejection (Lowe 2004 §4.1): ratio of principal
                    // curvatures from the 2x2 spatial Hessian.
                    const float c = cur.at(xi, yi);
                    const float dxx = cur.at(xi + 1, yi) + cur.at(xi - 1, yi) - 2.0F * c;
                    const float dyy = cur.at(xi, yi + 1) + cur.at(xi, yi - 1) - 2.0F * c;
                    const float dxy = 0.25F * (cur.at(xi + 1, yi + 1) - cur.at(xi - 1, yi + 1) -
                                               cur.at(xi + 1, yi - 1) + cur.at(xi - 1, yi - 1));
                    const float tr = dxx + dyy;
                    const float det = dxx * dyy - dxy * dxy;
                    if (det <= 0.0F || tr * tr * r >= (r + 1.0F) * (r + 1.0F) * det) continue;

                    Detection d;
                    d.octave = o;
                    d.layer = si;
                    d.octave_x = static_cast<float>(xi) + offset.x();
                    d.octave_y = static_cast<float>(yi) + offset.y();
                    d.octave_sigma = space.base_sigma *
                                     std::pow(2.0F, (static_cast<float>(si) + offset.z()) / static_cast<float>(s_count));
                    d.response = std::abs(contrast);
                    d.keypoint.x = d.octave_x * octave_factor;
                    d.keypoint.y = d.octave_y * octave_factor;
                    d.keypoint.scale = d.octave_sigma * octave_factor;

                    // Dominant orientation(s): gradient histogram over a
                    // Gaussian-weighted window (Lowe 2004 §5).
                    const FloatImage& g = space.gaussians[static_cast<std::size_t>(o)][static_cast<std::size_t>(si)];
                    const float win_sigma = 1.5F * d.octave_sigma;
                    const int radius = static_cast<int>(std::lround(3.0F * win_sigma));
                    const int bins = params_.orientation_bins;
                    std::vector<float> hist(static_cast<std::size_t>(bins), 0.0F);
                    for (int dy = -radius; dy <= radius; ++dy) {
                        for (int dx = -radius; dx <= radius; ++dx) {
                            const int px = xi + dx, py = yi + dy;
                            if (px <= 0 || py <= 0 || px >= w - 1 || py >= h - 1) continue;
                            const float gx = g.at(px + 1, py) - g.at(px - 1, py);
                            const float gy = g.at(px, py + 1) - g.at(px, py - 1);
                            const float weight = std::exp(-static_cast<float>(dx * dx + dy * dy) /
                                                          (2.0F * win_sigma * win_sigma));
                            float angle = std::atan2(gy, gx);
                            if (angle < 0.0F) angle += kTwoPi;
                            int bin = static_cast<int>(std::floor(angle / kTwoPi * static_cast<float>(bins)));
                            bin = std::clamp(bin, 0, bins - 1);
                            hist[static_cast<std::size_t>(bin)] += weight * std::sqrt(gx * gx + gy * gy);
                        }
                    }
                    // Circular [1 4 6 4 1]/16 smoothing before peak picking.
                    std::vector<float> smooth(hist.size());
                    for (int i = 0; i < bins; ++i) {
                        const auto at = [&](int j) { return hist[static_cast<std::size_t>((j + bins) % bins)]; };
                        smooth[static_cast<std::size_t>(i)] =
                            (at(i - 2) + at(i + 2)) * (1.0F / 16.0F) + (at(i - 1) + at(i + 1)) * (4.0F / 16.0F) +
                            at(i) * (6.0F / 16.0F);
                    }
                    const float peak = *std::max_element(smooth.begin(), smooth.end());
                    if (peak <= 0.0F) continue;
                    for (int i = 0; i < bins; ++i) {
                        const float left = smooth[static_cast<std::size_t>((i - 1 + bins) % bins)];
                        const float mid = smooth[static_cast<std::size_t>(i)];
                        const float right = smooth[static_cast<std::size_t>((i + 1) % bins)];
                        if (mid < params_.orientation_peak_ratio * peak || mid <= left || mid <= right) continue;
                        const float shift = 0.5F * (left - right) / (left - 2.0F * mid + right);
                        float angle = (static_cast<float>(i) + 0.5F + shift) * kTwoPi / static_cast<float>(bins);
                        angle = std::fmod(angle + kTwoPi, kTwoPi);
                        Detection oriented = d;
                        oriented.keypoint.orientation = angle;
                        out.push_back(oriented);
                    }
                }
            }
        }
    }
    return out;
}

std::vector<Detection> detect_in_window(const DogDetector& detector, const ScaleSpace& space,
                                        float x_min, float y_min, float x_max, float y_max) {
    // Margin (octave pixels) so the detector's border skip, the extremum
    // neighbourhood and the orientation window all see real pixels.
    const int margin = detector.params().border + 24;
    ScaleSpace cropped;
    cropped.scales_per_octave = space.scales_per_octave;
    cropped.base_sigma = space.base_sigma;
    std::vector<int> origin_x;
    std::vector<int> origin_y;
    const auto crop = [](const FloatImage& image, int x0, int y0, int w, int h) {
        FloatImage out(w, h);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) out.at(x, y) = image.at(x0 + x, y0 + y);
        }
        return out;
    };
    for (int o = 0; o < space.octaves(); ++o) {
        const auto& gaussians = space.gaussians[static_cast<std::size_t>(o)];
        const auto& dogs = space.dogs[static_cast<std::size_t>(o)];
        const float factor = std::ldexp(1.0F, o);
        const int full_w = dogs[0].width();
        const int full_h = dogs[0].height();
        const int x0 = std::clamp(static_cast<int>(std::floor(x_min / factor)) - margin, 0, full_w - 1);
        const int y0 = std::clamp(static_cast<int>(std::floor(y_min / factor)) - margin, 0, full_h - 1);
        const int x1 = std::clamp(static_cast<int>(std::ceil(x_max / factor)) + margin + 1, x0 + 1, full_w);
        const int y1 = std::clamp(static_cast<int>(std::ceil(y_max / factor)) + margin + 1, y0 + 1, full_h);
        origin_x.push_back(x0);
        origin_y.push_back(y0);
        std::vector<FloatImage> g;
        for (const FloatImage& level : gaussians) g.push_back(crop(level, x0, y0, x1 - x0, y1 - y0));
        std::vector<FloatImage> d;
        for (const FloatImage& level : dogs) d.push_back(crop(level, x0, y0, x1 - x0, y1 - y0));
        cropped.gaussians.push_back(std::move(g));
        cropped.dogs.push_back(std::move(d));
    }
    std::vector<Detection> found = detector.detect(cropped);
    std::vector<Detection> out;
    for (Detection& d : found) {
        const float factor = std::ldexp(1.0F, d.octave);
        d.octave_x += static_cast<float>(origin_x[static_cast<std::size_t>(d.octave)]);
        d.octave_y += static_cast<float>(origin_y[static_cast<std::size_t>(d.octave)]);
        d.keypoint.x = d.octave_x * factor;
        d.keypoint.y = d.octave_y * factor;
        if (d.keypoint.x >= x_min && d.keypoint.x <= x_max && d.keypoint.y >= y_min &&
            d.keypoint.y <= y_max) {
            out.push_back(d);
        }
    }
    return out;
}

}  // namespace alphashape
