// The scale-space blur and pyramid must return exactly the bits of the
// one-pixel-at-a-time definition on every instruction-set tier: keypoints and
// descriptors depend on them, so "close" is not good enough.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "common/algorithm/feature/dog_detector.hpp"

namespace alphashape {
namespace {

/// The definition the optimised kernels must reproduce: per pixel, taps added
/// in ascending order starting from zero, edge-clamped reads.
FloatImage reference_blur(const FloatImage& image, float sigma) {
    if (sigma <= 0.0F || image.empty()) return image;
    const std::vector<float> kernel = gaussian_kernel(sigma);
    const int radius = static_cast<int>(kernel.size() / 2);
    FloatImage tmp(image.width(), image.height());
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            float acc = 0.0F;
            for (int i = -radius; i <= radius; ++i) {
                acc += kernel[static_cast<std::size_t>(i + radius)] * image.at_clamped(x + i, y);
            }
            tmp.at(x, y) = acc;
        }
    }
    FloatImage out(image.width(), image.height());
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            float acc = 0.0F;
            for (int i = -radius; i <= radius; ++i) {
                acc += kernel[static_cast<std::size_t>(i + radius)] * tmp.at_clamped(x, y + i);
            }
            out.at(x, y) = acc;
        }
    }
    return out;
}

/// The pyramid as the plain definition builds it.
void reference_pyramid(const FloatImage& luminance, const DogParams& params,
                       std::vector<std::vector<FloatImage>>& gaussians,
                       std::vector<std::vector<FloatImage>>& dogs) {
    const int s_count = params.scales_per_octave;
    const int octaves = dog_octave_count(luminance.width(), luminance.height(), params);
    const std::vector<float> sigmas = dog_level_sigmas(params);
    FloatImage base = reference_blur(luminance, sigmas[0]);
    for (int o = 0; o < octaves; ++o) {
        std::vector<FloatImage> levels{base};
        for (int i = 1; i < s_count + 3; ++i) {
            levels.push_back(reference_blur(levels.back(), sigmas[static_cast<std::size_t>(i)]));
        }
        std::vector<FloatImage> d;
        for (std::size_t i = 0; i + 1 < levels.size(); ++i) {
            FloatImage diff(levels[i].width(), levels[i].height());
            for (std::size_t p = 0; p < diff.pixels().size(); ++p) {
                diff.pixels()[p] = levels[i + 1].pixels()[p] - levels[i].pixels()[p];
            }
            d.push_back(std::move(diff));
        }
        base = dog_downsample_half(levels[static_cast<std::size_t>(s_count)]);
        gaussians.push_back(std::move(levels));
        dogs.push_back(std::move(d));
    }
}

bool same_bits(const FloatImage& a, const FloatImage& b) {
    return a.width() == b.width() && a.height() == b.height() &&
           std::memcmp(a.pixels().data(), b.pixels().data(), a.pixels().size() * sizeof(float)) == 0;
}

/// Uniform in [0, 1) straight from the engine (portable across standard libraries).
float unit(std::mt19937& rng) { return static_cast<float>(rng() & 0xFFFFFFU) / 16777216.0F; }

FloatImage noise_image(int w, int h, unsigned seed) {
    std::mt19937 rng(seed);
    FloatImage image(w, h);
    for (float& p : image.pixels()) p = unit(rng);
    return image;
}

/// Blobs, edges, a gradient and noise at several scales: texture shaped like a
/// photograph rather than white noise.
FloatImage photo_like_image(int w, int h) {
    std::mt19937 rng(7);
    FloatImage image(w, h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float fx = static_cast<float>(x);
            const float fy = static_cast<float>(y);
            float v = 0.3F + 0.2F * fx / static_cast<float>(w);
            v += 0.15F * std::sin(fx * 0.05F) * std::cos(fy * 0.07F);
            v += 0.10F * std::sin(fx * 0.31F + fy * 0.23F);
            if (((x / 37) + (y / 29)) % 2 == 0) v += 0.2F;  // hard edges
            const float dx = fx - 0.6F * static_cast<float>(w);
            const float dy = fy - 0.4F * static_cast<float>(h);
            v += 0.3F * std::exp(-(dx * dx + dy * dy) / 200.0F);
            image.at(x, y) = std::clamp(v + (unit(rng) - 0.5F) * 0.06F, 0.0F, 1.0F);
        }
    }
    return image;
}

struct Shape {
    int w;
    int h;
};

class DogScaleSpaceTest : public ::testing::Test {
protected:
    void SetUp() override { previous_ = gaussian_blur_set_isa_cap(BlurIsa::Avx2); }
    void TearDown() override { gaussian_blur_set_isa_cap(previous_); }
    BlurIsa previous_ = BlurIsa::Avx2;
};

TEST_F(DogScaleSpaceTest, BlurMatchesReferenceOnEveryTier) {
    const std::vector<Shape> shapes = {{1, 1},  {3, 5},   {7, 2},   {8, 8},   {15, 9},
                                       {16, 16}, {17, 33}, {31, 40}, {64, 48}, {131, 97}};
    const std::vector<float> sigmas = {0.3F, 1.0F, 1.52F, 2.45F, 4.0F};
    for (const BlurIsa isa : gaussian_blur_available_isas()) {
        for (const Shape& s : shapes) {
            const FloatImage image = noise_image(s.w, s.h, static_cast<unsigned>(s.w * 131 + s.h));
            for (const float sigma : sigmas) {
                EXPECT_TRUE(same_bits(gaussian_blur_isa(isa, image, sigma), reference_blur(image, sigma)))
                    << "isa " << static_cast<int>(isa) << " " << s.w << "x" << s.h << " sigma " << sigma;
            }
        }
    }
}

TEST_F(DogScaleSpaceTest, BlurOfPhotoLikeImageMatchesReference) {
    const FloatImage image = photo_like_image(317, 211);
    for (const BlurIsa isa : gaussian_blur_available_isas()) {
        EXPECT_TRUE(same_bits(gaussian_blur_isa(isa, image, 1.6F), reference_blur(image, 1.6F)))
            << "isa " << static_cast<int>(isa);
    }
}

TEST_F(DogScaleSpaceTest, PyramidMatchesReferenceOnEveryTier) {
    const DogParams params;
    const std::vector<FloatImage> images = {noise_image(203, 151, 3), photo_like_image(320, 240)};
    for (const FloatImage& image : images) {
        std::vector<std::vector<FloatImage>> ref_g;
        std::vector<std::vector<FloatImage>> ref_d;
        reference_pyramid(image, params, ref_g, ref_d);
        for (const BlurIsa isa : gaussian_blur_available_isas()) {
            gaussian_blur_set_isa_cap(isa);
            const ScaleSpace space = DogDetector(params).build_scale_space(image);
            ASSERT_EQ(space.gaussians.size(), ref_g.size());
            for (std::size_t o = 0; o < ref_g.size(); ++o) {
                ASSERT_EQ(space.gaussians[o].size(), ref_g[o].size());
                for (std::size_t i = 0; i < ref_g[o].size(); ++i) {
                    EXPECT_TRUE(same_bits(space.gaussians[o][i], ref_g[o][i]))
                        << "gaussian " << o << "/" << i << " isa " << static_cast<int>(isa);
                }
                for (std::size_t i = 0; i < ref_d[o].size(); ++i) {
                    EXPECT_TRUE(same_bits(space.dogs[o][i], ref_d[o][i]))
                        << "dog " << o << "/" << i << " isa " << static_cast<int>(isa);
                }
            }
        }
    }
}

TEST_F(DogScaleSpaceTest, ActiveTierHonoursCap) {
    gaussian_blur_set_isa_cap(BlurIsa::Portable);
    EXPECT_EQ(gaussian_blur_active_isa(), BlurIsa::Portable);
}

}  // namespace
}  // namespace alphashape
