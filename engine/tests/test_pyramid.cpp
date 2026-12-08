// test_pyramid.cpp -- Gaussian/Laplacian pyramids and the multi-band blend core.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/algorithm/texture/pyramid.hpp"
#include "image/image.hpp"

namespace alphashape {
namespace texturing {
namespace {

FloatImage noise_plane(int w, int h) {
    FloatImage f(w, h);
    std::uint32_t s = 12345U;
    for (float& v : f.pixels()) {
        s = s * 1664525U + 1013904223U;
        v = static_cast<float>((s >> 8) & 0xFFFFU) / 257.0F;
    }
    return f;
}

Image constant_image(int w, int h, std::uint8_t v) {
    Image im(w, h, 3);
    std::fill(im.data(), im.data() + im.size_bytes(), v);
    return im;
}

FloatImage step_weight(int w, int h, int split, bool left) {
    FloatImage f(w, h, 0.0F);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            f.at(x, y) = ((x < split) == left) ? 1.0F : 0.0F;
        }
    }
    return f;
}

TEST(Pyramid, ReconstructsIdentity) {
    for (const auto& dims : {std::pair<int, int>{64, 64}, std::pair<int, int>{67, 45}, std::pair<int, int>{130, 33}}) {
        const FloatImage src = noise_plane(dims.first, dims.second);
        const auto lap = laplacian_pyramid(gaussian_pyramid(src, {}));
        const FloatImage back = reconstruct_from_laplacian(lap);
        ASSERT_EQ(back.width(), src.width());
        ASSERT_EQ(back.height(), src.height());
        float worst = 0.0F;
        for (std::size_t i = 0; i < src.pixels().size(); ++i) {
            worst = std::max(worst, std::fabs(src.pixels()[i] - back.pixels()[i]));
        }
        EXPECT_LE(worst, 1e-3F);  // values span 0..255, float rounding only
    }
}

TEST(Pyramid, LevelCounts) {
    EXPECT_EQ(pyramid_level_count(64, 64, 0), 4);
    EXPECT_EQ(pyramid_level_count(4096, 4096, 0), 6);
    EXPECT_EQ(pyramid_level_count(100, 1000, 0), 4);
    EXPECT_EQ(pyramid_level_count(4, 4, 0), 1);
    EXPECT_EQ(pyramid_level_count(64, 64, 2), 2);
    EXPECT_EQ(pyramid_level_count(8, 8, 50), 4);

    const auto g = gaussian_pyramid(noise_plane(67, 45), {});
    ASSERT_EQ(g.size(), static_cast<std::size_t>(pyramid_level_count(67, 45, 0)));
    EXPECT_EQ(g[1].width(), 34);
    EXPECT_EQ(g[1].height(), 23);
    EXPECT_THROW(gaussian_pyramid(FloatImage{}, {}), ValueError);
}

TEST(Pyramid, FlatImageStaysFlat) {
    const FloatImage flat(50, 37, 90.0F);
    for (const FloatImage& lv : gaussian_pyramid(flat, {})) {
        for (float v : lv.pixels()) {
            ASSERT_NEAR(v, 90.0F, 1e-3F);
        }
    }
}

TEST(Multiband, EqualWeightsAverage) {
    Image a(48, 40, 3);
    for (int y = 0; y < 40; ++y) {
        for (int x = 0; x < 48; ++x) {
            for (int c = 0; c < 3; ++c) {
                a.at(x, y, c) = static_cast<std::uint8_t>((x * 5 + y * 3 + c * 40) % 256);
            }
        }
    }
    const Image b = a;
    const FloatImage w(48, 40, 1.0F);
    Image out(48, 40, 3);
    multiband_blend(out, {{&a, &w}, {&b, &w}}, {});
    for (std::size_t i = 0; i < a.size_bytes(); ++i) {
        ASSERT_EQ(out.data()[i], a.data()[i]) << "byte " << i;
    }
}

TEST(Multiband, HardSeamIsSmoothed) {
    const int w = 256;
    const int h = 16;
    const Image a = constant_image(w, h, 100);
    const Image b = constant_image(w, h, 120);
    const FloatImage wa = step_weight(w, h, w / 2, true);
    const FloatImage wb = step_weight(w, h, w / 2, false);
    MultibandOptions opt;
    opt.levels = 6;
    Image out(w, h, 3);
    multiband_blend(out, {{&a, &wa}, {&b, &wb}}, opt);
    int first = -1;
    int last = -1;
    int worst = 0;
    for (int x = 0; x < w; ++x) {
        const int v = out.at(x, 4, 1);
        if (x > 0) {
            worst = std::max(worst, std::abs(v - static_cast<int>(out.at(x - 1, 4, 1))));
        }
        if (v != 100 && first < 0) {
            first = x;
        }
        if (v != 120) {
            last = x;
        }
    }
    EXPECT_LE(worst, 4);
    ASSERT_GE(first, 0);
    EXPECT_LE(last - first, 1 << 6);
    EXPECT_EQ(out.at(2, 4, 0), 100);
    EXPECT_EQ(out.at(w - 3, 4, 0), 120);
}

TEST(Multiband, ZeroWeightIgnored) {
    const Image a = constant_image(40, 30, 77);
    const Image b = constant_image(40, 30, 200);
    const FloatImage wa(40, 30, 1.0F);
    const FloatImage wz(40, 30, 0.0F);
    Image out(40, 30, 3);
    multiband_blend(out, {{&a, &wa}, {&b, &wz}}, {});
    for (std::size_t i = 0; i < out.size_bytes(); ++i) {
        ASSERT_EQ(out.data()[i], 77);
    }
    // Pixels nobody covers keep the background.
    Image bg = constant_image(40, 30, 9);
    multiband_blend(bg, {{&b, &wz}}, {});
    EXPECT_EQ(bg.at(5, 5, 2), 9);
}

TEST(Multiband, Deterministic) {
    Image a(70, 50, 3);
    Image b(70, 50, 3);
    for (std::size_t i = 0; i < a.size_bytes(); ++i) {
        a.data()[i] = static_cast<std::uint8_t>((i * 7) % 251);
        b.data()[i] = static_cast<std::uint8_t>((i * 13 + 5) % 241);
    }
    FloatImage wa = noise_plane(70, 50);
    FloatImage wb = noise_plane(70, 50);
    for (float& v : wa.pixels()) { v /= 255.0F; }
    for (float& v : wb.pixels()) { v = 1.0F - v / 255.0F; }
    Image o1(70, 50, 3);
    Image o2(70, 50, 3);
    multiband_blend(o1, {{&a, &wa}, {&b, &wb}}, {});
    multiband_blend(o2, {{&a, &wa}, {&b, &wb}}, {});
    for (std::size_t i = 0; i < o1.size_bytes(); ++i) {
        ASSERT_EQ(o1.data()[i], o2.data()[i]);
    }
}

TEST(Multiband, RejectsMismatchedSizes) {
    const Image a = constant_image(10, 10, 1);
    const FloatImage w(11, 10, 1.0F);
    Image out(10, 10, 3);
    EXPECT_THROW(multiband_blend(out, {{&a, &w}}, {}), ValueError);
}

}  // namespace
}  // namespace texturing
}  // namespace alphashape
