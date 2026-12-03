// WP-15.9: defocus detection, the guided filter and mask edge refinement. Every
// scene is synthetic (a textured subject, optionally blurred in a region), so
// these tests run on every lane.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"
#include "common/algorithm/mask/guided_filter.hpp"
#include "common/algorithm/mask/mask_ops.hpp"
#include "common/algorithm/photos/defocus.hpp"
#include "defocus_scene.hpp"
#include "image/image.hpp"
#include "image/operators/downsample.hpp"

namespace alphashape {
namespace {

using scene::make_defocus_scene;
using scene::SceneRect;

std::size_t at_index(int x, int y, int width) {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
           static_cast<std::size_t>(x);
}

double fraction_masked(const Mask& mask) {
    std::size_t masked = 0;
    for (const std::uint8_t byte : mask.data) {
        masked += mask_byte_set(byte) ? 0U : 1U;
    }
    return static_cast<double>(masked) / static_cast<double>(mask.data.size());
}

// -- box mean and guided filter ---------------------------------------------

/// The definition of the clamped box mean, written the slow way.
std::vector<float> naive_box_mean(const std::vector<float>& plane, int w, int h, int r) {
    std::vector<float> out(plane.size());
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            double sum = 0.0;
            int count = 0;
            for (int yy = std::max(0, y - r); yy <= std::min(h - 1, y + r); ++yy) {
                for (int xx = std::max(0, x - r); xx <= std::min(w - 1, x + r); ++xx) {
                    sum += static_cast<double>(plane[at_index(xx, yy, w)]);
                    ++count;
                }
            }
            out[at_index(x, y, w)] = static_cast<float>(sum / static_cast<double>(count));
        }
    }
    return out;
}

FloatImage random_image(int w, int h, unsigned seed) {
    std::mt19937 engine(seed);
    FloatImage image(w, h);
    for (float& value : image.pixels()) {
        value = static_cast<float>(rng::unit_interval(engine));
    }
    return image;
}

TEST(GuidedFilter, BoxMeanMatchesDefinition) {
    const FloatImage image = random_image(23, 17, 5U);
    for (const int radius : {0, 1, 3, 8, 40}) {
        const std::vector<float> fast = mask::box_mean(image.pixels(), 23, 17, radius);
        const std::vector<float> slow = naive_box_mean(image.pixels(), 23, 17, radius);
        ASSERT_EQ(fast.size(), slow.size());
        for (std::size_t i = 0; i < fast.size(); ++i) {
            EXPECT_NEAR(fast[i], slow[i], 1e-5F) << "radius " << radius << " index " << i;
        }
    }
    EXPECT_THROW(mask::box_mean(image.pixels(), 23, 17, -1), ValueError);
    EXPECT_THROW(mask::box_mean(image.pixels(), 22, 17, 2), ValueError);
    EXPECT_THROW(mask::box_mean(image.pixels(), 0, 17, 2), ValueError);
}

TEST(GuidedFilter, ConstantInputIsUnchanged) {
    const FloatImage guide = random_image(20, 14, 6U);
    const FloatImage input(20, 14, 0.7F);
    const FloatImage out = mask::guided_filter(guide, input, 3, 1e-2);
    for (const float value : out.pixels()) {
        EXPECT_NEAR(value, 0.7F, 1e-5F);
    }
}

TEST(GuidedFilter, GuideEqualInputKeepsAStepEdge) {
    FloatImage step(32, 12);
    for (int y = 0; y < 12; ++y) {
        for (int x = 0; x < 32; ++x) {
            step.at(x, y) = x < 16 ? 0.0F : 1.0F;
        }
    }
    const FloatImage out = mask::guided_filter(step, step, 2, 1e-6);
    for (int y = 0; y < 12; ++y) {
        for (int x = 0; x < 32; ++x) {
            EXPECT_NEAR(out.at(x, y), step.at(x, y), 1e-3F) << x << "," << y;
        }
    }
}

TEST(GuidedFilter, HugeEpsilonIsTwoBoxMeans) {
    // With a huge eps the slope is zero and the output is the box mean of the box
    // mean of the input, whatever the guide is.
    const FloatImage guide = random_image(21, 15, 7U);
    const FloatImage input = random_image(21, 15, 8U);
    const FloatImage out = mask::guided_filter(guide, input, 2, 1e9);
    const std::vector<float> expected =
        naive_box_mean(naive_box_mean(input.pixels(), 21, 15, 2), 21, 15, 2);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(out.pixels()[i], expected[i], 1e-4F) << i;
    }
}

TEST(GuidedFilter, RejectsBadArguments) {
    const FloatImage a(8, 8, 0.5F);
    const FloatImage b(8, 9, 0.5F);
    EXPECT_THROW(mask::guided_filter(a, b, 2, 1e-2), ValueError);
    EXPECT_THROW(mask::guided_filter(a, a, -1, 1e-2), ValueError);
    EXPECT_THROW(mask::guided_filter(a, a, 2, -1.0), ValueError);
    EXPECT_THROW(mask::guided_filter(FloatImage(), FloatImage(), 2, 1e-2), ValueError);
}

TEST(GuidedFilter, RefineEdgesSnapsAMaskToTheGuide) {
    // The guide has a clean vertical edge between columns 15 and 16. The mask's
    // edge is one pixel off, in either direction; guided by the photo it moves
    // back onto the edge.
    constexpr int kW = 32;
    constexpr int kH = 16;
    FloatImage guide(kW, kH);
    Mask truth;
    truth.width = kW;
    truth.height = kH;
    truth.data.assign(static_cast<std::size_t>(kW) * static_cast<std::size_t>(kH), 0);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            guide.at(x, y) = x < 16 ? 0.1F : 0.9F;
            truth.data[at_index(x, y, kW)] = x < 16 ? 0 : 255;
        }
    }
    EXPECT_EQ(mask::refine_edges(truth, guide).data, truth.data);

    for (const int edge : {15, 17}) {
        Mask off = truth;
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                off.data[at_index(x, y, kW)] = x < edge ? 0 : 255;
            }
        }
        const Mask refined = mask::refine_edges(off, guide);
        EXPECT_EQ(refined.data, truth.data) << "edge at " << edge;
        EXPECT_EQ(refined.width, kW);
        EXPECT_EQ(refined.height, kH);
    }
    EXPECT_THROW(mask::refine_edges(truth, FloatImage(kW, kH + 1)), ValueError);
}

// -- defocus ----------------------------------------------------------------

TEST(Defocus, SharpImageYieldsEmptyMask) {
    // Texture everywhere: nothing is out of focus.
    const FloatImage sharp = make_defocus_scene(1024, 768, 21U, 0.0, {}, 0.0);
    const Mask mask = detect_defocus(sharp);
    ASSERT_EQ(mask.width, 1024);
    ASSERT_EQ(mask.height, 768);
    ASSERT_TRUE(mask.is_valid());
    EXPECT_EQ(mask.source, "defocus");
    EXPECT_LT(fraction_masked(mask), 0.01);

    // A photo without any texture has a median response of zero: nothing masked.
    const FloatImage flat(256, 192, 0.4F);
    EXPECT_DOUBLE_EQ(fraction_masked(detect_defocus(flat)), 0.0);
}

TEST(Defocus, FindsTheBlurredRegion) {
    const SceneRect blurred{0, 0, 300, 576};
    const FloatImage image = make_defocus_scene(768, 576, 22U, 0.0, {blurred}, 8.0);
    const Mask mask = detect_defocus(image);
    ASSERT_EQ(mask.width, 768);
    // Well inside each part the answer is unambiguous (the band around the
    // boundary depends on the filter widths and is not scored).
    std::size_t inside_masked = 0;
    std::size_t inside_total = 0;
    std::size_t outside_masked = 0;
    std::size_t outside_total = 0;
    for (int y = 0; y < 576; ++y) {
        for (int x = 0; x < 768; ++x) {
            const bool masked = !mask_byte_set(mask.data[at_index(x, y, 768)]);
            if (x < 300 - 16) {
                ++inside_total;
                inside_masked += masked ? 1U : 0U;
            } else if (x >= 300 + 16) {
                ++outside_total;
                outside_masked += masked ? 1U : 0U;
            }
        }
    }
    EXPECT_GE(static_cast<double>(inside_masked) / static_cast<double>(inside_total), 0.95);
    EXPECT_LE(static_cast<double>(outside_masked) / static_cast<double>(outside_total), 0.02);
}

TEST(Defocus, ResponseDropsInBlur) {
    const SceneRect blurred{0, 0, 300, 576};
    const FloatImage image = make_defocus_scene(768, 576, 23U, 0.0, {blurred}, 8.0);
    const FloatImage response = defocus_response(image);
    ASSERT_EQ(response.width(), 768);
    ASSERT_EQ(response.height(), 576);
    double soft = 0.0;
    double sharp = 0.0;
    std::size_t soft_count = 0;
    std::size_t sharp_count = 0;
    for (int y = 40; y < 536; ++y) {
        for (int x = 40; x < 728; ++x) {
            if (x < 270) {
                soft += static_cast<double>(response.at(x, y));
                ++soft_count;
            } else if (x >= 340) {
                sharp += static_cast<double>(response.at(x, y));
                ++sharp_count;
            }
        }
    }
    soft /= static_cast<double>(soft_count);
    sharp /= static_cast<double>(sharp_count);
    EXPECT_GT(sharp, 0.0);
    EXPECT_LT(soft, 0.25 * sharp);
}

TEST(Defocus, ResponseIsScaleInvariant) {
    // The same scene at half size: the sigmas, radii and component size scale
    // with the image, so the same regions are found.
    const SceneRect blurred{0, 0, 360, 768};
    const FloatImage full = make_defocus_scene(1024, 768, 24U, 1.5, {blurred}, 8.0);
    const FloatImage half = downsample_box(full, 2);
    ASSERT_EQ(half.width(), 512);
    ASSERT_EQ(half.height(), 384);
    const Mask mask_full = detect_defocus(full);
    const Mask mask_half = detect_defocus(half);
    ASSERT_EQ(mask_half.width, 512);
    std::size_t inter = 0;
    std::size_t uni = 0;
    for (int y = 0; y < 768; ++y) {
        for (int x = 0; x < 1024; ++x) {
            const bool a = !mask_byte_set(mask_full.data[at_index(x, y, 1024)]);
            const bool b = !mask_byte_set(mask_half.data[at_index(x / 2, y / 2, 512)]);
            inter += (a && b) ? 1U : 0U;
            uni += (a || b) ? 1U : 0U;
        }
    }
    ASSERT_GT(uni, 0U);
    EXPECT_GT(inter, 0U);
    EXPECT_GE(static_cast<double>(inter) / static_cast<double>(uni), 0.9);
}

TEST(Defocus, LargePhotoUsesAWorkingCopy) {
    // 3200 px long: analysed on a downsampled copy, answered at full size.
    const FloatImage wide = make_defocus_scene(3200, 160, 25U, 0.0, {}, 0.0);
    const Mask mask = detect_defocus(wide);
    EXPECT_EQ(mask.width, 3200);
    EXPECT_EQ(mask.height, 160);
    EXPECT_LT(fraction_masked(mask), 0.01);
    const FloatImage response = defocus_response(wide);
    EXPECT_EQ(response.width(), 3200);
    EXPECT_EQ(response.height(), 160);
}

TEST(Defocus, MinComponentDropsSpecks) {
    // One tiny blurred patch is smaller than min_component_px: not reported.
    const SceneRect speck{200, 200, 206, 206};
    const FloatImage image = make_defocus_scene(512, 384, 26U, 0.0, {speck}, 8.0);
    DefocusOptions options;
    options.min_component_px = 4096;
    EXPECT_DOUBLE_EQ(fraction_masked(detect_defocus(image, options)), 0.0);
}

TEST(Defocus, RejectsBadOptions) {
    const FloatImage image(64, 64, 0.5F);
    EXPECT_THROW(detect_defocus(FloatImage()), ValueError);
    DefocusOptions bad;
    bad.dog_sigma2 = bad.dog_sigma1;
    EXPECT_THROW(detect_defocus(image, bad), ValueError);
    bad = DefocusOptions{};
    bad.guided_radius = 0;
    EXPECT_THROW(defocus_response(image, bad), ValueError);
    bad = DefocusOptions{};
    bad.guided_eps = 0.0;
    EXPECT_THROW(detect_defocus(image, bad), ValueError);
    bad = DefocusOptions{};
    bad.relative_threshold = 1.5;
    EXPECT_THROW(detect_defocus(image, bad), ValueError);
    bad = DefocusOptions{};
    bad.min_component_px = -1;
    EXPECT_THROW(detect_defocus(image, bad), ValueError);
}

}  // namespace
}  // namespace alphashape
