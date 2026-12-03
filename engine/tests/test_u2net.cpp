// WP-15.8: U2-Net preprocessing, inference and post-processing. The pure steps are
// tested directly. The model tests skip when ONNX Runtime, the model file or the
// held-out set is absent (the real model is a pinned download; see WP-15.7).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/algorithm/ml/model_manager.hpp"
#include "common/algorithm/ml/onnx_loader.hpp"
#include "common/algorithm/ml/onnx_session.hpp"
#include "common/algorithm/ml/u2net.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"

namespace alphashape {
namespace {

TEST(U2Net, ResizeIsHalfPixel) {
    // A horizontal ramp 0..255 survives a trip to 320 x 320 and back within one level.
    constexpr int kW = 640;
    constexpr int kH = 480;
    std::vector<float> ramp(static_cast<std::size_t>(kW) * static_cast<std::size_t>(kH));
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            ramp[static_cast<std::size_t>(y) * static_cast<std::size_t>(kW) +
                 static_cast<std::size_t>(x)] =
                255.0F * static_cast<float>(x) / static_cast<float>(kW - 1);
        }
    }
    const std::vector<float> small = ml::resize_plane_bilinear(ramp, kW, kH, 320, 320);
    ASSERT_EQ(small.size(), 320U * 320U);
    const std::vector<float> back = ml::resize_plane_bilinear(small, 320, 320, kW, kH);
    ASSERT_EQ(back.size(), ramp.size());
    float worst = 0.0F;
    for (std::size_t i = 0; i < ramp.size(); ++i) {
        worst = std::max(worst, std::fabs(back[i] - ramp[i]));
    }
    EXPECT_LE(worst, 1.0F);

    // Half-pixel centres: halving a 2-pixel row averages it, a constant stays put.
    const std::vector<float> two = {0.0F, 10.0F};
    const std::vector<float> one = ml::resize_plane_bilinear(two, 2, 1, 1, 1);
    ASSERT_EQ(one.size(), 1U);
    EXPECT_FLOAT_EQ(one[0], 5.0F);
    const std::vector<float> flat(9, 7.0F);
    for (const float value : ml::resize_plane_bilinear(flat, 3, 3, 5, 4)) {
        EXPECT_FLOAT_EQ(value, 7.0F);
    }
    EXPECT_THROW(ml::resize_plane_bilinear(flat, 3, 3, 0, 4), ValueError);
    EXPECT_THROW(ml::resize_plane_bilinear(flat, 4, 3, 2, 2), ValueError);
}

TEST(U2Net, PreprocessNormalisesPerChannelNchw) {
    Image image(4, 2, 3);
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 4; ++x) {
            image.at(x, y, 0) = 255;
            image.at(x, y, 1) = 0;
            image.at(x, y, 2) = 51;  // 0.2
        }
    }
    const std::vector<float> tensor = ml::u2net_preprocess(image, 8, 8);
    ASSERT_EQ(tensor.size(), 3U * 8U * 8U);
    EXPECT_NEAR(tensor[0], (1.0F - 0.485F) / 0.229F, 1e-5F);
    EXPECT_NEAR(tensor[64], (0.0F - 0.456F) / 0.224F, 1e-5F);
    EXPECT_NEAR(tensor[128 + 63], (0.2F - 0.406F) / 0.225F, 1e-5F);

    // A grey photo is replicated into the three channels.
    Image grey(2, 2, 1);
    grey.at(0, 0) = 255;
    grey.at(1, 0) = 255;
    grey.at(0, 1) = 255;
    grey.at(1, 1) = 255;
    const std::vector<float> g = ml::u2net_preprocess(grey, 2, 2);
    EXPECT_NEAR(g[0], (1.0F - 0.485F) / 0.229F, 1e-5F);
    EXPECT_NEAR(g[4], (1.0F - 0.456F) / 0.224F, 1e-5F);
    EXPECT_NEAR(g[8], (1.0F - 0.406F) / 0.225F, 1e-5F);

    EXPECT_THROW(ml::u2net_preprocess(Image(), 8, 8), ValueError);
    EXPECT_THROW(ml::u2net_preprocess(Image(2, 2, 2), 8, 8), ValueError);
}

TEST(U2Net, SigmoidGuard) {
    // A probability map is left alone.
    bool applied = true;
    const std::vector<float> probabilities = {0.0F, 0.25F, 0.5F, 1.0F};
    const std::vector<float> same = ml::u2net_postprocess(probabilities, 2, 2, 2, 2, &applied);
    EXPECT_FALSE(applied);
    for (std::size_t i = 0; i < probabilities.size(); ++i) {
        EXPECT_FLOAT_EQ(same[i], probabilities[i]);
    }

    // Logits (any value outside [0,1]) are passed through a sigmoid exactly once.
    const std::vector<float> logits = {-4.0F, 0.0F, 2.0F, 6.0F};
    const std::vector<float> mapped = ml::u2net_postprocess(logits, 2, 2, 2, 2, &applied);
    EXPECT_TRUE(applied);
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const float expected = 1.0F / (1.0F + std::exp(-logits[i]));
        EXPECT_NEAR(mapped[i], expected, 1e-6F);
        EXPECT_GE(mapped[i], 0.0F);
        EXPECT_LE(mapped[i], 1.0F);
    }

    // The result is resized to the photo size.
    const std::vector<float> up = ml::u2net_postprocess(logits, 2, 2, 6, 4);
    EXPECT_EQ(up.size(), 24U);
    EXPECT_THROW(ml::u2net_postprocess(logits, 3, 2, 6, 4), ValueError);
}

/// The verified model's bytes, or empty when the file is not in the store.
std::vector<std::uint8_t> read_model_bytes() {
    std::string path;
    try {
        const ml::ModelManager manager;
        path = manager.model_path("u2net");
        // Verify size and digest through the manager (never trust a stray file).
        if (!std::filesystem::exists(path) || manager.status("u2net") != ml::ModelStatus::Ready) {
            return {};
        }
    } catch (const std::exception&) {
        return {};
    }
    std::ifstream in(path, std::ios::binary);
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in),
                                     std::istreambuf_iterator<char>());
}

TEST(U2Net, SaliencyOnHeldOut) {
    const auto loader = ml::OnnxLoader::shared();
    if (!loader->available()) {
        GTEST_SKIP() << "ONNX Runtime not available: " << loader->unavailable_reason();
    }
    const std::vector<std::uint8_t> model = read_model_bytes();
    if (model.empty()) {
        GTEST_SKIP() << "the u2net model file is not in the model store "
                        "(place a verified u2net.onnx there, or set ALPHASHAPE_MODEL_DIR)";
    }
    const char* dir = std::getenv("ALPHASHAPE_U2NET_HELDOUT");
    if (dir == nullptr || !std::filesystem::is_directory(dir)) {
        GTEST_SKIP() << "set ALPHASHAPE_U2NET_HELDOUT to a directory of <name>.jpg|png photos "
                        "with hand-made <name>.mask.png masks";
    }

    std::vector<std::filesystem::path> photos;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        if (name.find(".mask.") != std::string::npos ||
            !has_supported_image_extension(entry.path().string())) {
            continue;
        }
        photos.push_back(entry.path());
    }
    std::sort(photos.begin(), photos.end());
    if (photos.empty()) {
        GTEST_SKIP() << "no photos in " << dir;
    }

    ml::OnnxSession session = ml::OnnxSession::create_from_memory(model, 4, loader);
    double total = 0.0;
    for (const auto& photo : photos) {
        const std::filesystem::path mask_path = photo.parent_path() / (photo.stem().string() + ".mask.png");
        ASSERT_TRUE(std::filesystem::exists(mask_path)) << mask_path;
        const Image rgb = read_image(photo.string());
        const Image truth = read_image(mask_path.string());
        ASSERT_EQ(rgb.width(), truth.width());
        ASSERT_EQ(rgb.height(), truth.height());
        const std::vector<float> map = ml::saliency(rgb, session, 4);
        ASSERT_EQ(map.size(), static_cast<std::size_t>(rgb.width()) *
                                  static_cast<std::size_t>(rgb.height()));
        std::size_t inter = 0;
        std::size_t uni = 0;
        for (int y = 0; y < rgb.height(); ++y) {
            for (int x = 0; x < rgb.width(); ++x) {
                const bool predicted =
                    map[static_cast<std::size_t>(y) * static_cast<std::size_t>(rgb.width()) +
                        static_cast<std::size_t>(x)] >= 0.5F;
                const bool expected = truth.at(x, y, 0) >= 128;
                inter += (predicted && expected) ? 1U : 0U;
                uni += (predicted || expected) ? 1U : 0U;
            }
        }
        const double iou = uni == 0 ? 1.0 : static_cast<double>(inter) / static_cast<double>(uni);
        EXPECT_GE(iou, 0.7) << photo;
        total += iou;
    }
    EXPECT_GE(total / static_cast<double>(photos.size()), 0.85);
}

}  // namespace
}  // namespace alphashape
