// WP-15.10: image quality measure, rank normalisation and the AnalyzeImages task.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#if defined(ALPHASHAPE_HAVE_OPENMP)
#include <omp.h>
#endif

#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"
#include "common/algorithm/feature/dog_detector.hpp"
#include "common/algorithm/photos/analyze_images_task.hpp"
#include "common/algorithm/photos/image_quality.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"

namespace alphashape {
namespace {

/// White-noise texture in 0..1 (deterministic for a seed).
FloatImage make_texture(int width, int height, std::uint32_t seed) {
    std::mt19937 engine(seed);
    FloatImage image(width, height);
    for (float& v : image.pixels()) {
        const double draw = rng::unit_interval(engine);
        v = static_cast<float>(draw);
    }
    return image;
}

FloatImage blurred(const FloatImage& image, float sigma) {
    return sigma > 0.0F ? gaussian_blur(image, sigma) : image;
}

/// Stretch to the full 0..1 range, then quantise to 8 bits as a stored photo
/// would be. The stretch keeps a heavily blurred image's contrast well above
/// the quantisation step, so the blur ordering is not swamped by rounding noise.
FloatImage quantised(const FloatImage& image) {
    const auto [lo, hi] = std::minmax_element(image.pixels().begin(), image.pixels().end());
    const float low = *lo;
    const float scale = 1.0F / std::max(*hi - *lo, 1e-6F);
    FloatImage out(image.width(), image.height());
    for (std::size_t i = 0; i < image.pixels().size(); ++i) {
        const float v = std::clamp((image.pixels()[i] - low) * scale, 0.0F, 1.0F);
        out.pixels()[i] = std::round(v * 255.0F) / 255.0F;
    }
    return out;
}

double spearman(const std::vector<double>& a, const std::vector<double>& b) {
    const std::vector<double> ra = rank_normalise(a);
    const std::vector<double> rb = rank_normalise(b);
    const double n = static_cast<double>(a.size());
    const double ma = std::accumulate(ra.begin(), ra.end(), 0.0) / n;
    const double mb = std::accumulate(rb.begin(), rb.end(), 0.0) / n;
    double sab = 0.0, saa = 0.0, sbb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sab += (ra[i] - ma) * (rb[i] - mb);
        saa += (ra[i] - ma) * (ra[i] - ma);
        sbb += (rb[i] - mb) * (rb[i] - mb);
    }
    return sab / std::sqrt(saa * sbb);
}

TEST(ImageQuality, RanksBlurredSet) {
    // Different textures, known blur radii, deliberately not in order.
    const std::vector<float> sigmas = {2.0F, 0.0F, 4.0F, 1.0F, 3.0F, 0.5F, 3.5F, 1.5F};
    std::vector<double> sharpness;
    std::vector<double> blur_rank_key;  // larger = sharper
    for (std::size_t i = 0; i < sigmas.size(); ++i) {
        const FloatImage texture = make_texture(192, 160, 100U + static_cast<std::uint32_t>(i));
        const FloatImage image = quantised(blurred(texture, sigmas[i]));
        sharpness.push_back(image_sharpness(quality_working_copy(image), 1));
        blur_rank_key.push_back(-static_cast<double>(sigmas[i]));
    }
    EXPECT_GE(spearman(sharpness, blur_rank_key), 0.9);

    const std::vector<double> quality = rank_normalise(sharpness);
    const auto sharpest = std::max_element(blur_rank_key.begin(), blur_rank_key.end());
    EXPECT_DOUBLE_EQ(quality[static_cast<std::size_t>(sharpest - blur_rank_key.begin())], 1.0);
    for (const double q : quality) {
        EXPECT_GE(q, 0.0);
        EXPECT_LE(q, 1.0);
    }
}

TEST(ImageQuality, MonotoneInBlur) {
    const FloatImage texture = make_texture(256, 256, 7U);
    double previous = image_sharpness(texture, 1);
    EXPECT_GT(previous, 0.0);
    for (const float sigma : {0.7F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F}) {
        const double value = image_sharpness(blurred(texture, sigma), 1);
        EXPECT_LT(value, previous) << "sigma " << sigma;
        previous = value;
    }
}

TEST(ImageQuality, ContrastInvariantAndFlatIsZero) {
    const FloatImage texture = make_texture(128, 128, 3U);
    FloatImage dim = texture;
    for (float& v : dim.pixels()) v = 0.25F * v + 0.1F;
    EXPECT_NEAR(image_sharpness(texture, 1), image_sharpness(dim, 1),
                1e-4 * image_sharpness(texture, 1));
    EXPECT_EQ(image_sharpness(FloatImage(64, 64, 0.5F), 1), 0.0);
    EXPECT_EQ(image_sharpness(FloatImage(2, 2, 0.5F), 1), 0.0);
}

TEST(ImageQuality, RankNormaliseTiesAndEdges) {
    EXPECT_TRUE(rank_normalise({}).empty());
    EXPECT_EQ(rank_normalise({4.0}), std::vector<double>{0.5});
    const std::vector<double> ranks = rank_normalise({3.0, 1.0, 3.0, 2.0});
    EXPECT_DOUBLE_EQ(ranks[1], 0.0);
    EXPECT_DOUBLE_EQ(ranks[3], 1.0 / 3.0);
    EXPECT_DOUBLE_EQ(ranks[0], 5.0 / 6.0);
    EXPECT_DOUBLE_EQ(ranks[2], 5.0 / 6.0);
}

TEST(ImageQuality, WorkingCopyBoundsLongSide) {
    EXPECT_EQ(quality_working_copy(FloatImage(2048, 100)).width(), 2048);
    const FloatImage reduced = quality_working_copy(FloatImage(4096, 1000));
    EXPECT_EQ(reduced.width(), 2048);
    EXPECT_EQ(reduced.height(), 500);
    EXPECT_LE(quality_working_copy(FloatImage(5000, 3000)).width(), kQualityWorkingLongSide);
}

TEST(ImageQuality, StableAcrossThreads) {
    // Taller than several reduction blocks so the combine order matters.
    const FloatImage image = blurred(make_texture(300, 517, 11U), 1.2F);
    const double one = image_sharpness(image, 1);
    const double four = image_sharpness(image, 4);
    const double eight = image_sharpness(image, 8);
    EXPECT_EQ(one, four);
    EXPECT_EQ(one, eight);
#if defined(ALPHASHAPE_HAVE_OPENMP)
    omp_set_num_threads(1);
    const double serial = image_sharpness(image, 1);
    omp_set_num_threads(4);
    const double parallel = image_sharpness(image, 4);
    omp_set_num_threads(omp_get_max_threads());
    EXPECT_EQ(serial, parallel);
#endif
}

class TempImages {
public:
    ~TempImages() {
        for (const std::string& path : paths_) {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    }
    std::string add(const FloatImage& image) {
        const std::string path = platform::unique_temp_path("alphashape_quality_", ".png");
        Image out(image.width(), image.height(), 1);
        for (int y = 0; y < image.height(); ++y) {
            for (int x = 0; x < image.width(); ++x) {
                out.at(x, y, 0) = static_cast<std::uint8_t>(
                    std::lround(std::clamp(image.at(x, y), 0.0F, 1.0F) * 255.0F));
            }
        }
        write_png(path, out);
        paths_.push_back(path);
        return path;
    }

private:
    std::vector<std::string> paths_;
};

Camera& add_camera_with_frame(Chunk& chunk, const std::string& label, const std::string& path,
                              int width, int height) {
    Camera camera;
    camera.id = chunk.allocate_id();
    camera.label = label;
    chunk.cameras().push_back(camera);
    auto frame = std::make_shared<Frame>(path, width, height);
    frame->set_id(chunk.allocate_id());
    frame->set_camera_id(chunk.cameras().back().id);
    chunk.frames().push_back(frame);
    return chunk.cameras().back();
}

TEST(ImageQuality, MetaWritten) {
    TempImages files;
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    const std::vector<float> sigmas = {0.0F, 1.0F, 2.5F, 4.0F};
    for (std::size_t i = 0; i < sigmas.size(); ++i) {
        const FloatImage image =
            quantised(blurred(make_texture(160, 120, 40U + static_cast<std::uint32_t>(i)), sigmas[i]));
        add_camera_with_frame(chunk, "cam" + std::to_string(i), files.add(image), 160, 120);
    }

    Params params = make_params(builtin_registry().require("AnalyzeImages"));
    run_task(builtin_registry(), document, "AnalyzeImages", params);

    ASSERT_EQ(chunk.cameras().size(), 4U);
    std::vector<double> quality;
    std::vector<double> sharpness;
    for (const Camera& camera : chunk.cameras()) {
        const std::string* q = camera.meta.find(kMetaAnalyzeQuality);
        const std::string* s = camera.meta.find(kMetaAnalyzeSharpness);
        ASSERT_NE(q, nullptr) << camera.label;
        ASSERT_NE(s, nullptr) << camera.label;
        quality.push_back(std::stod(*q));
        sharpness.push_back(std::stod(*s));
    }
    // Sharper cameras come first in the list, so quality strictly decreases.
    EXPECT_DOUBLE_EQ(quality.front(), 1.0);
    EXPECT_DOUBLE_EQ(quality.back(), 0.0);
    for (std::size_t i = 1; i < quality.size(); ++i) {
        EXPECT_LT(quality[i], quality[i - 1]);
        EXPECT_LT(sharpness[i], sharpness[i - 1]);
    }

    // A subset is ranked among itself; the others keep their values.
    const std::string before = *chunk.cameras()[0].meta.find(kMetaAnalyzeQuality);
    Params subset = make_params(builtin_registry().require("AnalyzeImages"));
    subset.set("cameras", std::vector<std::string>{"cam1", "cam2"});
    run_task(builtin_registry(), document, "AnalyzeImages", subset);
    EXPECT_EQ(*chunk.cameras()[0].meta.find(kMetaAnalyzeQuality), before);
    EXPECT_DOUBLE_EQ(std::stod(*chunk.cameras()[1].meta.find(kMetaAnalyzeQuality)), 1.0);
    EXPECT_DOUBLE_EQ(std::stod(*chunk.cameras()[2].meta.find(kMetaAnalyzeQuality)), 0.0);

    Params unknown = make_params(builtin_registry().require("AnalyzeImages"));
    unknown.set("cameras", std::vector<std::string>{"nope"});
    EXPECT_THROW(run_task(builtin_registry(), document, "AnalyzeImages", unknown), Error);
}

}  // namespace
}  // namespace alphashape
