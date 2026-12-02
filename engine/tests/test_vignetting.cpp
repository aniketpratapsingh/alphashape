// WP-15.11: vignetting model, estimation and correction.
//
// Synthetic images are built as round(level * s(x, y)) with a known
// sensitivity s, so the fit has a ground truth to recover.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/core/document.hpp"
#include "common/io/project_io.hpp"
#include "image/image.hpp"
#include "model/camera/calibration.hpp"
#include "model/camera/vignetting.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

constexpr int kWidth = 160;
constexpr int kHeight = 120;

Calibration test_calibration() {
    return Calibration::initial(CameraType::Frame, kWidth, kHeight, 150.0);
}

/// A grey image `level * sensitivity(x, y)`, optionally with a smooth
/// multiplicative content pattern of relative amplitude `texture`.
template <class Sensitivity>
Image make_image(const Calibration& calibration, double level, double texture, int phase,
                 Sensitivity sensitivity) {
    Image image(kWidth, kHeight, 1);
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            double nx = 0.0;
            double ny = 0.0;
            vignetting_coordinates(calibration, kWidth, kHeight, x + 0.5, y + 0.5, nx, ny);
            const double content =
                1.0 + texture * std::sin(0.11 * (x + 3 * phase) + 0.07 * (y - 5 * phase) +
                                         static_cast<double>(phase));
            const double value = level * content * sensitivity(nx, ny);
            image.at(x, y) = static_cast<std::uint8_t>(
                std::clamp(std::lround(value), 0L, 255L));
        }
    }
    return image;
}

double radial_truth(double x, double y) {
    const double r = std::hypot(x, y);
    return 1.0 - 0.1 * r - 0.5 * r * r + 0.2 * r * r * r;
}

/// (max - min) / mean over the whole image: the visible falloff.
double spread(const Image& image) {
    double lo = 1e9;
    double hi = -1e9;
    double sum = 0.0;
    int count = 0;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const double v = image.at(x, y);
            lo = std::min(lo, v);
            hi = std::max(hi, v);
            sum += v;
            ++count;
        }
    }
    return (hi - lo) / (sum / count);
}

std::vector<VignettingGrid> grids_for(const std::vector<Image>& images) {
    std::vector<VignettingGrid> grids;
    for (const Image& image : images) {
        grids.push_back(make_vignetting_grid(image, 40));
    }
    return grids;
}

}  // namespace

TEST(Vignetting, FitRecoversSynthetic) {
    const Calibration calibration = test_calibration();
    std::vector<Image> images;
    for (int i = 0; i < 5; ++i) {
        images.push_back(make_image(calibration, 150.0 + 20.0 * i, 0.0, i, radial_truth));
    }
    const Vignetting fit =
        fit_vignetting(grids_for(images), calibration, Vignetting::Model::Radial, 3);
    ASSERT_EQ(fit.coeffs.size(), 3U);
    const double truth[3] = {-0.1, -0.5, 0.2};
    double error = 0.0;
    double norm = 0.0;
    for (std::size_t i = 0; i < 3; ++i) {
        error += (fit.coeffs[i] - truth[i]) * (fit.coeffs[i] - truth[i]);
        norm += truth[i] * truth[i];
    }
    EXPECT_LE(std::sqrt(error / norm), 0.05);
}

TEST(Vignetting, ReducesFalloff) {
    const Calibration calibration = test_calibration();
    std::vector<Image> images;
    for (int i = 0; i < 8; ++i) {
        images.push_back(make_image(calibration, 140.0 + 10.0 * i, 0.08, i, radial_truth));
    }
    const Vignetting fit =
        fit_vignetting(grids_for(images), calibration, Vignetting::Model::Radial, 3);

    // A flat scene seen through the same lens.
    Image flat = make_image(calibration, 200.0, 0.0, 0, radial_truth);
    const double before = spread(flat);
    apply_vignetting(flat, fit, calibration);
    const double after = spread(flat);
    EXPECT_GT(before, 0.3);
    EXPECT_LE(after, 0.2 * before);
}

TEST(Vignetting, DecentredBivariateCase) {
    const Calibration calibration = test_calibration();
    auto decentred = [](double x, double y) {
        const double dx = x - 0.25;
        const double dy = y + 0.15;
        return 1.0 - 0.3 * (dx * dx + dy * dy);
    };
    std::vector<Image> images;
    for (int i = 0; i < 6; ++i) {
        images.push_back(make_image(calibration, 150.0 + 15.0 * i, 0.0, i, decentred));
    }
    const Vignetting fit =
        fit_vignetting(grids_for(images), calibration, Vignetting::Model::Bivariate, 3);
    EXPECT_EQ(fit.coeffs.size(), 9U);
    Image flat = make_image(calibration, 200.0, 0.0, 0, decentred);
    const double before = spread(flat);
    apply_vignetting(flat, fit, calibration);
    EXPECT_LE(spread(flat), 0.3 * before);
}

TEST(Vignetting, NeedsThreeImages) {
    const Calibration calibration = test_calibration();
    std::vector<Image> images;
    for (int i = 0; i < 2; ++i) {
        images.push_back(make_image(calibration, 150.0 + 20.0 * i, 0.0, i, radial_truth));
    }
    EXPECT_THROW(fit_vignetting(grids_for(images), calibration), ValueError);
}

TEST(Vignetting, GainIsInverseOfSensitivityAndEmptyIsNeutral) {
    Vignetting v;
    EXPECT_TRUE(v.empty());
    EXPECT_DOUBLE_EQ(v.gain(0.7), 1.0);
    v.coeffs = {-0.1, -0.5, 0.2};
    EXPECT_NEAR(v.gain(0.8), 1.0 / radial_truth(0.8, 0.0), 1e-12);
    EXPECT_TRUE(v.valid());
    v.degree = 2;
    EXPECT_FALSE(v.valid());

    Image image(4, 4, 3);
    for (int i = 0; i < 4; ++i) image.at(i, i, 1) = 77;
    const Image copy = image;
    apply_vignetting(image, Vignetting{}, test_calibration());
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x) EXPECT_EQ(image.at(x, y, 1), copy.at(x, y, 1));
}

TEST(Vignetting, RoundTrip) {
    const fs::path dir = fs::temp_directory_path() /
                         ("alphashape_vignetting_" + std::to_string(platform::process_id()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    ASSERT_FALSE(ec) << ec.message();

    Document document;
    Chunk& chunk = document.workspace().add_chunk("vignette");
    Sensor with;
    with.label = "with";
    with.width = kWidth;
    with.height = kHeight;
    with.calibration = test_calibration();
    with.vignetting.model = Vignetting::Model::Bivariate;
    with.vignetting.degree = 2;
    with.vignetting.coeffs = {0.01, -0.02, -0.4, 0.015, -0.35};
    ASSERT_TRUE(with.vignetting.valid());
    Sensor without = with;
    without.label = "without";
    without.vignetting = Vignetting{};
    chunk.sensors().push_back(with);
    chunk.sensors().push_back(without);
    document.set_active_chunk_id(chunk.id());

    const std::string psx = (dir / "vig.psx").string();
    ProjectIO::save(document, psx);
    std::shared_ptr<Document> loaded = ProjectIO::load(psx);
    ASSERT_NE(loaded->active_chunk(), nullptr);
    const auto& sensors = loaded->active_chunk()->sensors();
    ASSERT_EQ(sensors.size(), 2U);
    EXPECT_EQ(sensors[0].vignetting, with.vignetting);
    EXPECT_TRUE(sensors[1].vignetting.empty());
    EXPECT_TRUE(sensors[0] == with);
    EXPECT_FALSE(sensors[0] == without);
    fs::remove_all(dir, ec);
}

}  // namespace alphashape
