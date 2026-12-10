// test_pansharpen.cpp -- pansharpening (Brovey, Gram-Schmidt, PCA), the QNR
// quality metric, phase-correlation co-alignment, and prescription maps.
//
// Pinned here:
//   * a synthetic 4-band low-resolution stack plus a high-resolution pan built
//     from one known detail field fuses to a high QNR for every method;
//   * a known 3-pixel shift between the pan and the multispectral intensity is
//     recovered to within half a pixel;
//   * prescription zones split by quantile and by explicit breaks, and the
//     zone polygons carry the right attributes;
//   * a 4096^2 4-band fusion finishes inside the time budget.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/algorithm/ortho/pansharpen.hpp"
#include "common/algorithm/raster/prescription.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape {
namespace {

using ortho::PansharpenMethod;
using ortho::PansharpenOptions;
using ortho::QnrResult;

/// A single-channel plane on a unit-pixel grid at the origin.
GeoRaster<float> make_plane(int width, int height) {
    GeoRaster<float> plane;
    plane.grid.width = width;
    plane.grid.height = height;
    plane.grid.origin_x = 0.0;
    plane.grid.origin_y = 0.0;
    plane.grid.pixel_size_x = 1.0;
    plane.grid.pixel_size_y = 1.0;
    plane.channels = 1;
    plane.data.assign(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), 0.0F);
    return plane;
}

/// The known detail field: a few sinusoids plus Gaussian blobs, normalised to
/// 0..1. Deterministic, so the measured QNR is reproducible.
double detail_field(int col, int row) {
    const double x = static_cast<double>(col);
    const double y = static_cast<double>(row);
    double v = std::sin(x / 9.0) * std::cos(y / 11.0) + 0.5 * std::sin((x + y) / 5.0) +
               0.3 * std::cos((x - 2.0 * y) / 7.0);
    const double blobs[5][3] = {{80.0, 60.0, 18.0},
                                {40.0, 150.0, 12.0},
                                {190.0, 90.0, 22.0},
                                {200.0, 200.0, 15.0},
                                {150.0, 30.0, 10.0}};
    for (const auto& blob : blobs) {
        const double dx = x - blob[0];
        const double dy = y - blob[1];
        v += 0.6 * std::exp(-(dx * dx + dy * dy) / (2.0 * blob[2] * blob[2]));
    }
    return v;
}

/// 2x2 block mean downsample by `factor`.
GeoRaster<float> downsample(const GeoRaster<float>& src, int factor) {
    const int w = src.grid.width / factor;
    const int h = src.grid.height / factor;
    GeoRaster<float> out = make_plane(w, h);
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            double acc = 0.0;
            for (int dy = 0; dy < factor; ++dy) {
                for (int dx = 0; dx < factor; ++dx) {
                    acc += static_cast<double>(src.at(col * factor + dx, row * factor + dy));
                }
            }
            out.at(col, row) = static_cast<float>(acc / static_cast<double>(factor * factor));
        }
    }
    return out;
}

/// Bilinear upsample of `src` onto a `width` x `height` grid.
GeoRaster<float> upsample(const GeoRaster<float>& src, int width, int height) {
    GeoRaster<float> out = make_plane(width, height);
    const double sx = static_cast<double>(src.grid.width) / static_cast<double>(width);
    const double sy = static_cast<double>(src.grid.height) / static_cast<double>(height);
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            const double fx = (static_cast<double>(col) + 0.5) * sx - 0.5;
            const double fy = (static_cast<double>(row) + 0.5) * sy - 0.5;
            const double cx = std::clamp(fx, 0.0, static_cast<double>(src.grid.width - 1));
            const double cy = std::clamp(fy, 0.0, static_cast<double>(src.grid.height - 1));
            const int x0 = static_cast<int>(std::floor(cx));
            const int y0 = static_cast<int>(std::floor(cy));
            const int x1 = std::min(x0 + 1, src.grid.width - 1);
            const int y1 = std::min(y0 + 1, src.grid.height - 1);
            const double tx = cx - static_cast<double>(x0);
            const double ty = cy - static_cast<double>(y0);
            const double top = static_cast<double>(src.at(x0, y0)) * (1.0 - tx) +
                               static_cast<double>(src.at(x1, y0)) * tx;
            const double bottom = static_cast<double>(src.at(x0, y1)) * (1.0 - tx) +
                                  static_cast<double>(src.at(x1, y1)) * tx;
            out.at(col, row) = static_cast<float>(top * (1.0 - ty) + bottom * ty);
        }
    }
    return out;
}

/// The synthetic scene: a 4-band high-resolution stack (each band a gain and
/// offset of the detail field), the pan (their mean), and the low-resolution
/// stack and pan.
struct SyntheticScene {
    std::vector<GeoRaster<float>> ms_high;
    GeoRaster<float> pan;
    std::vector<GeoRaster<float>> ms_low;
    GeoRaster<float> pan_low;
};

SyntheticScene make_scene(int width, int height, int factor) {
    SyntheticScene scene;
    const double gains[4] = {0.8, 1.0, 1.2, 0.9};
    const double offsets[4] = {0.1, 0.2, 0.15, 0.25};
    double vmin = std::numeric_limits<double>::infinity();
    double vmax = -std::numeric_limits<double>::infinity();
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            const double v = detail_field(col, row);
            vmin = std::min(vmin, v);
            vmax = std::max(vmax, v);
        }
    }
    const double span = vmax > vmin ? vmax - vmin : 1.0;
    for (int band = 0; band < 4; ++band) {
        scene.ms_high.push_back(make_plane(width, height));
    }
    scene.pan = make_plane(width, height);
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            const double d = (detail_field(col, row) - vmin) / span;
            double sum = 0.0;
            for (int band = 0; band < 4; ++band) {
                const double v = offsets[band] + gains[band] * d;
                scene.ms_high[static_cast<std::size_t>(band)].at(col, row) =
                    static_cast<float>(v);
                sum += v;
            }
            scene.pan.at(col, row) = static_cast<float>(sum / 4.0);
        }
    }
    for (const GeoRaster<float>& band : scene.ms_high) {
        scene.ms_low.push_back(downsample(band, factor));
    }
    scene.pan_low = downsample(scene.pan, factor);
    return scene;
}

/// The low-resolution stack upsampled to the pan grid, which is the reference
/// the QNR compares the fusion against.
std::vector<GeoRaster<float>> upsample_stack(const std::vector<GeoRaster<float>>& low,
                                             int width, int height) {
    std::vector<GeoRaster<float>> out;
    out.reserve(low.size());
    for (const GeoRaster<float>& band : low) {
        out.push_back(upsample(band, width, height));
    }
    return out;
}

/// Runs one method on the scene and returns its QNR.
QnrResult run_method(const SyntheticScene& scene, PansharpenMethod method, int width,
                     int height) {
    const std::vector<GeoRaster<float>> ms_up = upsample_stack(scene.ms_low, width, height);
    PansharpenOptions options;
    options.method = method;
    options.coalign = false;
    const std::vector<GeoRaster<float>> fused = ortho::pansharpen(ms_up, scene.pan, options);
    const GeoRaster<float> pan_up = upsample(scene.pan_low, width, height);
    return ortho::quality_no_relation(ms_up, fused, scene.pan, pan_up);
}

void report(const char* method, const QnrResult& result) {
    std::printf("[pansharpen] %s: QNR=%.4f D_lambda=%.4f D_s=%.4f\n", method, result.qnr,
                result.d_lambda, result.d_s);
    testing::Test::RecordProperty(std::string("qnr_") + method, result.qnr);
    testing::Test::RecordProperty(std::string("d_lambda_") + method, result.d_lambda);
    testing::Test::RecordProperty(std::string("d_s_") + method, result.d_s);
}

TEST(Pansharpen, QnrSynthetic) {
    constexpr int kWidth = 256;
    constexpr int kHeight = 256;
    const SyntheticScene scene = make_scene(kWidth, kHeight, 4);

    const QnrResult brovey = run_method(scene, PansharpenMethod::Brovey, kWidth, kHeight);
    const QnrResult gs = run_method(scene, PansharpenMethod::GramSchmidt, kWidth, kHeight);
    const QnrResult pca = run_method(scene, PansharpenMethod::Pca, kWidth, kHeight);
    report("brovey", brovey);
    report("gram_schmidt", gs);
    report("pca", pca);

    EXPECT_GE(brovey.qnr, 0.85);
    EXPECT_GE(pca.qnr, 0.85);
    EXPECT_GE(gs.qnr, 0.90);
}

/// A deterministic textured field for the co-alignment test: value noise on a
/// coarse lattice, bilinearly interpolated, so it has detail at every scale
/// phase correlation needs. A smooth sinusoid field has too little high-
/// frequency content and the correlation peak collapses to the origin.
double texture_field(int col, int row) {
    const auto hash = [](int x, int y) {
        std::uint32_t h = static_cast<std::uint32_t>(x) * 374761393U +
                          static_cast<std::uint32_t>(y) * 668265263U;
        h = (h ^ (h >> 13U)) * 1274126177U;
        return static_cast<double>((h ^ (h >> 16U)) & 0xFFFFU) / 65535.0;
    };
    constexpr int kCell = 6;
    const int gx = col / kCell;
    const int gy = row / kCell;
    const double fx = static_cast<double>(col % kCell) / static_cast<double>(kCell);
    const double fy = static_cast<double>(row % kCell) / static_cast<double>(kCell);
    const double v00 = hash(gx, gy);
    const double v10 = hash(gx + 1, gy);
    const double v01 = hash(gx, gy + 1);
    const double v11 = hash(gx + 1, gy + 1);
    const double top = v00 * (1.0 - fx) + v10 * fx;
    const double bottom = v01 * (1.0 - fx) + v11 * fx;
    return top * (1.0 - fy) + bottom * fy;
}

TEST(Pansharpen, CoalignShift) {
    constexpr int kSize = 128;
    GeoRaster<float> reference = make_plane(kSize, kSize);
    for (int row = 0; row < kSize; ++row) {
        for (int col = 0; col < kSize; ++col) {
            reference.at(col, row) = static_cast<float>(texture_field(col, row));
        }
    }
    // Shift the moving plane by (3, -2) pixels: moving(x, y) = ref(x - 3, y + 2).
    // The shift that undoes it is (-3, 2), which is what estimate_shift returns.
    const GeoRaster<float> moving = ortho::shift_plane(reference, 3.0, -2.0);
    const Eigen::Vector2d shift = ortho::estimate_shift(reference, moving);
    std::printf("[pansharpen] co-align: recovered (%.3f, %.3f) for a (3, -2) shift\n",
                shift.x(), shift.y());
    testing::Test::RecordProperty("shift_x", shift.x());
    testing::Test::RecordProperty("shift_y", shift.y());
    EXPECT_NEAR(shift.x(), -3.0, 0.5);
    EXPECT_NEAR(shift.y(), 2.0, 0.5);
}

TEST(Pansharpen, Perf4096) {
    constexpr int kSize = 4096;
    constexpr int kFactor = 4;
    constexpr int kLow = kSize / kFactor;
    // Build only what the fusion reads: a full-resolution pan and a
    // low-resolution 4-band stack, avoiding the full-resolution stack the QNR
    // test needs.
    GeoRaster<float> pan = make_plane(kSize, kSize);
    for (int row = 0; row < kSize; ++row) {
        for (int col = 0; col < kSize; ++col) {
            pan.at(col, row) = static_cast<float>(detail_field(col, row));
        }
    }
    std::vector<GeoRaster<float>> ms_low;
    for (int band = 0; band < 4; ++band) {
        GeoRaster<float> low = make_plane(kLow, kLow);
        for (int row = 0; row < kLow; ++row) {
            for (int col = 0; col < kLow; ++col) {
                low.at(col, row) = static_cast<float>(detail_field(col * kFactor, row * kFactor));
            }
        }
        ms_low.push_back(std::move(low));
    }
    const std::vector<GeoRaster<float>> ms_up = upsample_stack(ms_low, kSize, kSize);
    PansharpenOptions options;
    options.method = PansharpenMethod::GramSchmidt;
    options.coalign = false;
    const auto start = std::chrono::steady_clock::now();
    const std::vector<GeoRaster<float>> fused = ortho::pansharpen(ms_up, pan, options);
    const auto stop = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(stop - start).count();
    std::printf("[pansharpen] 4096^2 4-band gram_schmidt: %.2f s\n", seconds);
    testing::Test::RecordProperty("seconds", seconds);
    EXPECT_EQ(fused.size(), 4U);
#if !defined(ALPHASHAPE_SANITIZED_BUILD)
    EXPECT_LE(seconds, 30.0);
#endif
}

/// A ramp index raster: value = col, so the quantile zones split the columns
/// into equal-width bands.
GeoRaster<float> make_ramp(int width, int height) {
    GeoRaster<float> raster = make_plane(width, height);
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            raster.at(col, row) = static_cast<float>(col);
        }
    }
    return raster;
}

TEST(PrescriptionMap, ZonesByQuantile) {
    const GeoRaster<float> index = make_ramp(90, 20);
    PrescriptionOptions options;
    options.zones = 3;
    const PrescriptionResult result = build_prescription(index, options);

    ASSERT_EQ(result.zones.size(), 3U);
    // Each zone holds roughly a third of the 90x20 = 1800 cells.
    for (const PrescriptionZone& zone : result.zones) {
        EXPECT_GE(zone.cells, 400U);
        EXPECT_LE(zone.cells, 800U);
    }
    // The zone labels are 1..3 and every cell is labelled.
    for (const float v : result.zone_raster.data) {
        ASSERT_TRUE(std::isfinite(v));
        EXPECT_GE(v, 1.0F);
        EXPECT_LE(v, 3.0F);
    }
    // The polygons carry the zone and mean_index attributes.
    ASSERT_FALSE(result.polygons.empty());
    for (const Shape& shape : result.polygons) {
        EXPECT_EQ(shape.layer, kPrescriptionLayer);
        EXPECT_EQ(shape.type, ShapeType::Polygon);
        EXPECT_TRUE(shape.attributes.count("zone") == 1U);
        EXPECT_TRUE(shape.attributes.count("mean_index") == 1U);
    }
}

TEST(PrescriptionMap, BreaksHonoured) {
    const GeoRaster<float> index = make_ramp(90, 20);
    PrescriptionOptions options;
    options.breaks = {10.0, 50.0};
    const PrescriptionResult result = build_prescription(index, options);

    // Two breaks make three zones; the boundaries fall exactly at 10 and 50.
    ASSERT_EQ(result.zones.size(), 3U);
    EXPECT_EQ(result.zones[0].zone, 1);
    EXPECT_EQ(result.zones[1].zone, 2);
    EXPECT_EQ(result.zones[2].zone, 3);
    // Zone 1 is columns 0..10 (11 cells per row), zone 2 is 11..50, zone 3 is
    // 51..89.
    EXPECT_EQ(result.zones[0].cells, static_cast<std::size_t>(11 * 20));
    EXPECT_EQ(result.zones[1].cells, static_cast<std::size_t>(40 * 20));
    EXPECT_EQ(result.zones[2].cells, static_cast<std::size_t>(39 * 20));
    EXPECT_DOUBLE_EQ(result.zones[0].max_index, 10.0);
    EXPECT_DOUBLE_EQ(result.zones[1].min_index, 11.0);
    EXPECT_DOUBLE_EQ(result.zones[2].min_index, 51.0);
}

}  // namespace
}  // namespace alphashape
