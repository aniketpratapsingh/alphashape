// test_raster_calculator.cpp -- the raster calculator, vegetation indices,
// multiband TIFF ingest, palette transforms and panel calibration.
//
// Pinned here:
//   * the expression grammar and its precedence (^ over unary minus, right
//     associativity), with reference values computed by hand;
//   * parse errors carry the 0-based character position;
//   * the index presets evaluate to their published formulas;
//   * a 4-band 16-bit TIFF written here reads back exactly, and a
//     planar-separate file is rejected with a message naming the limitation;
//   * a palette applied to an index raster produces the expected colours;
//   * the panel calibration is the linear DN -> reflectance map;
//   * a 4096^2 4-band NDVI runs in a bounded time (Release, non-sanitized).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <tiffio.h>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/elevation/palette.hpp"
#include "common/algorithm/raster/indices.hpp"
#include "common/algorithm/raster/panel_calibration.hpp"
#include "common/algorithm/raster/raster_calculator.hpp"
#include "common/algorithm/raster/raster_transform.hpp"
#include "model/raster/band_image.hpp"
#include "model/raster/geo_raster.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

/// A single-band plane on a width x height grid, filled from a callable.
template <typename F>
GeoRaster<float> make_plane(int width, int height, F value) {
    GeoRaster<float> plane;
    plane.grid.width = width;
    plane.grid.height = height;
    plane.grid.pixel_size_x = 1.0;
    plane.grid.pixel_size_y = 1.0;
    plane.channels = 1;
    plane.data.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            plane.at(col, row) = static_cast<float>(value(col, row));
        }
    }
    return plane;
}

/// Evaluates `expression` at one cell of a 1x1 grid whose bands hold `values`.
double eval_at(const std::string& expression, const std::vector<double>& values) {
    std::vector<GeoRaster<float>> planes;
    planes.reserve(values.size());
    for (const double v : values) {
        planes.push_back(make_plane(1, 1, [v](int, int) { return v; }));
    }
    std::vector<const GeoRaster<float>*> bands;
    for (const GeoRaster<float>& plane : planes) {
        bands.push_back(&plane);
    }
    const RasterExpression parsed(expression);
    return parsed.evaluate(bands, 0, 0);
}

/// Writes a chunky TIFF with `bands` samples per pixel at `bits` bits.
void write_tiff(const std::string& path, int width, int height, int bands, int bits,
                bool planar_separate, const std::vector<std::uint16_t>& samples) {
    TIFF* tif = TIFFOpen(path.c_str(), "w");
    ASSERT_NE(tif, nullptr);
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, static_cast<std::uint32_t>(width));
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, static_cast<std::uint32_t>(height));
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, static_cast<std::uint16_t>(bands));
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, static_cast<std::uint16_t>(bits));
    TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG,
                 static_cast<std::uint16_t>(planar_separate ? PLANARCONFIG_SEPARATE
                                                            : PLANARCONFIG_CONTIG));
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, static_cast<std::uint16_t>(PHOTOMETRIC_MINISBLACK));
    TIFFSetField(tif, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
    if (planar_separate) {
        for (int band = 0; band < bands; ++band) {
            for (int row = 0; row < height; ++row) {
                std::vector<std::uint16_t> line(static_cast<std::size_t>(width));
                for (int col = 0; col < width; ++col) {
                    line[static_cast<std::size_t>(col)] =
                        samples[static_cast<std::size_t>((row * width + col) * bands + band)];
                }
                ASSERT_GE(TIFFWriteScanline(tif, line.data(), static_cast<std::uint32_t>(row),
                                            static_cast<std::uint16_t>(band)),
                          0);
            }
        }
    } else {
        for (int row = 0; row < height; ++row) {
            std::vector<std::uint16_t> line(
                static_cast<std::size_t>(width) * static_cast<std::size_t>(bands));
            for (int col = 0; col < width; ++col) {
                for (int band = 0; band < bands; ++band) {
                    line[static_cast<std::size_t>(col) * static_cast<std::size_t>(bands) +
                         static_cast<std::size_t>(band)] =
                        samples[static_cast<std::size_t>((row * width + col) * bands + band)];
                }
            }
            ASSERT_GE(TIFFWriteScanline(tif, line.data(), static_cast<std::uint32_t>(row), 0), 0);
        }
    }
    TIFFClose(tif);
}

// ---------------------------------------------------------------------------
// RasterCalc: expressions
// ---------------------------------------------------------------------------

TEST(RasterCalc, ArithmeticPrecedence) {
    // 2 + 3 * 4 = 14 (multiplication first).
    EXPECT_DOUBLE_EQ(eval_at("2 + 3 * 4", {}), 14.0);
    // (2 + 3) * 4 = 20.
    EXPECT_DOUBLE_EQ(eval_at("(2 + 3) * 4", {}), 20.0);
    // 10 - 4 - 3 = 3 (left-associative subtraction).
    EXPECT_DOUBLE_EQ(eval_at("10 - 4 - 3", {}), 3.0);
    // 2 ^ 3 ^ 2 = 2 ^ 9 = 512 (right-associative).
    EXPECT_DOUBLE_EQ(eval_at("2 ^ 3 ^ 2", {}), 512.0);
    // -2 ^ 2 = -(2 ^ 2) = -4 (^ binds tighter than unary minus).
    EXPECT_DOUBLE_EQ(eval_at("-2 ^ 2", {}), -4.0);
    // 2 ^ -1 = 0.5 (a unary exponent).
    EXPECT_DOUBLE_EQ(eval_at("2 ^ -1", {}), 0.5);
}

TEST(RasterCalc, BandReferencesAndFunctions) {
    // B1 = 4, B2 = 2: (4 - 2) / (4 + 2) = 1/3.
    EXPECT_NEAR(eval_at("(B1 - B2) / (B1 + B2)", {4.0, 2.0}), 1.0 / 3.0, 1e-6);
    // min(3, 5) + max(1, 2) = 3 + 2 = 5.
    EXPECT_DOUBLE_EQ(eval_at("min(3, 5) + max(1, 2)", {}), 5.0);
    // abs(-7) = 7.
    EXPECT_DOUBLE_EQ(eval_at("abs(-7)", {}), 7.0);
    // sqrt(16) = 4.
    EXPECT_DOUBLE_EQ(eval_at("sqrt(16)", {}), 4.0);
    // log(exp(2)) = 2.
    EXPECT_NEAR(eval_at("log(exp(2))", {}), 2.0, 1e-12);
    // clamp(12, 0, 10) = 10.
    EXPECT_DOUBLE_EQ(eval_at("clamp(12, 0, 10)", {}), 10.0);
    // ndvi(0.8, 0.2) = 0.6 / 1.0 = 0.6.
    EXPECT_NEAR(eval_at("ndvi(0.8, 0.2)", {}), 0.6, 1e-12);
    // Exponent-form numbers: 2e-3 * 1000 = 2.
    EXPECT_NEAR(eval_at("2e-3 * 1000", {}), 2.0, 1e-12);
}

TEST(RasterCalc, InvalidResultsAreNaN) {
    EXPECT_TRUE(std::isnan(eval_at("1 / 0", {})));
    EXPECT_TRUE(std::isnan(eval_at("sqrt(-1)", {})));
    EXPECT_TRUE(std::isnan(eval_at("log(0)", {})));
    EXPECT_TRUE(std::isnan(eval_at("ndvi(0, 0)", {})));
    // A band the caller did not supply reads as NaN.
    EXPECT_TRUE(std::isnan(eval_at("B3", {1.0, 2.0})));
}

TEST(RasterCalc, ParseErrors) {
    const auto position_of = [](const std::string& text) {
        try {
            const RasterExpression parsed(text);
            (void)parsed;
        } catch (const ValueError& error) {
            const std::string message = error.what();
            const std::size_t at = message.find("position ");
            EXPECT_NE(at, std::string::npos) << message;
            if (at == std::string::npos) {
                return -1;
            }
            return std::stoi(message.substr(at + 9));
        }
        return -1;
    };
    // "1 +" ends after the operator: position 3.
    EXPECT_EQ(position_of("1 +"), 3);
    // "(1 + 2" is missing its ')': position 6.
    EXPECT_EQ(position_of("(1 + 2"), 6);
    // "foo(1)" is an unknown function: position 0.
    EXPECT_EQ(position_of("foo(1)"), 0);
    // "min(1)" has the wrong arity: position 0.
    EXPECT_EQ(position_of("min(1)"), 0);
    // "B9" is outside B1..B8: position 0.
    EXPECT_EQ(position_of("B9"), 0);
    // "1 2" has trailing input: position 2.
    EXPECT_EQ(position_of("1 2"), 2);
    // An empty expression is an error.
    EXPECT_THROW(RasterExpression(""), ValueError);
}

TEST(RasterCalc, MaxBand) {
    EXPECT_EQ(RasterExpression("B1 + B3").max_band(), 3);
    EXPECT_EQ(RasterExpression("2 + 2").max_band(), 0);
}

// ---------------------------------------------------------------------------
// Indices: the published formulas
// ---------------------------------------------------------------------------

TEST(Indices, Formulas) {
    // NDVI with NIR = 0.8, Red = 0.2: (0.8 - 0.2) / (0.8 + 0.2) = 0.6.
    EXPECT_NEAR(eval_at(index_expression("NDVI"), {0.8, 0.2}), 0.6, 1e-6);
    // GNDVI with NIR = 0.7, Green = 0.3: 0.4 / 1.0 = 0.4.
    EXPECT_NEAR(eval_at(index_expression("GNDVI"), {0.7, 0.3}), 0.4, 1e-6);
    // NDRE with NIR = 0.6, RedEdge = 0.2: 0.4 / 0.8 = 0.5.
    EXPECT_NEAR(eval_at(index_expression("NDRE"), {0.6, 0.2}), 0.5, 1e-6);
    // EVI with NIR = 0.5, Red = 0.1, Blue = 0.05:
    //   2.5 * (0.5 - 0.1) / (0.5 + 6*0.1 - 7.5*0.05 + 1)
    //   = 1.0 / (0.5 + 0.6 - 0.375 + 1) = 1.0 / 1.725 = 0.5797101449275362.
    EXPECT_NEAR(eval_at(index_expression("EVI"), {0.5, 0.1, 0.05}), 1.0 / 1.725, 1e-6);
    // SAVI with NIR = 0.5, Red = 0.1:
    //   1.5 * (0.5 - 0.1) / (0.5 + 0.1 + 0.5) = 0.6 / 1.1 = 0.5454545454545454.
    EXPECT_NEAR(eval_at(index_expression("SAVI"), {0.5, 0.1}), 0.6 / 1.1, 1e-6);
}

TEST(Indices, NamesAndBands) {
    const std::vector<std::string> names = index_names();
    EXPECT_EQ(names.size(), 5U);
    EXPECT_EQ(index_bands("NDVI"), (std::vector<std::string>{"NIR", "Red"}));
    EXPECT_EQ(index_bands("EVI"), (std::vector<std::string>{"NIR", "Red", "Blue"}));
    EXPECT_THROW(index_expression("NOPE"), ValueError);
    // Case-insensitive.
    EXPECT_EQ(index_expression("ndvi"), index_expression("NDVI"));
}

TEST(Indices, CustomConstants) {
    IndexConstants constants;
    constants.l = 0.25;
    // SAVI with L = 0.25: 1.25 * (0.5 - 0.1) / (0.5 + 0.1 + 0.25) = 0.5 / 0.85.
    EXPECT_NEAR(eval_at(index_expression("SAVI", constants), {0.5, 0.1}), 0.5 / 0.85, 1e-6);
}

// ---------------------------------------------------------------------------
// BandIngest: multiband TIFF
// ---------------------------------------------------------------------------

TEST(BandIngest, Tiff16BitMultiband) {
    const std::string path = platform::unique_temp_path("band16_", ".tif");
    constexpr int kWidth = 4;
    constexpr int kHeight = 3;
    constexpr int kBands = 4;
    std::vector<std::uint16_t> samples(
        static_cast<std::size_t>(kWidth) * static_cast<std::size_t>(kHeight) *
        static_cast<std::size_t>(kBands));
    for (int row = 0; row < kHeight; ++row) {
        for (int col = 0; col < kWidth; ++col) {
            for (int band = 0; band < kBands; ++band) {
                samples[static_cast<std::size_t>((row * kWidth + col) * kBands + band)] =
                    static_cast<std::uint16_t>(1000 * band + 100 * row + col);
            }
        }
    }
    write_tiff(path, kWidth, kHeight, kBands, 16, false, samples);

    const BandImage image = read_band_image(path);
    std::remove(path.c_str());

    ASSERT_EQ(image.bands, kBands);
    ASSERT_EQ(image.bits, 16);
    ASSERT_EQ(image.planes.size(), static_cast<std::size_t>(kBands));
    EXPECT_EQ(image.width(), kWidth);
    EXPECT_EQ(image.height(), kHeight);
    for (int row = 0; row < kHeight; ++row) {
        for (int col = 0; col < kWidth; ++col) {
            for (int band = 0; band < kBands; ++band) {
                const float expected = static_cast<float>(
                    samples[static_cast<std::size_t>((row * kWidth + col) * kBands + band)]);
                EXPECT_FLOAT_EQ(image.planes[static_cast<std::size_t>(band)].at(col, row),
                                expected);
            }
        }
    }
}

TEST(BandIngest, RejectsPlanarSeparate) {
    const std::string path = platform::unique_temp_path("bandsep_", ".tif");
    std::vector<std::uint16_t> samples(2 * 2 * 2, 7);
    write_tiff(path, 2, 2, 2, 16, true, samples);
    try {
        const BandImage image = read_band_image(path);
        (void)image;
        FAIL() << "a planar-separate TIFF must be rejected";
    } catch (const ProjectIOError& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("planar-separate"), std::string::npos) << message;
    }
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// Palette: an index raster through a named ramp
// ---------------------------------------------------------------------------

TEST(Palette, ApplyToIndex) {
    // A 3-cell index raster: 0, 0.5, 1.0.
    BandImage source;
    source.bands = 1;
    source.bits = 32;
    source.planes.push_back(make_plane(3, 1, [](int col, int) {
        return col == 0 ? 0.0 : (col == 1 ? 0.5 : 1.0);
    }));

    RasterTransformOptions options;
    options.type = RasterTransformType::Pseudocolour;
    options.expression = "B1";
    options.palette = "grey";
    options.min_value = 0.0;
    options.max_value = 1.0;
    const GeoRaster<std::uint8_t> rgba = transform_to_rgba(source, options);
    ASSERT_EQ(rgba.channels, 4);
    ASSERT_EQ(rgba.data.size(), 3U * 4U);
    // The grey ramp runs black -> white, so the ends are 0 and 255 and the
    // middle is near 128.
    EXPECT_EQ(rgba.at(0, 0, 0), 0U);
    EXPECT_EQ(rgba.at(2, 0, 0), 255U);
    EXPECT_NEAR(static_cast<int>(rgba.at(1, 0, 0)), 128, 2);
    EXPECT_EQ(rgba.at(0, 0, 3), 255U);
}

TEST(RasterTransform, PseudocolourExport) {
    // A two-cell index raster through the viridis ramp: the low end is dark
    // and the high end is bright, and the alpha is opaque.
    BandImage source;
    source.bands = 1;
    source.bits = 32;
    source.planes.push_back(make_plane(2, 1, [](int col, int) {
        return col == 0 ? 0.0 : 1.0;
    }));
    RasterTransformOptions options;
    options.type = RasterTransformType::Pseudocolour;
    options.expression = "B1";
    options.palette = "viridis";
    options.min_value = 0.0;
    options.max_value = 1.0;
    const GeoRaster<std::uint8_t> rgba = transform_to_rgba(source, options);
    const int low = static_cast<int>(rgba.at(0, 0, 0)) + static_cast<int>(rgba.at(0, 0, 1)) +
                    static_cast<int>(rgba.at(0, 0, 2));
    const int high = static_cast<int>(rgba.at(1, 0, 0)) + static_cast<int>(rgba.at(1, 0, 1)) +
                     static_cast<int>(rgba.at(1, 0, 2));
    EXPECT_LT(low, high);
    EXPECT_EQ(rgba.at(0, 0, 3), 255U);
    EXPECT_EQ(rgba.at(1, 0, 3), 255U);
}

TEST(RasterTransform, FalseColourSwapsBands) {
    // NIR = 200, Red = 100, Green = 50: the CIR composite is (200, 100, 50).
    BandImage source;
    source.bands = 3;
    source.bits = 8;
    source.planes.push_back(make_plane(1, 1, [](int, int) { return 200.0; }));
    source.planes.push_back(make_plane(1, 1, [](int, int) { return 100.0; }));
    source.planes.push_back(make_plane(1, 1, [](int, int) { return 50.0; }));
    RasterTransformOptions options;
    options.type = RasterTransformType::FalseColour;
    options.nir_band = 1;
    options.red_band = 2;
    options.green_band = 3;
    const GeoRaster<std::uint8_t> rgba = transform_to_rgba(source, options);
    EXPECT_EQ(rgba.at(0, 0, 0), 200U);
    EXPECT_EQ(rgba.at(0, 0, 1), 100U);
    EXPECT_EQ(rgba.at(0, 0, 2), 50U);
    EXPECT_EQ(rgba.at(0, 0, 3), 255U);
}

TEST(RasterTransform, NoneIsTheSource) {
    BandImage source;
    source.bands = 1;
    source.bits = 32;
    source.planes.push_back(make_plane(2, 2, [](int col, int row) {
        return static_cast<double>(col + row);
    }));
    RasterTransformOptions options;
    options.type = RasterTransformType::None;
    const GeoRaster<float> index = transform_to_index(source, options);
    EXPECT_EQ(index.data, source.planes.front().data);
}

TEST(RasterTransform, TextRoundTrip) {
    // A `none` transform serialises to the empty string, which is what the
    // chunk meta stores for "no transform", and parses back to the default.
    RasterTransformOptions none;
    EXPECT_TRUE(serialize_raster_transform(none).empty());
    EXPECT_EQ(parse_raster_transform_text("").type, RasterTransformType::None);

    // A fully-populated transform survives the round trip field for field.
    RasterTransformOptions original;
    original.type = RasterTransformType::FalseColour;
    original.expression = "B1";
    original.index_name = "NDVI";
    original.band_map = {4, 1, 2};
    original.min_value = -1.0;
    original.max_value = 1.0;
    original.palette = "viridis";
    original.reverse_palette = true;
    original.nir_band = 4;
    original.red_band = 1;
    original.green_band = 2;
    const std::string text = serialize_raster_transform(original);
    const RasterTransformOptions restored = parse_raster_transform_text(text);
    EXPECT_EQ(restored.type, original.type);
    EXPECT_EQ(restored.expression, original.expression);
    EXPECT_EQ(restored.index_name, original.index_name);
    EXPECT_EQ(restored.band_map, original.band_map);
    EXPECT_DOUBLE_EQ(restored.min_value, original.min_value);
    EXPECT_DOUBLE_EQ(restored.max_value, original.max_value);
    EXPECT_EQ(restored.palette, original.palette);
    EXPECT_EQ(restored.reverse_palette, original.reverse_palette);
    EXPECT_EQ(restored.nir_band, original.nir_band);
    EXPECT_EQ(restored.red_band, original.red_band);
    EXPECT_EQ(restored.green_band, original.green_band);
}

TEST(RasterTransform, TextRejectsMalformedFields) {
    EXPECT_THROW(parse_raster_transform_text("type=rainbow"), ValueError);
    EXPECT_THROW(parse_raster_transform_text("no_equals_sign"), ValueError);
    EXPECT_THROW(parse_raster_transform_text("min=not_a_number"), ValueError);
}

// ---------------------------------------------------------------------------
// Reflectance: the linear panel map
// ---------------------------------------------------------------------------

TEST(Reflectance, PanelLinear) {
    // A 50 % panel measured at DN 1000 with black level 0: gain = 0.5 / 1000.
    PanelCalibration calibration;
    calibration.panel_reflectance = 0.5;
    calibration.black_level = 0.0;
    const std::vector<double> gains = panel_gains(calibration, {1000.0});
    ASSERT_EQ(gains.size(), 1U);
    EXPECT_DOUBLE_EQ(gains[0], 0.5 / 1000.0);

    // A DN of 1000 becomes 0.5, a DN of 2000 becomes 1.0, a DN of 0 becomes 0.
    BandImage image;
    image.bands = 1;
    image.bits = 16;
    image.planes.push_back(make_plane(3, 1, [](int col, int) {
        return col == 0 ? 0.0 : (col == 1 ? 1000.0 : 2000.0);
    }));
    apply_panel_calibration(image, calibration, {1000.0});
    EXPECT_FLOAT_EQ(image.planes[0].at(0, 0), 0.0F);
    EXPECT_FLOAT_EQ(image.planes[0].at(1, 0), 0.5F);
    EXPECT_FLOAT_EQ(image.planes[0].at(2, 0), 1.0F);
}

TEST(Reflectance, PanelBlackLevelAndSunSensor) {
    // Black level 100, panel DN 1100: signal 1000, gain 0.5 / 1000.
    PanelCalibration calibration;
    calibration.black_level = 100.0;
    BandImage image;
    image.bands = 1;
    image.bits = 16;
    image.planes.push_back(make_plane(1, 1, [](int, int) { return 1100.0; }));
    apply_panel_calibration(image, calibration, {1100.0});
    EXPECT_FLOAT_EQ(image.planes[0].at(0, 0), 0.5F);

    // A sun-sensor ratio of 2 halves the reflectance.
    calibration.sun_sensor = true;
    calibration.irradiance_ratio = {2.0};
    BandImage second;
    second.bands = 1;
    second.bits = 16;
    second.planes.push_back(make_plane(1, 1, [](int, int) { return 1100.0; }));
    apply_panel_calibration(second, calibration, {1100.0});
    EXPECT_FLOAT_EQ(second.planes[0].at(0, 0), 0.25F);

    // A panel DN at or below the black level is an error.
    EXPECT_THROW(panel_gains(calibration, {100.0}), ValueError);
}

// ---------------------------------------------------------------------------
// Performance: 4096^2 4-band NDVI
// ---------------------------------------------------------------------------

TEST(RasterCalc, NdviPerf) {
    constexpr int kSize = 4096;
    BandImage source;
    source.bands = 4;
    source.bits = 16;
    for (int band = 0; band < 4; ++band) {
        source.planes.push_back(make_plane(kSize, kSize, [band](int col, int row) {
            return static_cast<double>((col * 7 + row * 13 + band * 1000) % 65536);
        }));
    }
    std::vector<const GeoRaster<float>*> bands;
    for (const GeoRaster<float>& plane : source.planes) {
        bands.push_back(&plane);
    }
    const auto t0 = std::chrono::steady_clock::now();
    const GeoRaster<float> ndvi = evaluate_index("NDVI", bands, source.grid());
    const auto t1 = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(t1 - t0).count();
    std::printf("[RasterCalc.NdviPerf] 4096x4096 4-band NDVI %.3f s\n", seconds);
    EXPECT_EQ(ndvi.data.size(), static_cast<std::size_t>(kSize) * static_cast<std::size_t>(kSize));
    // The budget is a wall-clock bound and therefore hardware-dependent; it
    // only catches an algorithmic regression. Sanitizer builds are several
    // times slower, so they report the number without asserting it.
#if !defined(ALPHASHAPE_SANITIZED_BUILD) && defined(NDEBUG)
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(seconds, 2.0);
    }
#endif
}

}  // namespace
}  // namespace alphashape
