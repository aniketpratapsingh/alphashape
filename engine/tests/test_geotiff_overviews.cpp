// Tests for the streaming GeoTIFF strip writer: overviews built by successive
// 2x2 means, the TIFF LZW codec, PackBits, and the memory bound of a write.
// Pixel data is read back through libtiff, independent of the writer under test.
#include "model/raster/geotiff.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <tiffio.h>

#include "base/io/geotiff_tags.hpp"
#include "base/platform/memory.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "base/utils/rss_sampler.hpp"
#include "model/raster/geo_raster.hpp"
#include "model/raster/lzw.hpp"

namespace alphashape {
namespace {

std::string temp_path(const std::string& name) {
    static int counter = 0;
    return platform::unique_temp_path(
        "alphashape_geotiff_overviews_test_" + std::to_string(++counter) + "_", "_" + name);
}

RasterGrid make_grid(int w, int h) {
    RasterGrid g;
    g.width = w;
    g.height = h;
    g.origin_x = 500000.0;
    g.origin_y = 5300000.0;
    g.pixel_size_x = 0.5;
    g.pixel_size_y = 0.5;
    return g;
}

/// Structured, non-constant float field whose 2x2 means are not representable
/// exactly, so a wrong reduction cannot hide.
float field(int x, int y) {
    return static_cast<float>((x * 7 + y * 13) % 1021) * 0.125F + static_cast<float>(x % 3);
}

std::vector<unsigned char> slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(in),
                                      std::istreambuf_iterator<char>());
}

/// One directory of a float TIFF as libtiff sees it.
struct FloatLevel {
    int width = 0;
    int height = 0;
    std::uint32_t subfile_type = 0;
    std::vector<float> data;
};

/// Every directory of a single-band float TIFF, in file order. `with_data`
/// false reads the directory headers only.
std::vector<FloatLevel> read_float_levels(const std::string& path, bool with_data) {
    install_geotiff_tags();
    std::vector<FloatLevel> levels;
    TIFF* tif = TIFFOpen(path.c_str(), "r");
    if (tif == nullptr) {
        ADD_FAILURE() << "libtiff cannot open " << path;
        return levels;
    }
    do {
        FloatLevel level;
        std::uint32_t w = 0;
        std::uint32_t h = 0;
        TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
        TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
        TIFFGetFieldDefaulted(tif, TIFFTAG_SUBFILETYPE, &level.subfile_type);
        level.width = static_cast<int>(w);
        level.height = static_cast<int>(h);
        if (with_data) {
            level.data.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
            for (std::uint32_t y = 0; y < h; ++y) {
                const int rc = TIFFReadScanline(
                    tif, level.data.data() + static_cast<std::size_t>(y) * w, y, 0);
                if (rc < 0) {
                    ADD_FAILURE() << "libtiff cannot decode row " << y << " of " << path;
                    break;
                }
            }
        }
        levels.push_back(std::move(level));
    } while (TIFFReadDirectory(tif) != 0);
    TIFFClose(tif);
    return levels;
}

/// The reference reduction: 2x2 mean in double, NaN and nodata left out, nodata
/// where nothing is valid. The addition order matches the writer's.
std::vector<float> reference_halve(const std::vector<float>& src, int w, int h,
                                   const std::optional<double>& nodata) {
    const int ow = (w + 1) / 2;
    const int oh = (h + 1) / 2;
    const float nd = nodata.has_value() ? static_cast<float>(*nodata) : 0.0F;
    std::vector<float> out(static_cast<std::size_t>(ow) * static_cast<std::size_t>(oh));
    for (int y = 0; y < oh; ++y) {
        for (int x = 0; x < ow; ++x) {
            double sum = 0.0;
            int n = 0;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const int yy = 2 * y + dy;
                    const int xx = 2 * x + dx;
                    if (yy >= h || xx >= w) {
                        continue;
                    }
                    const float v = src[static_cast<std::size_t>(yy) * static_cast<std::size_t>(w) +
                                        static_cast<std::size_t>(xx)];
                    if (std::isnan(v) || (nodata.has_value() && !(v < nd) && !(v > nd))) {
                        continue;
                    }
                    sum += static_cast<double>(v);
                    ++n;
                }
            }
            out[static_cast<std::size_t>(y) * static_cast<std::size_t>(ow) +
                static_cast<std::size_t>(x)] =
                n > 0 ? static_cast<float>(sum / static_cast<double>(n)) : nd;
        }
    }
    return out;
}

std::size_t count_mismatches(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        return std::max(a.size(), b.size());
    }
    std::size_t bad = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        // Written without ==, which -Wfloat-equal dislikes.
        if (a[i] < b[i] || a[i] > b[i]) {
            ++bad;
        }
    }
    return bad;
}

// ---------------------------------------------------------------------------
// Overviews
// ---------------------------------------------------------------------------

TEST(Overviews, LevelCount) {
    const int n = 5000;
    GeoTiffOptions options;
    options.epsg = 32632;
    options.compression = GeoTiffCompression::None;
    options.overview_levels = -1;
    options.strip_height = 64;
    const std::string path = temp_path("levels.tif");
    write_geotiff_float_streaming(
        path, make_grid(n, n),
        [](int x0, int y0, int w, int h, float* out) {
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    out[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                        static_cast<std::size_t>(x)] = field(x0 + x, y0 + y);
                }
            }
        },
        options);

    const std::vector<FloatLevel> levels = read_float_levels(path, true);
    ASSERT_EQ(levels.size(), 5U) << "5000^2 with auto levels: the base image and four overviews";
    const int expected_edge[5] = {5000, 2500, 1250, 625, 313};
    for (std::size_t k = 0; k < levels.size(); ++k) {
        EXPECT_EQ(levels[k].width, expected_edge[k]) << "level " << k;
        EXPECT_EQ(levels[k].height, expected_edge[k]) << "level " << k;
        EXPECT_EQ(levels[k].subfile_type, k == 0 ? 0U : 1U) << "level " << k;
    }

    // The base image is the source, each overview the box mean of the previous level.
    const std::size_t un = static_cast<std::size_t>(n);
    std::size_t base_bad = 0;
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
            const float v = levels[0].data[static_cast<std::size_t>(y) * un +
                                           static_cast<std::size_t>(x)];
            if (!(v >= field(x, y) && v <= field(x, y))) {
                ++base_bad;
            }
        }
    }
    EXPECT_EQ(base_bad, 0U);
    for (std::size_t k = 1; k < levels.size(); ++k) {
        const std::vector<float> expected =
            reference_halve(levels[k - 1].data, levels[k - 1].width, levels[k - 1].height, {});
        EXPECT_EQ(count_mismatches(levels[k].data, expected), 0U) << "level " << k;
    }

    // The reader still reads the base image and ignores the other directories.
    const GeoTiffInfo info = read_geotiff_info(path);
    EXPECT_EQ(info.grid.width, n);
    EXPECT_EQ(info.grid.height, n);
    EXPECT_EQ(info.epsg, 32632);
    std::remove(path.c_str());
}

TEST(Overviews, NodataAware) {
    const double nd = -9999.0;
    const float ndf = static_cast<float>(nd);
    const int w = 64;
    const int h = 48;
    GeoRaster<float> raster;
    raster.grid = make_grid(w, h);
    raster.channels = 1;
    raster.data.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), 4.0F);
    // Block (0,0): two valid cells; block (1,0): nothing valid; block (0,1): one valid cell.
    raster.at(0, 0) = 10.0F;
    raster.at(1, 0) = ndf;
    raster.at(0, 1) = ndf;
    raster.at(1, 1) = 20.0F;
    for (int y = 0; y < 2; ++y) {
        for (int x = 2; x < 4; ++x) {
            raster.at(x, y) = ndf;
        }
    }
    raster.at(0, 2) = ndf;
    raster.at(1, 2) = ndf;
    raster.at(0, 3) = ndf;
    raster.at(1, 3) = 7.0F;
    raster.at(10, 10) = std::numeric_limits<float>::quiet_NaN();

    GeoTiffOptions options;
    options.nodata = nd;
    options.overview_levels = 2;
    options.strip_height = 16;
    const std::string path = temp_path("nodata.tif");
    write_geotiff(path, raster, options);

    const std::vector<FloatLevel> levels = read_float_levels(path, true);
    ASSERT_EQ(levels.size(), 3U);
    EXPECT_EQ(levels[1].width, 32);
    EXPECT_EQ(levels[1].height, 24);
    EXPECT_EQ(levels[2].width, 16);
    EXPECT_EQ(levels[2].height, 12);
    const auto at1 = [&](int x, int y) {
        return levels[1].data[static_cast<std::size_t>(y) * 32U + static_cast<std::size_t>(x)];
    };
    EXPECT_EQ(at1(0, 0), 15.0F);   // (10 + 20) / 2: nodata left out of the mean
    EXPECT_EQ(at1(1, 0), ndf);     // every cell nodata
    EXPECT_EQ(at1(0, 1), 7.0F);    // a single valid cell
    EXPECT_EQ(at1(5, 5), 4.0F);    // the NaN cell is left out of its block
    EXPECT_EQ(at1(9, 9), 4.0F);    // untouched block
    // The block holding the NaN cell keeps the mean of its other three cells.
    // Level 2 is built from level 1: block (0,0) holds 15, nodata, 7 and 4.
    const float expected = static_cast<float>((15.0 + 7.0 + 4.0) / 3.0);
    EXPECT_EQ(levels[2].data[0], expected);
    EXPECT_EQ(count_mismatches(levels[1].data, reference_halve(levels[0].data, w, h, nd)), 0U);
    EXPECT_EQ(count_mismatches(levels[2].data, reference_halve(levels[1].data, 32, 24, nd)), 0U);

    // A raster that is all nodata stays all nodata on every level.
    std::fill(raster.data.begin(), raster.data.end(), ndf);
    write_geotiff(path, raster, options);
    for (const FloatLevel& level : read_float_levels(path, true)) {
        for (const float v : level.data) {
            ASSERT_EQ(v, ndf);
        }
    }
    // The nodata value and CRS survive.
    options.epsg = 32632;
    write_geotiff(path, raster, options);
    const GeoTiffInfo info = read_geotiff_info(path);
    ASSERT_TRUE(info.nodata.has_value());
    EXPECT_EQ(*info.nodata, nd);
    EXPECT_EQ(info.epsg, 32632);
    std::remove(path.c_str());
}

TEST(Overviews, StreamingMatchesBuffer) {
    GeoRaster<float> raster;
    raster.grid = make_grid(301, 187);
    raster.channels = 1;
    raster.data.resize(static_cast<std::size_t>(301) * 187U);
    for (int y = 0; y < 187; ++y) {
        for (int x = 0; x < 301; ++x) {
            raster.at(x, y) = field(x, y);
        }
    }
    for (const GeoTiffCompression comp :
         {GeoTiffCompression::Default, GeoTiffCompression::Lzw, GeoTiffCompression::Packbits}) {
        GeoTiffOptions options;
        options.epsg = 32632;
        options.compression = comp;
        options.overview_levels = 3;
        options.strip_height = 24;
        const std::string whole = temp_path("whole.tif");
        const std::string streamed = temp_path("streamed.tif");
        write_geotiff(whole, raster, options);
        write_geotiff_float_streaming(
            streamed, raster.grid,
            [&raster](int x0, int y0, int w, int h, float* out) {
                for (int y = 0; y < h; ++y) {
                    for (int x = 0; x < w; ++x) {
                        out[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                            static_cast<std::size_t>(x)] = raster.at(x0 + x, y0 + y);
                    }
                }
            },
            options);
        EXPECT_EQ(slurp(whole), slurp(streamed));
        EXPECT_EQ(read_float_levels(whole, false).size(), 4U);
        std::remove(whole.c_str());
        std::remove(streamed.c_str());
    }
}

TEST(Overviews, RejectsWhatItCannotWrite) {
    GeoRaster<std::uint8_t> rgb;
    rgb.grid = make_grid(64, 64);
    rgb.channels = 3;
    rgb.data.assign(64U * 64U * 3U, 100);
    const std::string path = temp_path("bad.tif");
    GeoTiffOptions jpeg;
    jpeg.compression = GeoTiffCompression::Jpeg;
    jpeg.overview_levels = 1;
    jpeg.strip_height = 16;
    EXPECT_THROW(write_geotiff(path, rgb, jpeg), ValueError);
    GeoTiffOptions negative;
    negative.strip_height = -4;
    EXPECT_THROW(write_geotiff(path, rgb, negative), ValueError);
    GeoTiffOptions deep;
    deep.overview_levels = 40;
    deep.strip_height = 16;
    EXPECT_THROW(write_geotiff(path, rgb, deep), ValueError);
    GeoTiffOptions tiny;
    tiny.overview_levels = 9;
    tiny.strip_height = 16;
    EXPECT_THROW(write_geotiff(path, rgb, tiny), ValueError);
    EXPECT_EQ(parse_geotiff_compression("PackBits"), GeoTiffCompression::Packbits);
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// Codecs
// ---------------------------------------------------------------------------

/// Packs codes of `width` bits, most significant bit first (TIFF 6.0 section 13).
std::vector<std::uint8_t> pack_codes(const std::vector<unsigned>& codes, int width) {
    std::vector<std::uint8_t> out;
    unsigned long long acc = 0;
    int bits = 0;
    for (const unsigned code : codes) {
        acc = (acc << width) | code;
        bits += width;
        while (bits >= 8) {
            out.push_back(static_cast<std::uint8_t>((acc >> (bits - 8)) & 0xFFU));
            bits -= 8;
        }
        acc &= (1ULL << bits) - 1ULL;
    }
    if (bits > 0) {
        out.push_back(static_cast<std::uint8_t>((acc << (8 - bits)) & 0xFFU));
    }
    return out;
}

void expect_lzw_round_trip(const std::vector<std::uint8_t>& data, const char* what) {
    const std::vector<std::uint8_t> packed = lzw::encode(data.data(), data.size());
    const std::vector<std::uint8_t> back = lzw::decode(packed.data(), packed.size(), data.size());
    EXPECT_EQ(back, data) << what;
    // Without a stated size the stream still ends at its End code.
    EXPECT_EQ(lzw::decode(packed.data(), packed.size()), data) << what;
}

TEST(GeoTiff, LzwRoundTrip) {
    // The worked example of the TIFF 6.0 specification: the strip
    // 7 7 7 8 8 7 7 6 6 compresses to the codes 256 7 258 8 8 258 6 6 257.
    const std::vector<std::uint8_t> example = {7, 7, 7, 8, 8, 7, 7, 6, 6};
    const std::vector<std::uint8_t> spec_stream =
        pack_codes({256, 7, 258, 8, 8, 258, 6, 6, 257}, 9);
    EXPECT_EQ(lzw::encode(example.data(), example.size()), spec_stream);
    EXPECT_EQ(lzw::decode(spec_stream.data(), spec_stream.size(), example.size()), example);

    std::mt19937 rng(20241);
    // Sizes straddling the code-width switches (511/1023/2047 entries) and the
    // table-full clear.
    for (const std::size_t size : {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{3},
                                   std::size_t{255}, std::size_t{256}, std::size_t{511},
                                   std::size_t{1000}, std::size_t{4093}, std::size_t{4094},
                                   std::size_t{4096}, std::size_t{70000}, std::size_t{400000}}) {
        std::vector<std::uint8_t> noise(size);
        for (std::uint8_t& b : noise) {
            b = static_cast<std::uint8_t>(rng() & 0xFFU);
        }
        expect_lzw_round_trip(noise, "random");
        std::vector<std::uint8_t> narrow(size);
        for (std::uint8_t& b : narrow) {
            b = static_cast<std::uint8_t>(rng() % 3U);
        }
        expect_lzw_round_trip(narrow, "three symbols");
        std::vector<std::uint8_t> ramp(size);
        for (std::size_t i = 0; i < size; ++i) {
            ramp[i] = static_cast<std::uint8_t>((i / 7U + i % 5U) & 0xFFU);
        }
        expect_lzw_round_trip(ramp, "structured");
        expect_lzw_round_trip(std::vector<std::uint8_t>(size, 0), "zeros");
        expect_lzw_round_trip(std::vector<std::uint8_t>(size, 255), "ones");
    }

    // A corrupt stream is an error, not garbage.
    const std::vector<std::uint8_t> junk = {0xFF, 0xFF, 0xFF, 0xFF};
    EXPECT_THROW(lzw::decode(junk.data(), junk.size(), 16), ProjectIOError);
    const std::vector<std::uint8_t> truncated(spec_stream.begin(), spec_stream.begin() + 4);
    EXPECT_THROW(lzw::decode(truncated.data(), truncated.size(), example.size()), ProjectIOError);

    // Our encoder -> libtiff's reader.
    {
        GeoRaster<float> raster;
        raster.grid = make_grid(131, 77);
        raster.channels = 1;
        raster.data.resize(131U * 77U);
        for (int y = 0; y < 77; ++y) {
            for (int x = 0; x < 131; ++x) {
                raster.at(x, y) = field(x, y);
            }
        }
        GeoTiffOptions options;
        options.compression = GeoTiffCompression::Lzw;
        options.overview_levels = 2;
        options.strip_height = 10;
        const std::string path = temp_path("lzw_float.tif");
        write_geotiff(path, raster, options);
        EXPECT_EQ(count_mismatches(read_geotiff_float(path).data, raster.data), 0U);
        std::remove(path.c_str());
    }

    // libtiff's encoder -> our decoder. An 8-bit grey strip file with the
    // horizontal predictor: decode each raw strip and undo the differencing.
    {
        GeoRaster<std::uint8_t> raster;
        raster.grid = make_grid(173, 61);
        raster.channels = 1;
        raster.data.resize(173U * 61U);
        for (int y = 0; y < 61; ++y) {
            for (int x = 0; x < 173; ++x) {
                raster.at(x, y) = static_cast<std::uint8_t>((x * 3 + y * 5 + (x * y) % 11) % 256);
            }
        }
        GeoTiffOptions options;
        options.compression = GeoTiffCompression::Lzw;
        options.strip_height = 8;
        const std::string path = temp_path("lzw_u8.tif");
        write_geotiff(path, raster, options);
        install_geotiff_tags();
        TIFF* tif = TIFFOpen(path.c_str(), "r");
        ASSERT_NE(tif, nullptr);
        std::uint16_t codec = 0;
        std::uint16_t predictor = 0;
        TIFFGetField(tif, TIFFTAG_COMPRESSION, &codec);
        TIFFGetFieldDefaulted(tif, TIFFTAG_PREDICTOR, &predictor);
        EXPECT_EQ(codec, COMPRESSION_LZW);
        EXPECT_EQ(predictor, PREDICTOR_HORIZONTAL);
        const tstrip_t strips = TIFFNumberOfStrips(tif);
        EXPECT_EQ(strips, 8U);  // 61 rows in strips of 8
        std::vector<std::uint8_t> decoded;
        for (tstrip_t s = 0; s < strips; ++s) {
            std::vector<std::uint8_t> raw(static_cast<std::size_t>(TIFFRawStripSize(tif, s)));
            ASSERT_EQ(TIFFReadRawStrip(tif, s, raw.data(), static_cast<tmsize_t>(raw.size())),
                      static_cast<tmsize_t>(raw.size()));
            const std::size_t rows = std::min<std::size_t>(8, 61U - static_cast<std::size_t>(s) * 8U);
            const std::vector<std::uint8_t> strip = lzw::decode(raw.data(), raw.size(), rows * 173U);
            for (std::size_t r = 0; r < rows; ++r) {
                std::uint8_t running = 0;
                for (std::size_t x = 0; x < 173; ++x) {
                    running = static_cast<std::uint8_t>(running + strip[r * 173U + x]);
                    decoded.push_back(running);
                }
            }
        }
        TIFFClose(tif);
        EXPECT_EQ(decoded, raster.data);
        std::remove(path.c_str());
    }
}

TEST(GeoTiff, StripCodecsRoundTrip) {
    const int w = 97;
    const int h = 61;
    const std::size_t pixels = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    GeoRaster<float> fl;
    fl.grid = make_grid(w, h);
    fl.channels = 1;
    fl.data.resize(pixels);
    GeoRaster<std::uint8_t> rgb;
    rgb.grid = fl.grid;
    rgb.channels = 3;
    rgb.data.resize(pixels * 3U);
    GeoRaster<std::uint8_t> rgba;
    rgba.grid = fl.grid;
    rgba.channels = 4;
    rgba.data.resize(pixels * 4U);
    GeoRaster<std::uint16_t> u16;
    u16.grid = fl.grid;
    u16.channels = 3;
    u16.data.resize(pixels * 3U);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            fl.at(x, y) = field(x, y) - 50.0F;
            for (int c = 0; c < 3; ++c) {
                rgb.at(x, y, c) = static_cast<std::uint8_t>((x * (c + 2) + y * 3 + (x ^ y)) % 256);
                u16.at(x, y, c) = static_cast<std::uint16_t>((x * 701 + y * 97 * (c + 1)) % 65536);
            }
            for (int c = 0; c < 4; ++c) {
                rgba.at(x, y, c) = static_cast<std::uint8_t>(c == 3 ? ((x / 8) % 2) * 255
                                                                    : (x + 2 * y + 40 * c) % 256);
            }
        }
    }
    for (const GeoTiffCompression comp :
         {GeoTiffCompression::None, GeoTiffCompression::Deflate, GeoTiffCompression::Lzw,
          GeoTiffCompression::Packbits}) {
        GeoTiffOptions options;
        options.epsg = 32632;
        options.compression = comp;
        options.overview_levels = 2;
        options.strip_height = 16;
        const std::string path = temp_path("codec.tif");
        write_geotiff(path, fl, options);
        EXPECT_EQ(count_mismatches(read_geotiff_float(path).data, fl.data), 0U);
        EXPECT_EQ(read_float_levels(path, false).size(), 3U);
        write_geotiff(path, rgb, options);
        EXPECT_EQ(read_geotiff_u8(path).data, rgb.data);
        write_geotiff(path, rgba, options);
        EXPECT_EQ(read_geotiff_u8(path).data, rgba.data);
        write_geotiff(path, u16, options);
        EXPECT_EQ(read_geotiff_u16(path).data, u16.data);
        std::remove(path.c_str());
    }
    // Larger bands, one strip taller than the raster, and a one-row strip.
    for (const int strip : {1, 7, 1000}) {
        GeoTiffOptions options;
        options.compression = GeoTiffCompression::Deflate;
        options.overview_levels = 1;
        options.strip_height = strip;
        const std::string path = temp_path("strips.tif");
        write_geotiff(path, fl, options);
        EXPECT_EQ(count_mismatches(read_geotiff_float(path).data, fl.data), 0U) << strip;
        std::remove(path.c_str());
    }
    // Strips without overviews go through libtiff and read back the same.
    GeoTiffOptions plain;
    plain.strip_height = 9;
    const std::string path = temp_path("plain.tif");
    write_geotiff(path, fl, plain);
    EXPECT_EQ(count_mismatches(read_geotiff_float(path).data, fl.data), 0U);
    EXPECT_FALSE(read_geotiff_info(path).tiled);
    std::remove(path.c_str());
}

TEST(GeoTiff, JpegCompressionRgb) {
    const int w = 256;
    const int h = 192;
    GeoRaster<std::uint8_t> rgb;
    rgb.grid = make_grid(w, h);
    rgb.channels = 3;
    rgb.data.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3U);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            rgb.at(x, y, 0) = static_cast<std::uint8_t>(40 + x * 150 / w);
            rgb.at(x, y, 1) = static_cast<std::uint8_t>(60 + y * 120 / h);
            rgb.at(x, y, 2) = static_cast<std::uint8_t>(
                128 + static_cast<int>(40.0 * std::sin(x * 0.05) * std::cos(y * 0.04)));
        }
    }
    GeoTiffOptions options;
    options.compression = GeoTiffCompression::Jpeg;
    options.jpeg_quality = 90;
    const std::string path = temp_path("jpeg.tif");
    write_geotiff(path, rgb, options);
    const GeoRaster<std::uint8_t> back = read_geotiff_u8(path);
    ASSERT_EQ(back.data.size(), rgb.data.size());
    double mse = 0.0;
    for (std::size_t i = 0; i < rgb.data.size(); ++i) {
        const double d = static_cast<double>(back.data[i]) - static_cast<double>(rgb.data[i]);
        mse += d * d;
    }
    mse /= static_cast<double>(rgb.data.size());
    const double psnr = mse <= 0.0 ? 999.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
    std::cout << "[jpeg-rgb] psnr_db=" << psnr << std::endl;
    EXPECT_GE(psnr, 35.0);

    // Only 8-bit grey/RGB can be JPEG compressed.
    GeoRaster<float> fl;
    fl.grid = make_grid(32, 32);
    fl.channels = 1;
    fl.data.assign(32U * 32U, 1.0F);
    EXPECT_THROW(write_geotiff(path, fl, options), ValueError);
    GeoRaster<std::uint8_t> rgba;
    rgba.grid = make_grid(32, 32);
    rgba.channels = 4;
    rgba.data.assign(32U * 32U * 4U, 9);
    EXPECT_THROW(write_geotiff(path, rgba, options), ValueError);
    GeoTiffOptions bad_quality = options;
    bad_quality.jpeg_quality = 0;
    EXPECT_THROW(write_geotiff(path, rgb, bad_quality), ValueError);
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// Defaults
// ---------------------------------------------------------------------------

/// The float writer as it was before the extended layout options: libtiff
/// straight through, tiled, Deflate with the floating-point predictor.
void legacy_write_float(const std::string& path, const GeoRaster<float>& raster, int tile,
                        std::optional<double> nodata) {
    install_geotiff_tags();
    TIFF* tif = TIFFOpen(path.c_str(), "w");
    ASSERT_NE(tif, nullptr);
    TIFFSetField(tif, TIFFTAG_TILEWIDTH, tile);
    TIFFSetField(tif, TIFFTAG_TILELENGTH, tile);
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, static_cast<std::uint32_t>(raster.grid.width));
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, static_cast<std::uint32_t>(raster.grid.height));
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 32);
    TIFFSetField(tif, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
    TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_IEEEFP);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(tif, TIFFTAG_PREDICTOR, PREDICTOR_FLOATINGPOINT);
    const double scale[3] = {raster.grid.pixel_size_x, raster.grid.pixel_size_y, 0.0};
    TIFFSetField(tif, kTagModelPixelScale, 3, scale);
    const double tie[6] = {0.0, 0.0, 0.0, raster.grid.origin_x, raster.grid.origin_y, 0.0};
    TIFFSetField(tif, kTagModelTiepoint, 6, tie);
    const std::uint16_t keys[16] = {1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32632};
    TIFFSetField(tif, kTagGeoKeyDirectory, 16U, keys);
    if (nodata.has_value()) {
        char buffer[64];
        std::snprintf(buffer, sizeof(buffer), "%.17g", *nodata);
        TIFFSetField(tif, kTagGdalNodata, buffer);
    }
    const int w = raster.grid.width;
    const int h = raster.grid.height;
    std::vector<float> buf(static_cast<std::size_t>(tile) * static_cast<std::size_t>(tile));
    for (int y = 0; y < h; y += tile) {
        for (int x = 0; x < w; x += tile) {
            std::fill(buf.begin(), buf.end(),
                      nodata.has_value() ? static_cast<float>(*nodata) : 0.0F);
            for (int ty = 0; ty < std::min(tile, h - y); ++ty) {
                for (int tx = 0; tx < std::min(tile, w - x); ++tx) {
                    buf[static_cast<std::size_t>(ty * tile + tx)] = raster.at(x + tx, y + ty);
                }
            }
            ASSERT_GE(TIFFWriteTile(tif, buf.data(), static_cast<std::uint32_t>(x),
                                    static_cast<std::uint32_t>(y), 0, 0),
                      0);
        }
    }
    TIFFFlush(tif);
    TIFFClose(tif);
}

TEST(GeoTiff, DefaultsUnchanged) {
    GeoRaster<float> raster;
    raster.grid = make_grid(137, 91);
    raster.channels = 1;
    raster.data.resize(137U * 91U);
    for (int y = 0; y < 91; ++y) {
        for (int x = 0; x < 137; ++x) {
            raster.at(x, y) = field(x, y);
        }
    }
    const std::string expected = temp_path("legacy.tif");
    legacy_write_float(expected, raster, 32, -32767.0);

    GeoTiffOptions options;  // every new option at its default
    options.epsg = 32632;
    options.tile_size = 32;
    options.nodata = -32767.0;
    EXPECT_EQ(options.overview_levels, 0);
    EXPECT_EQ(options.strip_height, 0);
    EXPECT_EQ(options.compression, GeoTiffCompression::Default);
    EXPECT_EQ(options.jpeg_quality, 90);
    const std::string actual = temp_path("default.tif");
    write_geotiff(actual, raster, options);
    EXPECT_EQ(slurp(expected), slurp(actual));

    // The streaming writer with defaults is the same file again.
    const std::string streamed = temp_path("streamed.tif");
    write_geotiff_float_streaming(
        streamed, raster.grid,
        [&raster](int x0, int y0, int w, int h, float* out) {
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    out[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                        static_cast<std::size_t>(x)] = raster.at(x0 + x, y0 + y);
                }
            }
        },
        options);
    EXPECT_EQ(slurp(expected), slurp(streamed));
    std::remove(expected.c_str());
    std::remove(actual.c_str());
    std::remove(streamed.c_str());
}

// ---------------------------------------------------------------------------
// Memory (heavy lane)
// ---------------------------------------------------------------------------

TEST(GeoTiff, StreamingWriterMemory) {
    const int n = 20000;
    GeoTiffOptions options;
    options.epsg = 32632;
    options.compression = GeoTiffCompression::Deflate;
    options.overview_levels = -1;
    options.nodata = -9999.0;
    const std::string path = temp_path("big.tif");
    const std::uint64_t before = platform::current_resident_set_bytes();
    if (before == 0) {
        GTEST_SKIP() << "RSS is not readable on this platform";
    }
    base::RssSampler sampler(std::chrono::milliseconds(50));
    const std::uint64_t baseline = std::max(before, platform::current_resident_set_bytes());
    const auto t0 = std::chrono::steady_clock::now();
    write_geotiff_float_streaming(
        path, make_grid(n, n),
        [](int x0, int y0, int w, int h, float* out) {
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    out[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                        static_cast<std::size_t>(x)] =
                        static_cast<float>(((x0 + x) + 3 * (y0 + y)) % 4096);
                }
            }
        },
        options);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    sampler.stop();
    const std::uint64_t peak = sampler.peak();
    const std::uint64_t growth = peak > baseline ? peak - baseline : 0;
    std::cout << "[geotiff-stream] write_seconds=" << seconds << " rss_growth_bytes=" << growth
              << std::endl;
    EXPECT_LE(growth, 64ULL * 1024ULL * 1024ULL)
        << "RSS grew by " << growth << " bytes during a 20000 x 20000 write with overviews";

    // 20000 -> 10000 -> 5000 -> 2500 -> 1250 -> 625 -> 313: six overviews.
    const std::vector<FloatLevel> levels = read_float_levels(path, false);
    ASSERT_EQ(levels.size(), 7U);
    EXPECT_EQ(levels[0].width, n);
    EXPECT_EQ(levels[1].width, 10000);
    EXPECT_EQ(levels[6].width, 313);
    EXPECT_EQ(levels[6].height, 313);

    // Spot-check base rows through libtiff.
    install_geotiff_tags();
    TIFF* tif = TIFFOpen(path.c_str(), "r");
    ASSERT_NE(tif, nullptr);
    std::uint32_t rows_per_strip = 0;
    ASSERT_EQ(TIFFGetField(tif, TIFFTAG_ROWSPERSTRIP, &rows_per_strip), 1);
    ASSERT_GT(rows_per_strip, 0U);
    std::vector<float> strip(static_cast<std::size_t>(rows_per_strip) * static_cast<std::size_t>(n));
    for (const int y : {0, 12345, n - 1}) {
        // Compressed strips have no random access by scanline: decode the one strip.
        const std::uint32_t index = static_cast<std::uint32_t>(y) / rows_per_strip;
        ASSERT_GT(TIFFReadEncodedStrip(tif, index, strip.data(),
                                       static_cast<tmsize_t>(strip.size() * sizeof(float))),
                  0);
        const float* row = strip.data() + static_cast<std::size_t>(static_cast<std::uint32_t>(y) -
                                                                   index * rows_per_strip) *
                                              static_cast<std::size_t>(n);
        std::size_t bad = 0;
        for (int x = 0; x < n; ++x) {
            const float want = static_cast<float>((x + 3 * y) % 4096);
            if (!(row[x] >= want && row[x] <= want)) {
                ++bad;
            }
        }
        EXPECT_EQ(bad, 0U) << "row " << y;
    }
    TIFFClose(tif);
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// External validator
// ---------------------------------------------------------------------------

#if !defined(_WIN32)
/// Runs `command` and returns its output and exit status (-1 when it cannot start).
int run_capture(const std::string& command, std::string& output) {
    std::FILE* pipe = popen((command + " 2>&1").c_str(), "r");
    if (pipe == nullptr) {
        return -1;
    }
    char buffer[4096];
    while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr) {
        output += buffer;
    }
    return pclose(pipe);
}
#endif

TEST(Overviews, ExternalValidator) {
#if defined(_WIN32)
    GTEST_SKIP() << "the external validators are only run on POSIX hosts";
#else
    std::string probe;
    const bool have_gdal = run_capture("command -v gdalinfo", probe) == 0;
    std::string probe_tiff;
    const bool have_tiffinfo = run_capture("command -v tiffinfo", probe_tiff) == 0;
    if (!have_gdal && !have_tiffinfo) {
        GTEST_SKIP() << "neither gdalinfo nor tiffinfo is installed";
    }

    GeoTiffOptions options;
    options.epsg = 32632;
    options.nodata = -9999.0;
    options.compression = GeoTiffCompression::Lzw;
    options.overview_levels = -1;
    options.strip_height = 128;
    // 3000 -> 1500 -> 750 -> 375: three overviews.
    GeoRaster<float> raster;
    raster.grid = make_grid(3000, 2400);
    raster.channels = 1;
    raster.data.resize(3000U * 2400U);
    for (int y = 0; y < 2400; ++y) {
        for (int x = 0; x < 3000; ++x) {
            raster.at(x, y) = field(x, y);
        }
    }
    const std::string path = temp_path("validator.tif");
    write_geotiff(path, raster, options);

    if (have_gdal) {
        std::string report;
        ASSERT_EQ(run_capture("gdalinfo \"" + path + "\"", report), 0) << report;
        // "Overviews: 1500x1200, 750x600, 375x300" on the band.
        const std::size_t at = report.find("Overviews:");
        ASSERT_NE(at, std::string::npos) << report;
        const std::size_t end = report.find('\n', at);
        const std::string line = report.substr(at, end - at);
        EXPECT_EQ(std::count(line.begin(), line.end(), 'x'), 3) << line;
        EXPECT_NE(line.find("1500x1200"), std::string::npos) << line;
        EXPECT_NE(report.find("32632"), std::string::npos) << report;
        EXPECT_NE(report.find("NoData Value=-9999"), std::string::npos) << report;
        EXPECT_NE(report.find("Size is 3000, 2400"), std::string::npos) << report;
    } else {
        std::string report;
        ASSERT_EQ(run_capture("tiffinfo \"" + path + "\"", report), 0) << report;
        std::size_t directories = 0;
        for (std::size_t at = report.find("TIFF Directory at offset"); at != std::string::npos;
             at = report.find("TIFF Directory at offset", at + 1)) {
            ++directories;
        }
        EXPECT_EQ(directories, 4U) << report;
    }
    std::remove(path.c_str());
#endif
}

}  // namespace
}  // namespace alphashape
