// Tests for the extended GeoTIFF writer: Cloud-Optimized layout, internal
// overviews, BigTIFF, compression, and that the default options still write the
// exact bytes of the historical writer. The file structure is checked with a
// small TIFF directory parser written here, independent of libtiff's reader.
#include "model/raster/geotiff.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <tiffio.h>

#include "base/io/geotiff_tags.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape {
namespace {

std::string temp_path(const std::string& name) {
    static int counter = 0;
    return platform::unique_temp_path("alphashape_geotiff_cog_test_" + std::to_string(++counter) + "_",
                                      "_" + name);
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

GeoRaster<float> make_float(int w, int h) {
    GeoRaster<float> r;
    r.grid = make_grid(w, h);
    r.channels = 1;
    r.data.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            r.at(x, y) = static_cast<float>(x) * 0.5F + static_cast<float>(y) * 0.25F;
        }
    }
    return r;
}

GeoRaster<std::uint8_t> make_rgb(int w, int h, int channels = 3) {
    GeoRaster<std::uint8_t> r;
    r.grid = make_grid(w, h);
    r.channels = channels;
    r.data.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) *
                  static_cast<std::size_t>(channels));
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int c = 0; c < channels; ++c) {
                const int v = c == 3 ? 255 : (x + 2 * y + 40 * c) / 3;
                r.at(x, y, c) = static_cast<std::uint8_t>(v % 256);
            }
        }
    }
    return r;
}

std::vector<unsigned char> slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(in),
                                      std::istreambuf_iterator<char>());
}

std::uint64_t rd(const std::vector<unsigned char>& b, std::uint64_t pos, std::size_t n) {
    std::uint64_t v = 0;
    for (std::size_t i = 0; i < n; ++i) {
        v |= static_cast<std::uint64_t>(b.at(static_cast<std::size_t>(pos) + i)) << (8U * i);
    }
    return v;
}

struct ParsedIfd {
    std::uint64_t offset = 0;
    std::uint64_t end = 0;
    std::uint64_t subfile_type = 0;
    std::uint64_t width = 0;
    std::uint64_t height = 0;
    std::uint64_t tile_width = 0;
    std::uint64_t tile_height = 0;
    std::vector<std::uint64_t> tile_offsets;
    std::vector<std::uint64_t> tile_counts;
};

struct ParsedTiff {
    bool big = false;
    std::vector<ParsedIfd> ifds;
};

/// Walks the IFD chain of a little-endian classic or BigTIFF file.
void parse_tiff(const std::string& path, ParsedTiff& out) {
    const std::vector<unsigned char> b = slurp(path);
    ASSERT_GE(b.size(), 16U);
    ASSERT_EQ(b[0], 'I');
    ASSERT_EQ(b[1], 'I');
    const std::uint64_t version = rd(b, 2, 2);
    ASSERT_TRUE(version == 42U || version == 43U);
    out.big = version == 43U;
    const std::size_t inline_cap = out.big ? 8U : 4U;
    std::uint64_t next = out.big ? rd(b, 8, 8) : rd(b, 4, 4);
    int guard = 0;
    while (next != 0U && ++guard < 64) {
        ParsedIfd ifd;
        ifd.offset = next;
        const std::uint64_t n = out.big ? rd(b, next, 8) : rd(b, next, 2);
        std::uint64_t pos = next + (out.big ? 8U : 2U);
        for (std::uint64_t e = 0; e < n; ++e) {
            const auto tag = static_cast<std::uint16_t>(rd(b, pos, 2));
            const auto type = static_cast<std::uint16_t>(rd(b, pos + 2, 2));
            const std::uint64_t count = out.big ? rd(b, pos + 4, 8) : rd(b, pos + 4, 4);
            const std::uint64_t value_pos = pos + (out.big ? 12U : 8U);
            const std::size_t elem = type == 3 ? 2U : type == 4 ? 4U : type == 16 ? 8U : 1U;
            const std::uint64_t value_at =
                count * elem <= inline_cap ? value_pos : rd(b, value_pos, inline_cap);
            const auto scalar = [&]() { return rd(b, value_at, elem); };
            const auto array = [&](std::vector<std::uint64_t>& dst) {
                for (std::uint64_t i = 0; i < count; ++i) {
                    dst.push_back(rd(b, value_at + i * elem, elem));
                }
            };
            switch (tag) {
                case 254:
                    ifd.subfile_type = scalar();
                    break;
                case 256:
                    ifd.width = scalar();
                    break;
                case 257:
                    ifd.height = scalar();
                    break;
                case 322:
                    ifd.tile_width = scalar();
                    break;
                case 323:
                    ifd.tile_height = scalar();
                    break;
                case 324:
                    array(ifd.tile_offsets);
                    break;
                case 325:
                    array(ifd.tile_counts);
                    break;
                default:
                    break;
            }
            pos += out.big ? 20U : 12U;
        }
        ifd.end = pos + (out.big ? 8U : 4U);
        next = out.big ? rd(b, pos, 8) : rd(b, pos, 4);
        out.ifds.push_back(std::move(ifd));
    }
}

double mean_abs_diff_f(const std::vector<float>& a, const std::vector<float>& b) {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    }
    return sum / static_cast<double>(a.size());
}

double psnr_u8(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
    double mse = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        mse += d * d;
    }
    mse /= static_cast<double>(a.size());
    return mse <= 0.0 ? 999.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
}

// ---------------------------------------------------------------------------
// Defaults reproduce the historical writer byte for byte
// ---------------------------------------------------------------------------

/// The writer as it was before the extended options: libtiff straight through.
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

void legacy_write_rgb(const std::string& path, const GeoRaster<std::uint8_t>& raster, int tile) {
    install_geotiff_tags();
    TIFF* tif = TIFFOpen(path.c_str(), "w");
    ASSERT_NE(tif, nullptr);
    TIFFSetField(tif, TIFFTAG_TILEWIDTH, tile);
    TIFFSetField(tif, TIFFTAG_TILELENGTH, tile);
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, static_cast<std::uint32_t>(raster.grid.width));
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, static_cast<std::uint32_t>(raster.grid.height));
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, raster.channels);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 8);
    TIFFSetField(tif, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
    TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
    TIFFSetField(tif, TIFFTAG_PREDICTOR, PREDICTOR_HORIZONTAL);
    const double scale[3] = {raster.grid.pixel_size_x, raster.grid.pixel_size_y, 0.0};
    TIFFSetField(tif, kTagModelPixelScale, 3, scale);
    const double tie[6] = {0.0, 0.0, 0.0, raster.grid.origin_x, raster.grid.origin_y, 0.0};
    TIFFSetField(tif, kTagModelTiepoint, 6, tie);
    const std::uint16_t keys[16] = {1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32632};
    TIFFSetField(tif, kTagGeoKeyDirectory, 16U, keys);
    const int w = raster.grid.width;
    const int h = raster.grid.height;
    const std::size_t ch = static_cast<std::size_t>(raster.channels);
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(tile) * static_cast<std::size_t>(tile) * ch);
    for (int y = 0; y < h; y += tile) {
        for (int x = 0; x < w; x += tile) {
            std::fill(buf.begin(), buf.end(), std::uint8_t{0});
            for (int ty = 0; ty < std::min(tile, h - y); ++ty) {
                for (int tx = 0; tx < std::min(tile, w - x); ++tx) {
                    for (int c = 0; c < raster.channels; ++c) {
                        buf[(static_cast<std::size_t>(ty * tile + tx)) * ch +
                            static_cast<std::size_t>(c)] = raster.at(x + tx, y + ty, c);
                    }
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

TEST(GeoTiffCog, DefaultsReproduceTheHistoricalBytes) {
    {
        const GeoRaster<float> raster = make_float(70, 45);
        const std::string expected = temp_path("legacy_float.tif");
        const std::string actual = temp_path("new_float.tif");
        legacy_write_float(expected, raster, 32, std::nullopt);
        GeoTiffOptions options;
        options.epsg = 32632;
        options.tile_size = 32;
        write_geotiff(actual, raster, options);
        EXPECT_EQ(slurp(expected), slurp(actual));
        std::remove(expected.c_str());
        std::remove(actual.c_str());
    }
    {
        const GeoRaster<float> raster = make_float(33, 17);
        const std::string expected = temp_path("legacy_float_nd.tif");
        const std::string actual = temp_path("new_float_nd.tif");
        legacy_write_float(expected, raster, 16, -32767.0);
        GeoTiffOptions options;
        options.epsg = 32632;
        options.tile_size = 16;
        options.nodata = -32767.0;
        write_geotiff(actual, raster, options);
        EXPECT_EQ(slurp(expected), slurp(actual));
        std::remove(expected.c_str());
        std::remove(actual.c_str());
    }
    {
        const GeoRaster<std::uint8_t> raster = make_rgb(50, 40);
        const std::string expected = temp_path("legacy_rgb.tif");
        const std::string actual = temp_path("new_rgb.tif");
        legacy_write_rgb(expected, raster, 16);
        GeoTiffOptions options;
        options.epsg = 32632;
        options.tile_size = 16;
        write_geotiff(actual, raster, options);
        EXPECT_EQ(slurp(expected), slurp(actual));
        std::remove(expected.c_str());
        std::remove(actual.c_str());
    }
}

// ---------------------------------------------------------------------------
// Cloud-Optimized structure
// ---------------------------------------------------------------------------

TEST(GeoTiffCog, LayoutPutsEveryDirectoryBeforeTheTiles) {
    const GeoRaster<float> raster = make_float(200, 150);
    GeoTiffOptions options;
    options.epsg = 32632;
    options.tile_size = 64;
    options.cog = true;
    options.overview_levels = -1;  // 200 -> 100 -> 50: two overviews
    options.nodata = -9999.0;
    const std::string path = temp_path("cog.tif");
    write_geotiff(path, raster, options);

    ParsedTiff parsed;
    parse_tiff(path, parsed);
    ASSERT_EQ(parsed.ifds.size(), 3U);
    EXPECT_FALSE(parsed.big);
    const std::uint64_t widths[3] = {200, 100, 50};
    const std::uint64_t heights[3] = {150, 75, 38};
    std::uint64_t first_tile = ~std::uint64_t{0};
    for (std::size_t i = 0; i < 3; ++i) {
        const ParsedIfd& ifd = parsed.ifds[i];
        EXPECT_EQ(ifd.width, widths[i]);
        EXPECT_EQ(ifd.height, heights[i]);
        EXPECT_EQ(ifd.tile_width, 64U);
        EXPECT_EQ(ifd.tile_height, 64U);
        EXPECT_EQ(ifd.subfile_type, i == 0 ? 0U : 1U);
        const std::uint64_t tiles = ((ifd.width + 63) / 64) * ((ifd.height + 63) / 64);
        ASSERT_EQ(ifd.tile_offsets.size(), tiles);
        ASSERT_EQ(ifd.tile_counts.size(), tiles);
        for (std::size_t t = 1; t < tiles; ++t) {
            EXPECT_EQ(ifd.tile_offsets[t], ifd.tile_offsets[t - 1] + ifd.tile_counts[t - 1]);
        }
        first_tile = std::min(first_tile, ifd.tile_offsets.front());
        if (i > 0) {
            EXPECT_GT(ifd.offset, parsed.ifds[i - 1].offset);
        }
    }
    // Directories and their out-of-line values come first, then the tiles:
    // overviews from the smallest, the full-resolution image last.
    EXPECT_LT(parsed.ifds[2].end, first_tile);
    EXPECT_LT(parsed.ifds[2].tile_offsets.back(), parsed.ifds[1].tile_offsets.front());
    EXPECT_LT(parsed.ifds[1].tile_offsets.back(), parsed.ifds[0].tile_offsets.front());

    // Our own reader sees the full-resolution image unchanged.
    const GeoRaster<float> back = read_geotiff_float(path);
    EXPECT_EQ(back.data, raster.data);
    EXPECT_DOUBLE_EQ(back.grid.origin_x, raster.grid.origin_x);
    EXPECT_DOUBLE_EQ(back.grid.pixel_size_x, raster.grid.pixel_size_x);
    const GeoTiffInfo info = read_geotiff_info(path);
    EXPECT_EQ(info.epsg, 32632);
    ASSERT_TRUE(info.nodata.has_value());
    EXPECT_DOUBLE_EQ(*info.nodata, -9999.0);
    std::remove(path.c_str());
}

TEST(GeoTiffCog, OverviewsReadable) {
    GeoRaster<float> raster;
    raster.grid = make_grid(100, 60);
    raster.channels = 1;
    raster.data.assign(100U * 60U, 7.5F);
    GeoTiffOptions options;
    options.tile_size = 16;
    options.overview_levels = 3;
    const std::string path = temp_path("ovr.tif");
    write_geotiff(path, raster, options);

    install_geotiff_tags();
    TIFF* tif = TIFFOpen(path.c_str(), "r");
    ASSERT_NE(tif, nullptr);
    ASSERT_EQ(TIFFNumberOfDirectories(tif), 4U);
    const std::uint32_t widths[4] = {100, 50, 25, 13};
    const std::uint32_t heights[4] = {60, 30, 15, 8};
    for (std::uint16_t d = 0; d < 4; ++d) {
        ASSERT_EQ(TIFFSetDirectory(tif, d), 1);
        std::uint32_t w = 0;
        std::uint32_t h = 0;
        TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
        TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
        EXPECT_EQ(w, widths[d]);
        EXPECT_EQ(h, heights[d]);
        std::vector<float> tile(16U * 16U);
        ASSERT_GE(TIFFReadTile(tif, tile.data(), 0, 0, 0, 0), 0);
        EXPECT_FLOAT_EQ(tile[0], 7.5F);
    }
    TIFFClose(tif);
    std::remove(path.c_str());
}

TEST(GeoTiffCog, RgbaOverviewsKeepAlphaAndColour) {
    GeoRaster<std::uint8_t> raster = make_rgb(64, 48, 4);
    GeoTiffOptions options;
    options.tile_size = 16;
    options.overview_levels = 1;
    options.compression = GeoTiffCompression::Lzw;
    const std::string path = temp_path("rgba.tif");
    write_geotiff(path, raster, options);
    EXPECT_EQ(read_geotiff_u8(path).data, raster.data);
    ParsedTiff parsed;
    parse_tiff(path, parsed);
    EXPECT_EQ(parsed.ifds.size(), 2U);
    std::remove(path.c_str());
}

TEST(GeoTiffCog, BigTiffHeader) {
    const GeoRaster<float> raster = make_float(48, 48);
    for (const bool cog : {false, true}) {
        GeoTiffOptions options;
        options.tile_size = 16;
        options.bigtiff = true;
        options.cog = cog;
        options.overview_levels = cog ? 1 : 0;
        const std::string path = temp_path("big.tif");
        write_geotiff(path, raster, options);
        const std::vector<unsigned char> bytes = slurp(path);
        ASSERT_GE(bytes.size(), 16U);
        EXPECT_EQ(rd(bytes, 2, 2), 43U) << "cog=" << cog;
        EXPECT_EQ(rd(bytes, 4, 2), 8U);
        EXPECT_EQ(read_geotiff_float(path).data, raster.data);
        std::remove(path.c_str());
    }
    GeoTiffOptions classic;
    classic.tile_size = 16;
    classic.cog = true;
    const std::string path = temp_path("classic.tif");
    write_geotiff(path, raster, classic);
    EXPECT_EQ(rd(slurp(path), 2, 2), 42U);
    std::remove(path.c_str());
}

TEST(GeoTiffCog, CompressionRoundTrip) {
    const GeoRaster<float> fraster = make_float(96, 80);
    const GeoRaster<std::uint8_t> rgb = make_rgb(96, 80);
    const GeoRaster<std::uint8_t> grey = make_rgb(96, 80, 1);
    for (const bool cog : {false, true}) {
        for (const GeoTiffCompression comp :
             {GeoTiffCompression::None, GeoTiffCompression::Deflate, GeoTiffCompression::Lzw}) {
            GeoTiffOptions options;
            options.tile_size = 32;
            options.compression = comp;
            options.cog = cog;
            options.overview_levels = cog ? 1 : 0;
            const std::string path = temp_path("comp.tif");
            write_geotiff(path, fraster, options);
            EXPECT_EQ(mean_abs_diff_f(read_geotiff_float(path).data, fraster.data), 0.0);
            write_geotiff(path, rgb, options);
            EXPECT_EQ(read_geotiff_u8(path).data, rgb.data);
            std::remove(path.c_str());
        }
        for (const GeoRaster<std::uint8_t>* image : {&rgb, &grey}) {
            GeoTiffOptions options;
            options.tile_size = 32;
            options.compression = GeoTiffCompression::Jpeg;
            options.jpeg_quality = 95;
            options.cog = cog;
            options.overview_levels = cog ? 1 : 0;
            const std::string path = temp_path("jpeg.tif");
            write_geotiff(path, *image, options);
            const GeoRaster<std::uint8_t> back = read_geotiff_u8(path);
            ASSERT_EQ(back.data.size(), image->data.size());
            EXPECT_GE(psnr_u8(back.data, image->data), 40.0) << "cog=" << cog;
            std::remove(path.c_str());
        }
    }
}

TEST(GeoTiffCog, RejectsInvalidCombinations) {
    const std::string path = temp_path("bad.tif");
    GeoTiffOptions jpeg;
    jpeg.compression = GeoTiffCompression::Jpeg;
    EXPECT_THROW(write_geotiff(path, make_float(32, 32), jpeg), ValueError);
    EXPECT_THROW(write_geotiff(path, make_rgb(32, 32, 4), jpeg), ValueError);
    GeoTiffOptions stripped;
    stripped.tiled = false;
    stripped.cog = true;
    EXPECT_THROW(write_geotiff(path, make_float(32, 32), stripped), ValueError);
    GeoTiffOptions deep;
    deep.tile_size = 16;
    deep.overview_levels = 9;
    EXPECT_THROW(write_geotiff(path, make_float(40, 40), deep), ValueError);
    EXPECT_THROW(parse_geotiff_compression("zstd"), ValueError);
    EXPECT_EQ(parse_geotiff_compression("LZW"), GeoTiffCompression::Lzw);
    EXPECT_EQ(parse_geotiff_compression(""), GeoTiffCompression::Default);
    std::remove(path.c_str());
}

TEST(GeoTiffCog, VerticalKeyRoundTrip) {
    GeoTiffOptions options;
    options.epsg = 32632;
    options.vertical_epsg = 5703;
    const std::string path = temp_path("vert.tif");
    write_geotiff(path, make_float(32, 32), options);
    const GeoTiffInfo info = read_geotiff_info(path);
    EXPECT_EQ(info.epsg, 32632);
    EXPECT_EQ(info.vertical_epsg, 5703);
    std::remove(path.c_str());
}

/// Runs the external COG validator when the environment names one (for example
/// ALPHASHAPE_COG_VALIDATOR="validate_cloud_optimized_geotiff.py"); skipped
/// otherwise because GDAL is not a build dependency.
TEST(GeoTiffCog, ValidatesWithGdalinfo) {
    const char* validator = std::getenv("ALPHASHAPE_COG_VALIDATOR");
    if (validator == nullptr || validator[0] == '\0') {
        GTEST_SKIP() << "ALPHASHAPE_COG_VALIDATOR not set";
    }
    GeoTiffOptions options;
    options.epsg = 32632;
    options.tile_size = 256;
    options.cog = true;
    options.overview_levels = -1;
    const std::string path = temp_path("validate.tif");
    write_geotiff(path, make_float(1000, 800), options);
    const std::string command = std::string(validator) + " \"" + path + "\"";
    EXPECT_EQ(std::system(command.c_str()), 0);
    std::remove(path.c_str());
}

}  // namespace
}  // namespace alphashape
