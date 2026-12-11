// On-disk depth-map store, the reader adapter over both storages, and the
// one-pass downscaled image decode. Covers tile round-trip (depth, normals,
// confidence, edge tiles), corruption, band bounds, point queries, adapter
// equivalence, project round-trip of a hand-built store, byte-stability of the
// in-memory path, and downscale equivalence with the two-step path.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "base/platform/memory.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/stereo/depth_map_reader.hpp"
#include "common/core/chunk.hpp"
#include "common/core/depth_map_store.hpp"
#include "common/core/document.hpp"
#include "common/io/project_io.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "image/io/write_formats.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

class DepthStoreTest : public ::testing::Test {
protected:
    void SetUp() override {
        const fs::path base =
            fs::temp_directory_path() /
            ("alphashape_depthstore_" + std::to_string(platform::process_id()) + "_" +
             std::to_string(::testing::UnitTest::GetInstance()->random_seed()) + "_" +
             std::to_string(counter_++));
        dir_ = base;
        std::error_code ec;
        fs::remove_all(dir_, ec);
        fs::create_directories(dir_, ec);
        ASSERT_FALSE(ec) << ec.message();
    }
    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }

    fs::path path(const std::string& name) const { return dir_ / name; }

    static int counter_;
    fs::path dir_;
};

int DepthStoreTest::counter_ = 0;

std::uint64_t current_rss() { return platform::current_resident_set_bytes(); }

std::vector<std::uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> raw{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    std::vector<std::uint8_t> out(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        out[i] = static_cast<std::uint8_t>(raw[i]);
    }
    return out;
}

/// A tiny deterministic generator so the test data is identical on every
/// platform (the standard distributions are not portable across libc++ and
/// libstdc++). A 32-bit LCG plus a float in [-5, 5] and an int in [0, 255].
class TestRng {
public:
    explicit TestRng(std::uint32_t seed) : state_(seed == 0 ? 1U : seed) {}
    std::uint32_t next() {
        state_ = state_ * 1664525U + 1013904223U;
        return state_;
    }
    float uniform_float() {
        const std::uint32_t bits = next() >> 8U;  // 24 bits
        return static_cast<float>(bits) / static_cast<float>(1U << 24U) * 10.0F - 5.0F;
    }
    int uniform_byte() { return static_cast<int>((next() >> 16U) & 0xFFU); }

private:
    std::uint32_t state_;
};

/// A deterministic tile of the given geometry, with normals and confidence.
DepthTile make_tile(int w, int h, int seed, bool normals, bool confidence) {
    DepthTile tile;
    tile.width = w;
    tile.height = h;
    const std::size_t pixels = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    tile.depth.resize(pixels);
    if (normals) {
        tile.normals.resize(pixels * 3U);
    }
    if (confidence) {
        tile.confidence.resize(pixels);
    }
    TestRng rng(static_cast<std::uint32_t>(seed) + 1U);
    for (std::size_t i = 0; i < pixels; ++i) {
        tile.depth[i] = rng.uniform_float();
        if (normals) {
            tile.normals[i * 3U + 0U] = rng.uniform_float();
            tile.normals[i * 3U + 1U] = rng.uniform_float();
            tile.normals[i * 3U + 2U] = rng.uniform_float();
        }
        if (confidence) {
            tile.confidence[i] = rng.uniform_float();
        }
    }
    return tile;
}

DepthMapInfo make_info(std::int32_t camera_id, int w, int h, bool normals, bool confidence) {
    DepthMapInfo info;
    info.camera_id = camera_id;
    info.width = w;
    info.height = h;
    info.downscale = 2;
    info.tile_size = 512;
    info.tile_cols = (w + info.tile_size - 1) / info.tile_size;
    info.tile_rows = (h + info.tile_size - 1) / info.tile_size;
    info.has_normals = normals;
    info.has_confidence = confidence;
    info.revision = 1;
    return info;
}

/// Build a store with one camera whose map is 600x520 (so it has edge tiles in
/// both directions) and write every tile.
DepthMapStore build_store(const fs::path& root, std::int32_t camera_id, int w, int h,
                          bool normals, bool confidence) {
    const DepthMapInfo info = make_info(camera_id, w, h, normals, confidence);
    DepthMapStore store = DepthMapStore::create(root, {info});
    for (int ty = 0; ty < info.tile_rows; ++ty) {
        for (int tx = 0; tx < info.tile_cols; ++tx) {
            const int tw = std::min(info.tile_size, w - tx * info.tile_size);
            const int th = std::min(info.tile_size, h - ty * info.tile_size);
            store.write_tile(camera_id, tx, ty,
                             make_tile(tw, th, tx * 1000 + ty, normals, confidence));
        }
    }
    return store;
}

// ---------------------------------------------------------------------------
// Store round-trip
// ---------------------------------------------------------------------------

TEST_F(DepthStoreTest, RoundTrip) {
    const int w = 600;
    const int h = 520;
    DepthMapStore store = build_store(path("store"), 7, w, h, true, true);
    ASSERT_EQ(store.maps().size(), 1U);
    const DepthMapInfo* info = store.info(7);
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->tile_cols, 2);
    EXPECT_EQ(info->tile_rows, 2);

    // Re-open from disk and compare every tile exactly.
    DepthMapStore reopened = DepthMapStore::open(path("store"));
    ASSERT_EQ(reopened.maps().size(), 1U);
    for (int ty = 0; ty < info->tile_rows; ++ty) {
        for (int tx = 0; tx < info->tile_cols; ++tx) {
            const int tw = std::min(info->tile_size, w - tx * info->tile_size);
            const int th = std::min(info->tile_size, h - ty * info->tile_size);
            const DepthTile expected = make_tile(tw, th, tx * 1000 + ty, true, true);
            DepthTile got;
            ASSERT_TRUE(reopened.read_tile(7, tx, ty, got));
            EXPECT_EQ(got.width, tw);
            EXPECT_EQ(got.height, th);
            ASSERT_EQ(got.depth.size(), expected.depth.size());
            ASSERT_EQ(got.normals.size(), expected.normals.size());
            ASSERT_EQ(got.confidence.size(), expected.confidence.size());
            for (std::size_t i = 0; i < expected.depth.size(); ++i) {
                EXPECT_EQ(got.depth[i], expected.depth[i]) << "depth " << i;
            }
            for (std::size_t i = 0; i < expected.normals.size(); ++i) {
                EXPECT_EQ(got.normals[i], expected.normals[i]) << "normal " << i;
            }
            for (std::size_t i = 0; i < expected.confidence.size(); ++i) {
                EXPECT_EQ(got.confidence[i], expected.confidence[i]) << "conf " << i;
            }
        }
    }
}

TEST_F(DepthStoreTest, AbsentTileReadsFalse) {
    const DepthMapInfo info = make_info(3, 600, 520, false, false);
    DepthMapStore store = DepthMapStore::create(path("store"), {info});
    DepthTile tile;
    EXPECT_FALSE(store.read_tile(3, 0, 0, tile));
    EXPECT_FLOAT_EQ(store.depth_at(3, 10, 10), -1.0F);
}

// ---------------------------------------------------------------------------
// Corruption
// ---------------------------------------------------------------------------

TEST_F(DepthStoreTest, CorruptTileThrows) {
    DepthMapStore store = build_store(path("store"), 1, 600, 520, false, false);
    const fs::path tile = path("store") / "1" / "0_0.dmt";
    ASSERT_TRUE(fs::exists(tile));
    // Truncate the file to a few bytes: the header check must reject it.
    {
        std::ofstream f(tile, std::ios::binary | std::ios::trunc);
        f.write("DM", 2);
    }
    DepthTile out;
    EXPECT_THROW(store.read_tile(1, 0, 0, out), ProjectIOError);

    // A bad magic is also rejected.
    {
        std::ofstream f(tile, std::ios::binary | std::ios::trunc);
        const char junk[32] = {'X', 'X', 'X', 'X'};
        f.write(junk, sizeof(junk));
    }
    EXPECT_THROW(store.read_tile(1, 0, 0, out), ProjectIOError);
}

// ---------------------------------------------------------------------------
// Band bounds
// ---------------------------------------------------------------------------

TEST_F(DepthStoreTest, ForEachBandBounded) {
    const int w = 600;
    const int h = 520;
    DepthMapStore store = build_store(path("store"), 2, w, h, false, false);
    const DepthMapInfo* info = store.info(2);
    ASSERT_NE(info, nullptr);

    int max_resident = 0;
    store.set_band_resident_hook([&](int resident) {
        max_resident = std::max(max_resident, resident);
    });
    int bands = 0;
    store.foreach_band(2, 1, [&](int ty, const std::vector<DepthTile>& row) {
        ++bands;
        EXPECT_EQ(static_cast<int>(row.size()), info->tile_cols);
        for (int tx = 0; tx < info->tile_cols; ++tx) {
            const int expected_w = std::min(info->tile_size, w - tx * info->tile_size);
            EXPECT_EQ(row[static_cast<std::size_t>(tx)].width, expected_w);
        }
        (void)ty;
    });
    EXPECT_EQ(bands, info->tile_rows);
    // A band of one tile-row holds at most tile_cols tiles.
    EXPECT_LE(max_resident, info->tile_cols);
}

// ---------------------------------------------------------------------------
// Point query
// ---------------------------------------------------------------------------

TEST_F(DepthStoreTest, DepthAtMatchesTiles) {
    const int w = 600;
    const int h = 520;
    DepthMapStore store = build_store(path("store"), 4, w, h, false, false);
    const DepthMapInfo* info = store.info(4);
    ASSERT_NE(info, nullptr);
    // Compare depth_at against the tile contents for a spread of pixels.
    for (int y = 0; y < h; y += 37) {
        for (int x = 0; x < w; x += 41) {
            const int tx = x / info->tile_size;
            const int ty = y / info->tile_size;
            const int tw = std::min(info->tile_size, w - tx * info->tile_size);
            const int th = std::min(info->tile_size, h - ty * info->tile_size);
            const DepthTile tile = make_tile(tw, th, tx * 1000 + ty, false, false);
            const int lx = x - tx * info->tile_size;
            const int ly = y - ty * info->tile_size;
            const float expected =
                tile.depth[static_cast<std::size_t>(ly) * static_cast<std::size_t>(tw) +
                           static_cast<std::size_t>(lx)];
            EXPECT_FLOAT_EQ(store.depth_at(4, x, y), expected) << "at " << x << "," << y;
        }
    }
    // Out of range reads the sentinel.
    EXPECT_FLOAT_EQ(store.depth_at(4, -1, 0), -1.0F);
    EXPECT_FLOAT_EQ(store.depth_at(4, w, 0), -1.0F);
}

// ---------------------------------------------------------------------------
// Reader adapter equivalence
// ---------------------------------------------------------------------------

TEST_F(DepthStoreTest, AdapterEquivalence) {
    const int w = 600;
    const int h = 520;
    DepthMapStore store = build_store(path("store"), 5, w, h, true, true);

    // Build the same maps in memory.
    std::vector<DepthMap> maps;
    DepthMap map;
    map.camera_id = 5;
    map.width = w;
    map.height = h;
    map.downscale = 2;
    map.depths.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
    map.normals.resize(map.depths.size() * 3U);
    map.confidence.resize(map.depths.size());
    const DepthMapInfo* info = store.info(5);
    for (int ty = 0; ty < info->tile_rows; ++ty) {
        for (int tx = 0; tx < info->tile_cols; ++tx) {
            const int tw = std::min(info->tile_size, w - tx * info->tile_size);
            const int th = std::min(info->tile_size, h - ty * info->tile_size);
            const DepthTile tile = make_tile(tw, th, tx * 1000 + ty, true, true);
            for (int ly = 0; ly < th; ++ly) {
                for (int lx = 0; lx < tw; ++lx) {
                    const int gx = tx * info->tile_size + lx;
                    const int gy = ty * info->tile_size + ly;
                    const std::size_t dst =
                        static_cast<std::size_t>(gy) * static_cast<std::size_t>(w) +
                        static_cast<std::size_t>(gx);
                    const std::size_t src =
                        static_cast<std::size_t>(ly) * static_cast<std::size_t>(tw) +
                        static_cast<std::size_t>(lx);
                    map.depths[dst] = tile.depth[src];
                    map.normals[dst * 3U + 0U] = tile.normals[src * 3U + 0U];
                    map.normals[dst * 3U + 1U] = tile.normals[src * 3U + 1U];
                    map.normals[dst * 3U + 2U] = tile.normals[src * 3U + 2U];
                    map.confidence[dst] = tile.confidence[src];
                }
            }
        }
    }
    maps.push_back(std::move(map));

    const std::unique_ptr<DepthMapReader> mem = DepthMapReader::for_maps(maps);
    const std::unique_ptr<DepthMapReader> disk = DepthMapReader::for_store(store);
    ASSERT_EQ(mem->maps().size(), disk->maps().size());

    // Bands over the whole map must be identical.
    for (int row0 = 0; row0 < h; row0 += 100) {
        const DepthTile a = mem->read_band(5, row0, 100);
        const DepthTile b = disk->read_band(5, row0, 100);
        ASSERT_EQ(a.width, b.width);
        ASSERT_EQ(a.height, b.height);
        ASSERT_EQ(a.depth.size(), b.depth.size());
        for (std::size_t i = 0; i < a.depth.size(); ++i) {
            EXPECT_EQ(a.depth[i], b.depth[i]) << "band " << row0 << " depth " << i;
        }
        ASSERT_EQ(a.normals.size(), b.normals.size());
        for (std::size_t i = 0; i < a.normals.size(); ++i) {
            EXPECT_EQ(a.normals[i], b.normals[i]) << "band " << row0 << " normal " << i;
        }
        ASSERT_EQ(a.confidence.size(), b.confidence.size());
        for (std::size_t i = 0; i < a.confidence.size(); ++i) {
            EXPECT_EQ(a.confidence[i], b.confidence[i]) << "band " << row0 << " conf " << i;
        }
    }
    // Point queries agree.
    for (int y = 0; y < h; y += 29) {
        for (int x = 0; x < w; x += 31) {
            EXPECT_FLOAT_EQ(mem->depth_at(5, x, y), disk->depth_at(5, x, y))
                << "at " << x << "," << y;
        }
    }
}

// ---------------------------------------------------------------------------
// Project round-trip of a hand-built store
// ---------------------------------------------------------------------------

TEST_F(DepthStoreTest, ProjectRoundTrip) {
    Document document;
    Workspace& workspace = document.workspace();
    Chunk& chunk = workspace.add_chunk("store chunk");
    document.set_active_chunk_id(chunk.id());

    Camera camera;
    camera.id = 0;
    camera.sensor_id = 0;
    camera.label = "cam0";
    chunk.cameras().push_back(camera);

    DepthMapStore store = build_store(path("store"), 0, 600, 520, true, true);
    chunk.set_depth_map_store(std::make_shared<const DepthMapStore>(std::move(store)));

    const std::string psx = path("store.psx").string();
    ProjectIO::save(document, psx);
    std::shared_ptr<Document> loaded = ProjectIO::load(psx);
    ASSERT_NE(loaded, nullptr);
    ASSERT_EQ(loaded->workspace().chunks().size(), 1U);
    const Chunk& got = *loaded->workspace().chunks().front();
    ASSERT_NE(got.depth_map_store(), nullptr);
    ASSERT_EQ(got.depth_map_store()->maps().size(), 1U);
    const DepthMapInfo* info = got.depth_map_store()->info(0);
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->width, 600);
    EXPECT_EQ(info->height, 520);
    EXPECT_TRUE(info->has_normals);
    EXPECT_TRUE(info->has_confidence);

    // The reloaded store's tiles match the originals.
    const DepthTile expected = make_tile(512, 512, 0, true, true);
    DepthTile tile;
    ASSERT_TRUE(got.depth_map_store()->read_tile(0, 0, 0, tile));
    ASSERT_EQ(tile.depth.size(), expected.depth.size());
    for (std::size_t i = 0; i < expected.depth.size(); ++i) {
        EXPECT_EQ(tile.depth[i], expected.depth[i]) << "depth " << i;
    }
}

// ---------------------------------------------------------------------------
// The in-memory path stays byte-identical
// ---------------------------------------------------------------------------

TEST_F(DepthStoreTest, OldProjectUnchanged) {
    Document document;
    Workspace& workspace = document.workspace();
    Chunk& chunk = workspace.add_chunk("mem chunk");
    document.set_active_chunk_id(chunk.id());

    Camera camera;
    camera.id = 0;
    camera.sensor_id = 0;
    camera.label = "cam0";
    chunk.cameras().push_back(camera);

    DepthMap map;
    map.camera_id = 0;
    map.width = 8;
    map.height = 6;
    map.downscale = 1;
    map.depths.assign(48, 1.5F);
    map.normals.assign(48 * 3U, 0.0F);
    map.confidence.assign(48, 0.9F);
    chunk.depth_maps().push_back(map);

    const std::string first = path("a.psx").string();
    const std::string second = path("b.psx").string();
    ProjectIO::save(document, first);
    ProjectIO::save(document, second);

    // The .psx manifest embeds the project's own filename, so compare the
    // project.zip payloads, which are what the format guarantees byte-stable.
    const std::vector<std::uint8_t> a = read_file(path("a.files/project.zip").string());
    const std::vector<std::uint8_t> b = read_file(path("b.files/project.zip").string());
    EXPECT_FALSE(a.empty());
    EXPECT_EQ(a, b);

    // A load/save round-trip of the in-memory path is also byte-identical.
    std::shared_ptr<Document> loaded = ProjectIO::load(first);
    const std::string third = path("c.psx").string();
    ProjectIO::save(*loaded, third);
    EXPECT_EQ(a, read_file(path("c.files/project.zip").string()));
}

// ---------------------------------------------------------------------------
// Downscaled decode matches the two-step path
// ---------------------------------------------------------------------------

namespace {

Image make_test_image(int w, int h, int channels, int seed) {
    Image image(w, h, channels);
    TestRng rng(static_cast<std::uint32_t>(seed) + 1U);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int c = 0; c < channels; ++c) {
                image.at(x, y, c) = static_cast<std::uint8_t>(rng.uniform_byte());
            }
        }
    }
    return image;
}

void expect_images_equal(const Image& a, const Image& b) {
    ASSERT_EQ(a.width(), b.width());
    ASSERT_EQ(a.height(), b.height());
    ASSERT_EQ(a.channels(), b.channels());
    for (int y = 0; y < a.height(); ++y) {
        for (int x = 0; x < a.width(); ++x) {
            for (int c = 0; c < a.channels(); ++c) {
                ASSERT_EQ(a.at(x, y, c), b.at(x, y, c)) << "at " << x << "," << y << " c" << c;
            }
        }
    }
}

/// Reference box downsample for any factor >= 1: floor geometry, mean rounded
/// half away from zero. This is the arithmetic read_image_downscaled must
/// reproduce, and it matches downsample_box(Image) for power-of-two factors.
Image reference_box_downsample(const Image& src, int factor) {
    const int out_w = src.width() / factor;
    const int out_h = src.height() / factor;
    Image out(out_w, out_h, src.channels());
    const double inv = 1.0 / (static_cast<double>(factor) * static_cast<double>(factor));
    for (int oy = 0; oy < out_h; ++oy) {
        for (int ox = 0; ox < out_w; ++ox) {
            for (int c = 0; c < src.channels(); ++c) {
                double sum = 0.0;
                for (int dy = 0; dy < factor; ++dy) {
                    for (int dx = 0; dx < factor; ++dx) {
                        sum += static_cast<double>(src.at(ox * factor + dx, oy * factor + dy, c));
                    }
                }
                out.at(ox, oy, c) = static_cast<std::uint8_t>(std::lround(sum * inv));
            }
        }
    }
    return out;
}

}  // namespace

TEST_F(DepthStoreTest, DownscaleMatchesTwoStep) {
    // Geometry chosen so the trailing strip is dropped (floor geometry).
    const int w = 37;
    const int h = 29;
    const Image grey = make_test_image(w, h, 1, 11);
    const Image rgb = make_test_image(w, h, 3, 12);

    const std::string png_grey = path("grey.png").string();
    const std::string png_rgb = path("rgb.png").string();
    write_png(png_grey, grey);
    write_png(png_rgb, rgb);

    const std::string tif_grey = path("grey.tif").string();
    const std::string tif_rgb = path("rgb.tif").string();
    write_image_file(tif_grey, grey, nullptr, OutputFormat::Tiff, WriteOptions{});
    write_image_file(tif_rgb, rgb, nullptr, OutputFormat::Tiff, WriteOptions{});

    const std::string jpg_grey = path("grey.jpg").string();
    const std::string jpg_rgb = path("rgb.jpg").string();
    write_image_file(jpg_grey, grey, nullptr, OutputFormat::Jpeg, WriteOptions{});
    write_image_file(jpg_rgb, rgb, nullptr, OutputFormat::Jpeg, WriteOptions{});

    for (const int factor : {1, 2, 3, 4}) {
        // PNG grey and RGB.
        expect_images_equal(read_image_downscaled(png_grey, factor),
                            reference_box_downsample(read_image(png_grey), factor));
        expect_images_equal(read_image_downscaled(png_rgb, factor),
                            reference_box_downsample(read_image(png_rgb), factor));
        // TIFF grey and RGB.
        expect_images_equal(read_image_downscaled(tif_grey, factor),
                            reference_box_downsample(read_image(tif_grey), factor));
        expect_images_equal(read_image_downscaled(tif_rgb, factor),
                            reference_box_downsample(read_image(tif_rgb), factor));
        // JPEG grey and RGB (lossy, but both paths decode the same file).
        expect_images_equal(read_image_downscaled(jpg_grey, factor),
                            reference_box_downsample(read_image(jpg_grey), factor));
        expect_images_equal(read_image_downscaled(jpg_rgb, factor),
                            reference_box_downsample(read_image(jpg_rgb), factor));
    }
}

TEST_F(DepthStoreTest, DownscalePeakBounded) {
    // A 6000x4000 PNG at factor 4. The streaming path holds about `factor` rows
    // of the source, not the whole 24 MB frame; the RSS growth during the call
    // must stay well under 40 MiB.
    const int w = 6000;
    const int h = 4000;
    Image big(w, h, 1);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            big.at(x, y) = static_cast<std::uint8_t>((x * 7 + y * 13) % 256);
        }
    }
    const std::string png = path("big.png").string();
    write_png(png, big);
    big = Image();  // release the source frame before measuring

    const std::uint64_t before = current_rss();
    if (before == 0) {
        GTEST_SKIP() << "RSS is not readable on this platform";
    }
    const Image out = read_image_downscaled(png, 4);
    const std::uint64_t after = current_rss();
    ASSERT_EQ(out.width(), w / 4);
    ASSERT_EQ(out.height(), h / 4);
    const std::uint64_t growth = after > before ? after - before : 0;
    std::cout << "[downscale-rss] growth=" << growth << " bytes" << std::endl;
    EXPECT_LE(growth, 40ULL * 1024ULL * 1024ULL)
        << "RSS grew by " << growth << " bytes during the downscaled decode";
}

}  // namespace
}  // namespace alphashape
