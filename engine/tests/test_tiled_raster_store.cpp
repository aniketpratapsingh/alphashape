// Tiled on-disk raster store: codec round-trip, edge tiles, iteration order,
// nodata-aware sampling, overviews, manifest, corruption and memory bounds.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "model/raster/geo_raster.hpp"
#include "model/raster/tile_codec.hpp"
#include "model/raster/tiled_raster_store.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

class TiledRasterTest : public ::testing::Test {
protected:
    void SetUp() override {
        const fs::path base =
            fs::temp_directory_path() /
            ("alphashape_tiled_" + std::to_string(platform::process_id()) + "_" +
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

int TiledRasterTest::counter_ = 0;

RasterGrid make_grid(int w, int h) {
    RasterGrid g;
    g.width = w;
    g.height = h;
    g.origin_x = 100.0;
    g.origin_y = 200.0;
    g.pixel_size_x = 0.5;
    g.pixel_size_y = 0.5;
    return g;
}

/// A gate that counts the bytes currently held and the peak.
class CountingGate : public TileMemoryGate {
public:
    std::shared_ptr<void> acquire(std::uint64_t bytes) override {
        held_ += bytes;
        peak_ = std::max(peak_, held_);
        return std::shared_ptr<void>(reinterpret_cast<void*>(1),
                                     [this, bytes](void*) { held_ -= bytes; });
    }
    std::uint64_t held() const { return held_; }
    std::uint64_t peak() const { return peak_; }

private:
    std::uint64_t held_ = 0;
    std::uint64_t peak_ = 0;
};

TEST_F(TiledRasterTest, RoundTripTile) {
    TiledRasterOptions<float> opt;
    opt.tile_size = 512;
    opt.grid = make_grid(512, 512);
    opt.root = path("rt");
    auto store = TiledRasterStore<float>::create(opt);

    std::vector<float> tile(512 * 512);
    std::mt19937 rng(1234);
    for (float& v : tile) {
        // A portable draw: the low 24 bits scaled into [-1000, 1000].
        const std::uint32_t bits = rng() & 0xFFFFFFU;
        v = static_cast<float>(static_cast<double>(bits) / 16777215.0 * 2000.0 - 1000.0);
    }
    store.write_tile(0, 0, tile.data());

    std::vector<float> back(tile.size(), 0.0F);
    ASSERT_TRUE(store.read_tile(0, 0, back.data()));
    EXPECT_EQ(tile, back);
}

TEST_F(TiledRasterTest, PartialEdgeTiles) {
    TiledRasterOptions<float> opt;
    opt.tile_size = 256;
    opt.grid = make_grid(1000, 700);
    opt.root = path("edge");
    auto store = TiledRasterStore<float>::create(opt);

    EXPECT_EQ(store.tile_cols(), 4);
    EXPECT_EQ(store.tile_rows(), 3);
    EXPECT_EQ(store.tile_width(0), 256);
    EXPECT_EQ(store.tile_width(3), 1000 - 3 * 256);
    EXPECT_EQ(store.tile_height(2), 700 - 2 * 256);

    const int w = store.tile_width(3);
    const int h = store.tile_height(2);
    std::vector<float> tile(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
    for (std::size_t i = 0; i < tile.size(); ++i) {
        tile[i] = static_cast<float>(i);
    }
    store.write_tile(3, 2, tile.data());
    std::vector<float> back(tile.size(), 0.0F);
    ASSERT_TRUE(store.read_tile(3, 2, back.data()));
    EXPECT_EQ(tile, back);
}

TEST_F(TiledRasterTest, ForEachOrder) {
    TiledRasterOptions<float> opt;
    opt.tile_size = 64;
    opt.grid = make_grid(200, 150);
    opt.root = path("order");
    auto store = TiledRasterStore<float>::create(opt);

    std::vector<std::pair<int, int>> seen;
    store.foreach_tile(2, [&](int tx, int ty, const float*, int, int) {
        seen.emplace_back(tx, ty);
    });

    const int cols = store.tile_cols();
    const int rows = store.tile_rows();
    ASSERT_EQ(static_cast<int>(seen.size()), cols * rows);
    int i = 0;
    for (int ty = 0; ty < rows; ++ty) {
        for (int tx = 0; tx < cols; ++tx) {
            EXPECT_EQ(seen[static_cast<std::size_t>(i)].first, tx);
            EXPECT_EQ(seen[static_cast<std::size_t>(i)].second, ty);
            ++i;
        }
    }
}

TEST_F(TiledRasterTest, SampleBilinear) {
    TiledRasterOptions<float> opt;
    opt.tile_size = 64;
    opt.grid = make_grid(128, 128);
    opt.root = path("sample");
    auto store = TiledRasterStore<float>::create(opt);

    // A ramp: value = col + 2*row, written tile by tile.
    for (int ty = 0; ty < store.tile_rows(); ++ty) {
        for (int tx = 0; tx < store.tile_cols(); ++tx) {
            const int w = store.tile_width(tx);
            const int h = store.tile_height(ty);
            std::vector<float> tile(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
            for (int r = 0; r < h; ++r) {
                for (int c = 0; c < w; ++c) {
                    const int gc = tx * 64 + c;
                    const int gr = ty * 64 + r;
                    tile[static_cast<std::size_t>(r) * static_cast<std::size_t>(w) +
                         static_cast<std::size_t>(c)] =
                        static_cast<float>(gc) + 2.0F * static_cast<float>(gr);
                }
            }
            store.write_tile(tx, ty, tile.data());
        }
    }

    const float nodata = std::numeric_limits<float>::quiet_NaN();
    // Exact at pixel centres.
    for (int r = 0; r < 128; r += 17) {
        for (int c = 0; c < 128; c += 19) {
            const Eigen::Vector2d p = store.grid().pixel_center(c, r);
            const float got = store.sample(p.x(), p.y(), nodata);
            const float want = static_cast<float>(c) + 2.0F * static_cast<float>(r);
            EXPECT_NEAR(got, want, 1e-3F);
        }
    }
    // Between centres: bilinear reproduces a linear ramp exactly, so the value
    // at a continuous pixel position (u, v) is u + 2v, where u = col_f - 0.5.
    // Stay off the first row/column: there the four-neighbour stencil reaches
    // outside the grid and the nodata renormalisation is no longer linear.
    for (int r = 2; r < 120; r += 13) {
        for (int c = 2; c < 120; c += 11) {
            const double fx = 0.3;
            const double fy = 0.6;
            const double x = store.grid().origin_x + (static_cast<double>(c) + fx) * 0.5;
            const double y = store.grid().origin_y - (static_cast<double>(r) + fy) * 0.5;
            const float got = store.sample(x, y, nodata);
            const Eigen::Vector2d pf = store.grid().to_pixel(x, y);
            const double want = (pf.x() - 0.5) + 2.0 * (pf.y() - 0.5);
            EXPECT_LE(std::abs(static_cast<double>(got) - want),
                      0.005 * std::abs(want) + 1e-3);
        }
    }
}

TEST_F(TiledRasterTest, SampleNodataAware) {
    TiledRasterOptions<float> opt;
    opt.tile_size = 16;
    opt.grid = make_grid(16, 16);
    opt.root = path("nodata");
    auto store = TiledRasterStore<float>::create(opt);

    const float nodata = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> tile(16 * 16, 10.0F);
    // Make the pixel at (5,5) nodata.
    tile[5 * 16 + 5] = nodata;
    store.write_tile(0, 0, tile.data());

    // A point between (5,5) and its neighbours: the four-neighbour stencil
    // includes the nodata pixel, so the result is the weighted mean of the
    // three valid ones, all 10, so 10.
    const double x = store.grid().origin_x + 6.0 * 0.5;
    const double y = store.grid().origin_y - 6.0 * 0.5;
    const float got = store.sample(x, y, nodata);
    EXPECT_FALSE(std::isnan(got));
    EXPECT_NEAR(got, 10.0F, 1e-4F);

    // A point exactly on the nodata pixel centre returns nodata.
    const Eigen::Vector2d p = store.grid().pixel_center(5, 5);
    EXPECT_TRUE(std::isnan(store.sample(p.x(), p.y(), nodata)));

    // Outside the grid returns nodata.
    EXPECT_TRUE(std::isnan(store.sample(-1e6, -1e6, nodata)));
}

TEST_F(TiledRasterTest, OverviewsHalve) {
    TiledRasterOptions<float> opt;
    opt.tile_size = 32;
    opt.grid = make_grid(64, 64);
    opt.root = path("ovr");
    auto store = TiledRasterStore<float>::create(opt);

    for (int ty = 0; ty < store.tile_rows(); ++ty) {
        for (int tx = 0; tx < store.tile_cols(); ++tx) {
            const int w = store.tile_width(tx);
            const int h = store.tile_height(ty);
            std::vector<float> tile(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
            for (int r = 0; r < h; ++r) {
                for (int c = 0; c < w; ++c) {
                    const int gc = tx * 32 + c;
                    const int gr = ty * 32 + r;
                    tile[static_cast<std::size_t>(r) * static_cast<std::size_t>(w) +
                         static_cast<std::size_t>(c)] =
                        static_cast<float>(gc) + static_cast<float>(gr);
                }
            }
            store.write_tile(tx, ty, tile.data());
        }
    }

    store.build_overviews(1);
    EXPECT_EQ(store.level_count(), 2);

    // Reopen and check the overview is the 2x2 box mean of the base.
    auto reopened = TiledRasterStore<float>::open(path("ovr"));
    EXPECT_EQ(reopened.level_count(), 2);

    // Sample the overview through a fresh store that only exposes level 0 is not
    // possible; instead read the overview tile file directly via the codec.
    const fs::path ovr_tile = path("ovr") / "L1" / "0" / "0.binz";
    std::ifstream f(ovr_tile, std::ios::binary);
    ASSERT_TRUE(f.good());
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(n));
    f.read(reinterpret_cast<char*>(bytes.data()), n);
    ASSERT_TRUE(f.good());
    std::vector<std::uint8_t> samples;
    const TileHeader header = decode_tile(bytes.data(), bytes.size(), samples);
    EXPECT_EQ(header.level, 1);
    EXPECT_EQ(header.width, 32);
    EXPECT_EQ(header.height, 32);
    std::vector<float> values(samples.size() / sizeof(float));
    std::memcpy(values.data(), samples.data(), samples.size());
    // Overview pixel (0,0) = mean of base (0,0),(1,0),(0,1),(1,1) = 1.0.
    EXPECT_NEAR(values[0], 1.0F, 1e-6F);
    // Overview pixel (1,0) = mean of base cols 2,3 rows 0,1 = 3.0.
    EXPECT_NEAR(values[1], 3.0F, 1e-6F);
}

TEST_F(TiledRasterTest, ManifestRoundTrip) {
    TiledRasterOptions<float> opt;
    opt.tile_size = 64;
    opt.channels = 1;
    opt.grid = make_grid(300, 200);
    opt.root = path("manifest");
    opt.source = "unit test \"quoted\"";
    auto store = TiledRasterStore<float>::create(opt);

    auto reopened = TiledRasterStore<float>::open(path("manifest"));
    EXPECT_EQ(reopened.grid(), store.grid());
    EXPECT_EQ(reopened.tile_size(), 64);
    EXPECT_EQ(reopened.channels(), 1);
    EXPECT_EQ(reopened.tile_cols(), store.tile_cols());
    EXPECT_EQ(reopened.tile_rows(), store.tile_rows());
    EXPECT_EQ(reopened.level_count(), 1);
}

TEST_F(TiledRasterTest, CorruptTileThrows) {
    TiledRasterOptions<float> opt;
    opt.tile_size = 32;
    opt.grid = make_grid(32, 32);
    opt.root = path("corrupt");
    auto store = TiledRasterStore<float>::create(opt);

    std::vector<float> tile(32 * 32, 1.0F);
    store.write_tile(0, 0, tile.data());

    // Truncate the tile file to half its length.
    const fs::path p = path("corrupt") / "L0" / "0" / "0.binz";
    const auto size = fs::file_size(p);
    fs::resize_file(p, size / 2);

    std::vector<float> back(32 * 32, 0.0F);
    EXPECT_THROW(store.read_tile(0, 0, back.data()), ProjectIOError);
}

TEST_F(TiledRasterTest, U8FourChannels) {
    TiledRasterOptions<std::uint8_t> opt;
    opt.tile_size = 32;
    opt.channels = 4;
    opt.grid = make_grid(64, 64);
    opt.root = path("u8");
    auto store = TiledRasterStore<std::uint8_t>::create(opt);

    const int w = store.tile_width(0);
    const int h = store.tile_height(0);
    std::vector<std::uint8_t> tile(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4);
    for (std::size_t i = 0; i < tile.size(); ++i) {
        tile[i] = static_cast<std::uint8_t>(i & 0xFFU);
    }
    store.write_tile(0, 0, tile.data());
    std::vector<std::uint8_t> back(tile.size(), 0);
    ASSERT_TRUE(store.read_tile(0, 0, back.data()));
    EXPECT_EQ(tile, back);

    // Reopening as float must fail: dtype mismatch.
    EXPECT_THROW(TiledRasterStore<float>::open(path("u8")), ProjectIOError);
}

TEST_F(TiledRasterTest, MemoryBoundedIteration) {
    TiledRasterOptions<float> opt;
    opt.tile_size = 256;
    opt.grid = make_grid(4096, 4096);
    opt.root = path("mem");
    opt.compression = 1;
    auto gate = std::make_shared<CountingGate>();
    auto store = TiledRasterStore<float>::create(opt, gate);

    // Write every tile with a constant so the compressed size is small.
    for (int ty = 0; ty < store.tile_rows(); ++ty) {
        for (int tx = 0; tx < store.tile_cols(); ++tx) {
            const int w = store.tile_width(tx);
            const int h = store.tile_height(ty);
            std::vector<float> tile(static_cast<std::size_t>(w) * static_cast<std::size_t>(h),
                                    1.0F);
            store.write_tile(tx, ty, tile.data());
        }
    }

    const std::uint64_t before = gate->peak();
    std::size_t count = 0;
    store.foreach_tile(4, [&](int, int, const float*, int, int) { ++count; });
    EXPECT_EQ(count, static_cast<std::size_t>(store.tile_cols() * store.tile_rows()));

    // Peak held during iteration is at most 4 compressed tiles + 1 MiB. The
    // compressed tiles are tiny here, so the bound is dominated by the slack.
    const std::uint64_t peak = gate->peak() - before;
    EXPECT_LE(peak, 4ULL * 256ULL * 256ULL * sizeof(float) + 1024ULL * 1024ULL);
}

TEST_F(TiledRasterTest, WriteThroughput) {
    TiledRasterOptions<float> opt;
    opt.tile_size = 512;
    opt.grid = make_grid(4096, 4096);  // 16 M cells
    opt.root = path("throughput");
    opt.compression = 6;  // the default level
    auto store = TiledRasterStore<float>::create(opt);

    const int cols = store.tile_cols();
    const int rows = store.tile_rows();
    const int total = cols * rows;

    // A terrain-like surface (smooth relief plus centimetre-scale noise) so the
    // deflate cost is representative of a real elevation model, not a repeat
    // pattern. Every tile is filled up front into its own buffer (64 tiles of
    // 1 MiB), so the timed loop measures only the parallel encode-and-write.
    std::vector<std::vector<float>> buffers(static_cast<std::size_t>(total));
    std::uint32_t lcg = 12345U;
    for (int ty = 0; ty < rows; ++ty) {
        for (int tx = 0; tx < cols; ++tx) {
            std::vector<float>& tile = buffers[static_cast<std::size_t>(ty * cols + tx)];
            tile.resize(512 * 512);
            for (int y = 0; y < 512; ++y) {
                for (int x = 0; x < 512; ++x) {
                    const double gx = static_cast<double>(tx * 512 + x);
                    const double gy = static_cast<double>(ty * 512 + y);
                    lcg = lcg * 1664525U + 1013904223U;
                    const double noise = static_cast<double>(lcg >> 8) / 16777216.0 - 0.5;
                    const double z = 100.0 + 12.0 * std::sin(gx * 0.004) * std::cos(gy * 0.003) +
                                     0.05 * noise;
                    tile[static_cast<std::size_t>(y) * 512U + static_cast<std::size_t>(x)] =
                        static_cast<float>(z);
                }
            }
        }
    }

    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned threads = std::min(4U, std::max(1U, hw));

    // Each worker claims the next tile index atomically and writes it; the
    // store's write_tile() is safe for distinct tiles from several threads.
    std::atomic<int> next{0};
    std::atomic<bool> failed{false};
    std::exception_ptr error;
    std::mutex error_mutex;
    const auto worker = [&]() {
        try {
            for (;;) {
                const int index = next.fetch_add(1);
                if (index >= total) {
                    return;
                }
                const int tx = index % cols;
                const int ty = index / cols;
                store.write_tile(tx, ty, buffers[static_cast<std::size_t>(index)].data());
            }
        } catch (...) {
            failed.store(true);
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error) {
                error = std::current_exception();
            }
        }
    };

    const auto start = std::chrono::steady_clock::now();
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (unsigned i = 0; i < threads; ++i) {
        pool.emplace_back(worker);
    }
    for (std::thread& t : pool) {
        t.join();
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (error) {
        std::rethrow_exception(error);
    }
    ASSERT_FALSE(failed.load());

    std::cout << "WriteThroughput: " << seconds << " s for 16 M float cells on " << threads
              << " thread(s)\n";
    RecordProperty("seconds", seconds);
    RecordProperty("threads", static_cast<int>(threads));

#if !defined(ALPHASHAPE_SANITIZED_BUILD)
    // The design target is <= 3 s on four cores; a machine with fewer cores
    // cannot reach it, so it gets the old serial bound instead.
    const double bound = hw >= 4U ? 3.0 : 6.0;
    EXPECT_LE(seconds, bound);
#endif
}

TEST_F(TiledRasterTest, ConcurrentWritesDistinctTiles) {
    TiledRasterOptions<float> opt;
    opt.tile_size = 64;
    opt.grid = make_grid(512, 512);  // 8 x 8 tiles
    opt.root = path("concurrent");
    opt.compression = 6;
    auto store = TiledRasterStore<float>::create(opt);

    const int cols = store.tile_cols();
    const int rows = store.tile_rows();
    const int total = cols * rows;
    ASSERT_EQ(total, 64);

    // A distinct, tile-dependent pattern per tile so a cross-wired write shows up.
    const auto value = [](int tx, int ty, int x, int y) {
        return static_cast<float>(tx * 1000 + ty * 100 + x * 2 + y);
    };
    std::vector<std::vector<float>> buffers(static_cast<std::size_t>(total));
    for (int ty = 0; ty < rows; ++ty) {
        for (int tx = 0; tx < cols; ++tx) {
            std::vector<float>& tile = buffers[static_cast<std::size_t>(ty * cols + tx)];
            tile.resize(static_cast<std::size_t>(64) * 64);
            for (int y = 0; y < 64; ++y) {
                for (int x = 0; x < 64; ++x) {
                    tile[static_cast<std::size_t>(y) * 64U + static_cast<std::size_t>(x)] =
                        value(tx, ty, x, y);
                }
            }
        }
    }

    const unsigned threads = std::min(8U, std::max(1U, std::thread::hardware_concurrency()));
    std::atomic<int> next{0};
    std::exception_ptr error;
    std::mutex error_mutex;
    const auto worker = [&]() {
        try {
            for (;;) {
                const int index = next.fetch_add(1);
                if (index >= total) {
                    return;
                }
                store.write_tile(index % cols, index / cols,
                                 buffers[static_cast<std::size_t>(index)].data());
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error) {
                error = std::current_exception();
            }
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (unsigned i = 0; i < threads; ++i) {
        pool.emplace_back(worker);
    }
    for (std::thread& t : pool) {
        t.join();
    }
    if (error) {
        std::rethrow_exception(error);
    }

    // Every tile reads back exactly what its writer put there.
    for (int ty = 0; ty < rows; ++ty) {
        for (int tx = 0; tx < cols; ++tx) {
            std::vector<float> back(static_cast<std::size_t>(64) * 64, -1.0F);
            ASSERT_TRUE(store.read_tile(tx, ty, back.data())) << "tile " << tx << "," << ty;
            for (int y = 0; y < 64; ++y) {
                for (int x = 0; x < 64; ++x) {
                    const std::size_t i =
                        static_cast<std::size_t>(y) * 64U + static_cast<std::size_t>(x);
                    ASSERT_EQ(back[i], value(tx, ty, x, y))
                        << "tile " << tx << "," << ty << " pixel " << x << "," << y;
                }
            }
        }
    }
}

TEST_F(TiledRasterTest, WindowReadWrite) {
    // A 100 x 70 grid with 32-pixel tiles: 4 x 3 tiles, the last column and row
    // partial. A window that straddles tile borders must read and write exactly
    // the pixels it covers and leave the rest of each touched tile intact.
    const int w = 100;
    const int h = 70;
    TiledRasterOptions<float> options;
    options.tile_size = 32;
    options.grid = make_grid(w, h);
    options.root = path("window");
    TiledRasterStore<float> store = TiledRasterStore<float>::create(options);

    auto value = [](int x, int y) { return static_cast<float>(x * 3 + y * 7); };
    std::vector<float> full(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            full[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                 static_cast<std::size_t>(x)] = value(x, y);
        }
    }
    // Write the whole grid through windows of 40 x 25 (straddling tiles).
    for (int y0 = 0; y0 < h; y0 += 25) {
        for (int x0 = 0; x0 < w; x0 += 40) {
            const int ww = std::min(40, w - x0);
            const int wh = std::min(25, h - y0);
            std::vector<float> window(static_cast<std::size_t>(ww) * static_cast<std::size_t>(wh));
            for (int y = 0; y < wh; ++y) {
                for (int x = 0; x < ww; ++x) {
                    window[static_cast<std::size_t>(y) * static_cast<std::size_t>(ww) +
                           static_cast<std::size_t>(x)] = value(x0 + x, y0 + y);
                }
            }
            store.write_window(x0, y0, ww, wh, window.data());
        }
    }
    // Read the whole grid back through one window and compare.
    std::vector<float> back(full.size(), -1.0F);
    store.read_window(0, 0, w, h, -1.0F, back.data());
    EXPECT_EQ(back, full);

    // A window that runs off the grid reads nodata outside it.
    std::vector<float> edge(static_cast<std::size_t>(20) * static_cast<std::size_t>(20), 0.0F);
    store.read_window(w - 10, h - 10, 20, 20, -1.0F, edge.data());
    EXPECT_EQ(edge[0], value(w - 10, h - 10));
    EXPECT_EQ(edge[static_cast<std::size_t>(19) * 20U + 19U], -1.0F);

    // A small write into the middle of a tile preserves the rest of that tile.
    const float patch = 12345.0F;
    store.write_window(50, 40, 1, 1, &patch);
    std::vector<float> after(full.size(), -1.0F);
    store.read_window(0, 0, w, h, -1.0F, after.data());
    EXPECT_EQ(after[static_cast<std::size_t>(40) * static_cast<std::size_t>(w) + 50U], patch);
    EXPECT_EQ(after[static_cast<std::size_t>(40) * static_cast<std::size_t>(w) + 49U],
              value(49, 40));
    EXPECT_EQ(after[static_cast<std::size_t>(41) * static_cast<std::size_t>(w) + 50U],
              value(50, 41));

    EXPECT_THROW(store.read_window(0, 0, 0, 5, -1.0F, back.data()), ValueError);
    EXPECT_THROW(store.write_window(w - 1, 0, 5, 5, full.data()), ValueError);
}

}  // namespace
}  // namespace alphashape
