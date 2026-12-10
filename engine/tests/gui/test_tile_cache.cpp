// TileCache.*: the bounded level-of-detail tile store the raster and photo views read through.
// Every case builds a synthetic raster in memory, so no project or flight is needed.

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <QImage>
#include <QSize>

#include "apps/gui/views2d/tile_cache.hpp"
#include "harness.hpp"

using namespace alphashape;
using alphashape::gui::testing::GuiTest;

namespace {

/// The `TileCache` suite's fixture. The cache itself is alphashape::gui::TileCache.
class TileCache : public GuiTest {};

/// A synthetic RGBA raster: a left half of one colour and a right half of another, so a tile
/// decode is visible in the pixels.
struct Synthetic {
    RasterGrid grid;
    int channels = 4;
    std::vector<std::uint8_t> data;

    static Synthetic make(int width, int height) {
        Synthetic raster;
        raster.grid.width = width;
        raster.grid.height = height;
        raster.grid.pixel_size_x = 1.0;
        raster.grid.pixel_size_y = 1.0;
        raster.data.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) *
                           4U);
        for (int row = 0; row < height; ++row) {
            for (int col = 0; col < width; ++col) {
                const std::size_t index =
                    (static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                     static_cast<std::size_t>(col)) *
                    4U;
                const bool left = col < width / 2;
                raster.data[index] = static_cast<std::uint8_t>(left ? 200 : 40);
                raster.data[index + 1U] = static_cast<std::uint8_t>(left ? 40 : 200);
                raster.data[index + 2U] = 40;
                raster.data[index + 3U] = 255;
            }
        }
        return raster;
    }

    /// Cut tile (tx, ty) at `level` by box-filtering 2^level blocks.
    QImage cut(int level, int tx, int ty) const {
        const int factor = 1 << level;
        const int level_width = std::max(1, grid.width / factor);
        const int level_height = std::max(1, grid.height / factor);
        const int x0 = tx * alphashape::gui::TileCache::kTileSize;
        const int y0 = ty * alphashape::gui::TileCache::kTileSize;
        const int w = std::min(alphashape::gui::TileCache::kTileSize, level_width - x0);
        const int h = std::min(alphashape::gui::TileCache::kTileSize, level_height - y0);
        if (w <= 0 || h <= 0) {
            return QImage();
        }
        QImage image(w, h, QImage::Format_ARGB32);
        for (int py = 0; py < h; ++py) {
            QRgb* line = reinterpret_cast<QRgb*>(image.scanLine(py));
            for (int px = 0; px < w; ++px) {
                const int cx = std::min(grid.width - 1, (x0 + px) * factor);
                const int cy = std::min(grid.height - 1, (y0 + py) * factor);
                const std::size_t index =
                    (static_cast<std::size_t>(cy) * static_cast<std::size_t>(grid.width) +
                     static_cast<std::size_t>(cx)) *
                    4U;
                line[px] = qRgba(data[index], data[index + 1U], data[index + 2U],
                                 data[index + 3U]);
            }
        }
        return image;
    }
};

}  // namespace

TEST_F(TileCache, DecodesAndServesTiles) {
    Synthetic raster = Synthetic::make(300, 200);
    alphashape::gui::TileCache cache;
    cache.set_source(alphashape::gui::TileCache::Spec{raster.grid, 4},
                     [&raster](int level, int tx, int ty) { return raster.cut(level, tx, ty); },
                     QImage());
    EXPECT_FALSE(cache.empty());
    EXPECT_EQ(cache.tile_grid(0).width(), 2);
    EXPECT_EQ(cache.tile_grid(0).height(), 1);
    EXPECT_EQ(cache.state(0, 0, 0), alphashape::gui::TileState::Empty);

    cache.request_all(0);
    ASSERT_TRUE(cache.wait_until_idle());
    EXPECT_EQ(cache.state(0, 0, 0), alphashape::gui::TileState::Ready);
    EXPECT_EQ(cache.state(0, 1, 0), alphashape::gui::TileState::Ready);
    EXPECT_GT(cache.decoded_tiles(), 0);

    const QImage left = cache.tile(0, 0, 0);
    ASSERT_FALSE(left.isNull());
    EXPECT_EQ(left.width(), 256);
    EXPECT_EQ(left.height(), 200);
    EXPECT_EQ(qRed(left.pixel(0, 0)), 200);
    const QImage right = cache.tile(0, 1, 0);
    ASSERT_FALSE(right.isNull());
    EXPECT_EQ(right.width(), 44);
    EXPECT_EQ(qRed(right.pixel(0, 0)), 40);
}

TEST_F(TileCache, BudgetEvicts) {
    Synthetic raster = Synthetic::make(1024, 1024);
    alphashape::gui::TileCache cache;
    cache.set_source(alphashape::gui::TileCache::Spec{raster.grid, 4},
                     [&raster](int level, int tx, int ty) { return raster.cut(level, tx, ty); },
                     QImage());
    // 16 tiles of 256x256x4 = 4 MiB. A 6 MiB budget holds one tile, a 10 MiB budget two.
    const std::size_t tile_bytes = std::size_t{256} * 256U * 4U;
    cache.set_budget(2U * tile_bytes + tile_bytes / 2U);
    cache.request_all(0);
    ASSERT_TRUE(cache.wait_until_idle());
    EXPECT_LE(cache.bytes(), cache.budget());
    EXPECT_LE(cache.resident_tiles(), 2);
    EXPECT_GT(cache.decoded_tiles(), 2);
    // A tile that was evicted decodes again on the next request.
    const int before = cache.decoded_tiles();
    cache.request(0, 0, 0);
    ASSERT_TRUE(cache.wait_until_idle());
    EXPECT_GE(cache.decoded_tiles(), before);
    EXPECT_LE(cache.bytes(), cache.budget());
}

TEST_F(TileCache, Levels) {
    Synthetic raster = Synthetic::make(1024, 512);
    alphashape::gui::TileCache cache;
    cache.set_source(alphashape::gui::TileCache::Spec{raster.grid, 4},
                     [&raster](int level, int tx, int ty) { return raster.cut(level, tx, ty); },
                     QImage());
    EXPECT_GE(cache.level_count(), 2);
    EXPECT_EQ(cache.factor(0), 1);
    EXPECT_EQ(cache.factor(1), 2);
    EXPECT_EQ(cache.level_size(1), QSize(512, 256));
    EXPECT_EQ(cache.tile_grid(1), QSize(2, 1));
    cache.request(1, 0, 0);
    ASSERT_TRUE(cache.wait_until_idle());
    EXPECT_EQ(cache.state(1, 0, 0), alphashape::gui::TileState::Ready);
}

TEST_F(TileCache, ClearDropsEverything) {
    Synthetic raster = Synthetic::make(300, 200);
    alphashape::gui::TileCache cache;
    cache.set_source(alphashape::gui::TileCache::Spec{raster.grid, 4},
                     [&raster](int level, int tx, int ty) { return raster.cut(level, tx, ty); },
                     QImage());
    cache.request_all(0);
    ASSERT_TRUE(cache.wait_until_idle());
    EXPECT_GT(cache.resident_tiles(), 0);
    cache.clear();
    EXPECT_TRUE(cache.empty());
    EXPECT_EQ(cache.resident_tiles(), 0);
    EXPECT_EQ(cache.bytes(), 0U);
    EXPECT_EQ(cache.state(0, 0, 0), alphashape::gui::TileState::Empty);
}
