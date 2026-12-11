// Basemap.*: the optional map layer under the georeferenced 2-D views.
//
// Every case runs against a MemoryBasemapSource that serves synthetic tiles from memory, so no
// socket is ever opened and the suite passes on a CI host with no network. The projection cases
// build a small ortho grid in a known CRS and check that a synthetic provider's tiles land within
// a pixel of where the grid says they should.

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <QAction>
#include <QImage>
#include <QPointF>
#include <QRectF>
#include <QSize>

#include "apps/gui/viewport/basemap.hpp"
#include "apps/gui/views2d/ortho_view.hpp"
#include "common/core/types.hpp"
#include "harness.hpp"
#include "model/raster/geo_raster.hpp"

using namespace alphashape;
using namespace alphashape::gui;
using alphashape::gui::testing::GuiTest;

namespace {

/// A synthetic provider: every tile is a solid colour derived from its coordinates, so a test can
/// tell one tile from another and check where it landed.
QImage synthetic_tile(int z, int x, int y) {
    QImage image(256, 256, QImage::Format_ARGB32);
    const int r = (x * 37 + z * 11) % 256;
    const int g = (y * 53 + z * 7) % 256;
    const int b = (x * 13 + y * 29) % 256;
    image.fill(qRgba(r, g, b, 255));
    return image;
}

/// A 256x256 ortho grid in EPSG:3857 (Web Mercator metres), one metre per cell, centred on the
/// origin. The grid is already in the basemap's CRS, so the projection is the identity up to the
/// world-square scaling.
RasterGrid mercator_grid() {
    RasterGrid grid;
    grid.width = 256;
    grid.height = 256;
    grid.pixel_size_x = 1.0;
    grid.pixel_size_y = 1.0;
    grid.origin_x = -128.0;
    grid.origin_y = 128.0;
    return grid;
}

CRS mercator_crs() {
    CRS crs;
    crs.epsg = 3857;
    return crs;
}

/// A source that holds every callback until the test releases it, so a test can model a reply
/// that arrives after the provider changed.
class DeferredBasemapSource : public BasemapTileSource {
public:
    void fetch(const BasemapProvider& provider, int z, int x, int y, Callback done) override {
        static_cast<void>(provider);
        static_cast<void>(z);
        static_cast<void>(x);
        static_cast<void>(y);
        held_.push_back(std::move(done));
    }
    void cancel() override {}

    /// Run every held callback with a synthetic tile.
    void release_all() {
        std::vector<Callback> held = std::move(held_);
        held_.clear();
        for (Callback& done : held) {
            done(true, synthetic_tile(18, 1, 1), QString());
        }
    }

private:
    std::vector<Callback> held_;
};

}  // namespace

#if defined(ALPHASHAPE_USE_PROJ)
TEST(Basemap, StretchedImageProvider) {
    // A provider whose tiles are a known pattern, drawn through the projection. The projection
    // maps a Web Mercator world coordinate to an output cell; for a grid already in EPSG:3857
    // that cell is also computable directly from the grid, so the two must agree within a pixel.
    auto source = std::make_unique<MemoryBasemapSource>(synthetic_tile);
    MemoryBasemapSource* raw = source.get();
    BasemapLayer layer;
    layer.set_source(std::move(source));
    layer.set_enabled(true);

    const RasterGrid grid = mercator_grid();
    const BasemapProjection projection = BasemapProjection::make(grid, mercator_crs(), 18);
    ASSERT_TRUE(projection.valid());

    // The grid's own Web Mercator extent, in metres.
    constexpr double kHalfExtent = 20037508.342789244;
    const auto world_of_metres = [](double mx, double my) {
        return QPointF((mx + kHalfExtent) / (2.0 * kHalfExtent), 0.5 - my / (2.0 * kHalfExtent));
    };
    // Sample points across the grid; each must land within one cell of the direct formula.
    for (int row = 0; row <= 4; ++row) {
        for (int col = 0; col <= 4; ++col) {
            const double mx = grid.origin_x + static_cast<double>(col) * grid.width / 4.0;
            const double my = grid.origin_y - static_cast<double>(row) * grid.height / 4.0;
            const QPointF cell = projection.world_to_cell(world_of_metres(mx, my));
            const double expected_x = (mx - grid.origin_x) / grid.pixel_size_x;
            const double expected_y = (grid.origin_y - my) / grid.pixel_size_y;
            EXPECT_NEAR(cell.x(), expected_x, 1.0);
            EXPECT_NEAR(cell.y(), expected_y, 1.0);
        }
    }

    // The tile that contains the grid's north-west corner, and its quad in cell space.
    const QPointF nw_world = projection.cell_to_world(QPointF(0.0, 0.0));
    const int n = projection.tiles_per_side();
    const int tile_x = static_cast<int>(std::floor(nw_world.x() * static_cast<double>(n)));
    const int tile_y = static_cast<int>(std::floor(nw_world.y() * static_cast<double>(n)));
    const std::array<QPointF, 4> quad = projection.tile_quad(tile_x, tile_y);
    const QPointF expected = projection.world_to_cell(
        QPointF(static_cast<double>(tile_x) / static_cast<double>(n),
                static_cast<double>(tile_y) / static_cast<double>(n)));
    EXPECT_NEAR(quad[0].x(), expected.x(), 1.0);
    EXPECT_NEAR(quad[0].y(), expected.y(), 1.0);

    // Render the whole grid and check the tile's colour appears where the quad says it should.
    const QImage rendered = layer.render(projection, QSize(grid.width, grid.height));
    ASSERT_FALSE(rendered.isNull());
    const int px = static_cast<int>(std::lround(quad[0].x())) + 2;
    const int py = static_cast<int>(std::lround(quad[0].y())) + 2;
    if (px >= 0 && py >= 0 && px < rendered.width() && py < rendered.height()) {
        const QImage tile = synthetic_tile(projection.zoom(), tile_x, tile_y);
        EXPECT_EQ(rendered.pixel(px, py), tile.pixel(0, 0));
    }
    EXPECT_GT(raw->requests(), 0);
}
#endif  // ALPHASHAPE_USE_PROJ

TEST(Basemap, OfflineShowsUnavailable) {
    // A source that fails every fetch (the network is down) marks the layer unavailable, which is
    // what the view turns into the "unavailable" chip. The 200 ms timeout is the test's budget;
    // the memory source answers at once, so the state is set synchronously.
    auto source = std::make_unique<MemoryBasemapSource>(synthetic_tile);
    MemoryBasemapSource* raw = source.get();
    raw->set_offline(true);
    BasemapLayer layer;
    layer.set_source(std::move(source));
    layer.set_timeout_ms(200);
    layer.set_enabled(true);

    EXPECT_FALSE(layer.unavailable());
    const QImage tile = layer.tile(18, 100, 100);
    EXPECT_TRUE(tile.isNull());
    EXPECT_TRUE(layer.unavailable());
    EXPECT_TRUE(layer.is_idle());
    EXPECT_GT(raw->requests(), 0);
}

TEST(Basemap, CacheIsBoundedByLru) {
    // The in-memory tile cache is capped by count: inserting past the cap evicts the
    // least-recently-used tile, so a long pan cannot grow it without bound.
    auto source = std::make_unique<MemoryBasemapSource>(synthetic_tile);
    MemoryBasemapSource* raw = source.get();
    BasemapLayer layer;
    layer.set_source(std::move(source));
    layer.set_cache_capacity(4);
    layer.set_enabled(true);

    // Insert eight distinct tiles; the cache must stay at the cap.
    for (int i = 0; i < 8; ++i) {
        EXPECT_FALSE(layer.tile(18, i, 0).isNull());
    }
    EXPECT_EQ(layer.cached_tiles(), 4U);

    // Touch tile 4 (the oldest survivor) so it becomes most-recently-used, then insert one more.
    // The eviction must drop tile 5, not tile 4. A cached hit makes no request; a miss does.
    EXPECT_FALSE(layer.tile(18, 4, 0).isNull());
    EXPECT_FALSE(layer.tile(18, 8, 0).isNull());
    EXPECT_EQ(layer.cached_tiles(), 4U);

    const int before = raw->requests();
    EXPECT_FALSE(layer.tile(18, 4, 0).isNull());  // still cached: no request
    EXPECT_EQ(raw->requests(), before);
    EXPECT_FALSE(layer.tile(18, 5, 0).isNull());  // evicted: refetched
    EXPECT_EQ(raw->requests(), before + 1);
}

TEST(Basemap, ProviderChangeDropsLateReplies) {
    // A reply that arrives after the provider changed must be ignored: it belongs to the old
    // provider and would otherwise be stored under the new one.
    auto source = std::make_unique<DeferredBasemapSource>();
    DeferredBasemapSource* raw = source.get();
    BasemapLayer layer;
    layer.set_source(std::move(source));
    layer.set_enabled(true);

    // Queue a fetch for the default provider; the source holds the callback.
    EXPECT_TRUE(layer.tile(18, 1, 1).isNull());
    EXPECT_FALSE(layer.is_idle());

    // Switch providers, then let the old reply arrive. It must be dropped.
    BasemapProvider other = layer.provider();
    other.id = QStringLiteral("other");
    layer.set_provider(other);
    raw->release_all();

    EXPECT_TRUE(layer.is_idle());
    EXPECT_EQ(layer.cached_tiles(), 0U);
    EXPECT_TRUE(layer.tile(18, 1, 1).isNull());
}

TEST(Basemap, DisabledMakesNoRequest) {
    // The default state: a disabled layer holds no tiles and never asks the source for one.
    auto source = std::make_unique<MemoryBasemapSource>(synthetic_tile);
    MemoryBasemapSource* raw = source.get();
    BasemapLayer layer;
    layer.set_source(std::move(source));
    EXPECT_FALSE(layer.enabled());
    EXPECT_TRUE(layer.tile(18, 1, 1).isNull());
    EXPECT_EQ(raw->requests(), 0);
}

TEST(Basemap, ProvidersParseAndBundledIsOsm) {
    const std::vector<BasemapProvider> providers = BasemapProviders::bundled();
    ASSERT_EQ(providers.size(), 1U);
    EXPECT_EQ(providers.front().id, QStringLiteral("osm"));
    EXPECT_TRUE(providers.front().bundled);
    EXPECT_FALSE(providers.front().attribution.isEmpty());
    // The URL template substitutes the tile coordinates.
    EXPECT_EQ(providers.front().tile_url(3, 4, 5),
              QStringLiteral("https://tile.openstreetmap.org/3/4/5.png"));

    QString error;
    EXPECT_TRUE(BasemapProviders::parse(QByteArray("{ not json"), &error).empty());
    EXPECT_FALSE(error.isEmpty());
}

TEST_F(GuiTest, BasemapOffByDefaultAndPersists) {
    // The View > Basemap action exists, starts unchecked (the default), and stores its state.
    QAction* basemap_action = this->action(QStringLiteral("action.view.basemap"));
    ASSERT_NE(basemap_action, nullptr);
    EXPECT_TRUE(basemap_action->isCheckable());
    EXPECT_FALSE(basemap_action->isChecked());
    EXPECT_FALSE(app().preferences().basemap_enabled);

    // Toggling it on stores the setting; a rebuilt window reads it back. A fake source factory
    // keeps the toggle from constructing the real network source or touching the real cache dir.
    OrthoView::set_basemap_source_factory([]() {
        return std::make_unique<MemoryBasemapSource>(synthetic_tile);
    });
    basemap_action->setChecked(true);
    EXPECT_TRUE(app().preferences().basemap_enabled);
    rebuild();
    QAction* again = this->action(QStringLiteral("action.view.basemap"));
    ASSERT_NE(again, nullptr);
    EXPECT_TRUE(again->isChecked());
    EXPECT_TRUE(app().preferences().basemap_enabled);
    OrthoView::set_basemap_source_factory(OrthoView::BasemapSourceFactory());
}

#if defined(ALPHASHAPE_USE_PROJ)
TEST(Basemap, LocalFrameHasNoProjection) {
    // A chunk in the local engineering frame cannot be placed on a world map, so the projection
    // is invalid and the view draws no basemap.
    CRS local;
    const BasemapProjection projection = BasemapProjection::make(mercator_grid(), local, 18);
    EXPECT_FALSE(projection.valid());
}
#endif  // ALPHASHAPE_USE_PROJ
