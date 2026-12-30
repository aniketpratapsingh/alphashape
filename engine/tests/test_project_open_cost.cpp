// test_project_open_cost.cpp -- what opening a project costs, counted rather
// than timed. A large DEM or orthomosaic loads into an on-disk tile store; the
// GeoTIFF it is read from is tiled smaller than the store, so the load used to
// encode and write every store tile once per GeoTIFF tile that overlapped it.
// These tests count the tile files the store writes during a load and assert
// each one is written exactly once, and that the loaded pixels are unchanged.
// Every raster is synthetic.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/io/project_io.hpp"
#include "common/io/sidecars.hpp"
#include "model/raster/geo_raster.hpp"
#include "model/raster/tiled_raster_store.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

RasterGrid make_grid(int width, int height) {
    RasterGrid grid;
    grid.width = width;
    grid.height = height;
    grid.origin_x = 100.0;
    grid.origin_y = 200.0;
    grid.pixel_size_x = 0.25;
    grid.pixel_size_y = 0.25;
    return grid;
}

// The store tiles the streaming decoders use (512) over a grid that is not a
// multiple of either tile size, so edge tiles are covered.
constexpr int kWidth = 1300;
constexpr int kHeight = 900;
constexpr int kStoreTile = 512;

std::uint64_t expected_store_tiles() {
    const int cols = (kWidth + kStoreTile - 1) / kStoreTile;
    const int rows = (kHeight + kStoreTile - 1) / kStoreTile;
    return static_cast<std::uint64_t>(cols) * static_cast<std::uint64_t>(rows);
}

Orthomosaic make_ortho() {
    Orthomosaic ortho;
    ortho.raster.grid = make_grid(kWidth, kHeight);
    ortho.raster.channels = 4;
    ortho.raster.data.resize(static_cast<std::size_t>(kWidth) * kHeight * 4U);
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            std::uint8_t* px = ortho.raster.data.data() +
                               (static_cast<std::size_t>(y) * kWidth + static_cast<std::size_t>(x)) * 4U;
            px[0] = static_cast<std::uint8_t>((x + y) & 0xFF);
            px[1] = static_cast<std::uint8_t>((x * 3 + y) & 0xFF);
            px[2] = static_cast<std::uint8_t>(((x ^ y) >> 1) & 0xFF);
            px[3] = static_cast<std::uint8_t>((x % 97 == 0 && y % 89 == 0) ? 0 : 255);
        }
    }
    ortho.labels = RunLengthLabels(kWidth, kHeight, -1);
    ortho.surface = "elevation";
    return ortho;
}

Elevation make_dem() {
    Elevation dem;
    dem.raster.grid = make_grid(kWidth, kHeight);
    dem.raster.channels = 1;
    dem.raster.data.resize(static_cast<std::size_t>(kWidth) * kHeight);
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            dem.raster.data[static_cast<std::size_t>(y) * kWidth + static_cast<std::size_t>(x)] =
                static_cast<float>(x) * 0.01F + static_cast<float>(y) * 0.02F;
        }
    }
    return dem;
}

class ScopedStreamThreshold {
public:
    explicit ScopedStreamThreshold(std::uint64_t bytes) : previous_(ProjectIO::stream_threshold()) {
        ProjectIO::set_stream_threshold(bytes);
    }
    ~ScopedStreamThreshold() { ProjectIO::set_stream_threshold(previous_); }
    ScopedStreamThreshold(const ScopedStreamThreshold&) = delete;
    ScopedStreamThreshold& operator=(const ScopedStreamThreshold&) = delete;

private:
    std::uint64_t previous_;
};

struct TempDir {
    TempDir() : path(platform::unique_temp_path("alphashape_open_cost_", "")) {
        std::error_code ec;
        fs::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    fs::path path;
};

}  // namespace

TEST(ProjectOpenCost, OrthoStoreTilesAreWrittenOnceOnLoad) {
    TempDir dir;
    const Orthomosaic original = make_ortho();
    const std::string tif = (dir.path / "ortho.tif").string();
    docxml::sidecar::write_orthomosaic_geotiff(original, tif);

    TiledRasterStore<std::uint8_t>::reset_tiles_written();
    const Orthomosaic loaded =
        docxml::sidecar::decode_orthomosaic_file_streaming(tif, 1, "");
    ASSERT_TRUE(loaded.store_backed());
    EXPECT_EQ(TiledRasterStore<std::uint8_t>::tiles_written(), expected_store_tiles());

    std::vector<std::uint8_t> got(original.raster.data.size());
    loaded.read_window(0, 0, kWidth, kHeight, got.data());
    EXPECT_EQ(got, original.raster.data);
}

TEST(ProjectOpenCost, DemStoreTilesAreWrittenOnceOnLoad) {
    TempDir dir;
    const Elevation original = make_dem();
    const std::string tif = (dir.path / "dem.tif").string();
    docxml::sidecar::write_elevation_geotiff(original, tif);

    TiledRasterStore<float>::reset_tiles_written();
    const Elevation loaded =
        docxml::sidecar::decode_elevation_file_streaming(tif, 1, "");
    ASSERT_TRUE(loaded.store_backed());
    EXPECT_EQ(TiledRasterStore<float>::tiles_written(), expected_store_tiles());

    std::vector<float> got(original.raster.data.size());
    loaded.read_window(0, 0, kWidth, kHeight, got.data());
    EXPECT_EQ(got, original.raster.data);
}

TEST(ProjectOpenCost, ProjectLoadWritesEachProductTileOnce) {
    TempDir dir;
    const std::string project = (dir.path / "open_cost.psx").string();
    const Orthomosaic ortho = make_ortho();
    {
        Document document;
        Chunk& chunk = document.workspace().add_chunk("c");
        document.set_active_chunk_id(chunk.id());
        chunk.orthomosaic() = ortho;
        chunk.elevation() = make_dem();
        ProjectIO::save(document, project);
    }

    ScopedStreamThreshold threshold(1);
    TiledRasterStore<std::uint8_t>::reset_tiles_written();
    TiledRasterStore<float>::reset_tiles_written();
    const std::shared_ptr<Document> loaded = ProjectIO::load(project);
    const Chunk& chunk = *loaded->workspace().chunks().front();
    ASSERT_TRUE(chunk.orthomosaic().store_backed());
    ASSERT_TRUE(chunk.elevation().store_backed());
    EXPECT_EQ(TiledRasterStore<std::uint8_t>::tiles_written(), expected_store_tiles());
    EXPECT_EQ(TiledRasterStore<float>::tiles_written(), expected_store_tiles());

    std::vector<std::uint8_t> got(ortho.raster.data.size());
    chunk.orthomosaic().read_window(0, 0, kWidth, kHeight, got.data());
    EXPECT_EQ(got, ortho.raster.data);
}

}  // namespace alphashape
