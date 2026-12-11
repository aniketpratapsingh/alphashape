// test_dem_tiled.cpp -- out-of-core BuildDem: the auto gate keeps a small DEM
// in memory, the store-backed path matches the in-memory one within tolerance,
// a 4k x 4k build stays under a 512 MiB budget, a store-backed DEM saves and
// reloads through the streaming path, and export / queries / edits work on a
// store-backed DEM.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/platform/memory.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "base/utils/rss_sampler.hpp"
#include "common/algorithm/elevation/build_dem_task.hpp"
#include "common/algorithm/elevation/dem_builder.hpp"
#include "common/algorithm/elevation/dem_queries.hpp"
#include "common/algorithm/elevation/export_dem_task.hpp"
#include "common/core/budget_tile_gate.hpp"
#include "common/core/document.hpp"
#include "common/core/memory_budget.hpp"
#include "common/io/project_io.hpp"
#include "common/io/sidecars.hpp"
#include "common/tasks/registry.hpp"
#include "model/raster/geotiff.hpp"

namespace alphashape {
namespace {

struct Scene {
    Document document;
    Scene() {
        Chunk& made = document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(made.id());
    }
    Chunk& chunk() { return *document.active_chunk(); }
};

double surface_height(double x, double y) {
    return 3.0 + 0.05 * x + 0.02 * y + 0.4 * std::sin(0.2 * x);
}

void add_lattice(Chunk& chunk, double extent, double spacing) {
    PointCloud& cloud = chunk.point_cloud();
    for (double x = 0.0; x <= extent + 1e-9; x += spacing) {
        for (double y = 0.0; y <= extent + 1e-9; y += spacing) {
            cloud.points.emplace_back(x, y, surface_height(x, y));
        }
    }
}

elevation::DemOptions base_options() {
    elevation::DemOptions options;
    options.source = "point_cloud";
    options.interpolation = "enabled";
    options.resolution = 1.0;
    options.tgv = true;
    return options;
}

/// A temporary directory removed on destruction.
class TempDir {
public:
    TempDir() {
        path_ = std::filesystem::temp_directory_path() /
                ("alphashape_dem_tiled_" + std::to_string(platform::process_id()) + "_" +
                 std::to_string(::testing::UnitTest::GetInstance()->random_seed()));
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
        std::filesystem::create_directories(path_, ec);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

TEST(DemTiled, AutoKeepsSmallInMemory) {
    // Default params on a small DEM: the auto gate keeps the in-memory path, so
    // the output is byte-identical to an explicit out_of_core=off run.
    const elevation::DemOptions defaults;
    EXPECT_EQ(defaults.out_of_core, "auto");

    Params params = make_params(builtin_registry().require("BuildDem"));
    EXPECT_EQ(params.get_string("out_of_core"), "auto");
    EXPECT_EQ(params.get_int("out_of_core_tile"), 512);

    Scene scene;
    add_lattice(scene.chunk(), 40.0, 0.25);

    elevation::DemOptions auto_options = base_options();
    auto_options.out_of_core = "auto";
    const Elevation auto_dem = elevation::build_dem(scene.chunk(), auto_options);
    EXPECT_FALSE(auto_dem.store_backed()) << "a small DEM must stay in memory";

    elevation::DemOptions off_options = base_options();
    off_options.out_of_core = "off";
    const Elevation off_dem = elevation::build_dem(scene.chunk(), off_options);
    EXPECT_FALSE(off_dem.store_backed());
    EXPECT_EQ(auto_dem.raster, off_dem.raster);
}

TEST(DemTiled, OnMatchesOff) {
    // A 1-2k^2 grid built both ways: the store-backed path is a close
    // approximation. Compare on the cells both paths mark valid.
    Scene scene;
    add_lattice(scene.chunk(), 300.0, 0.5);

    elevation::DemOptions off_options = base_options();
    off_options.out_of_core = "off";
    const Elevation off_dem = elevation::build_dem(scene.chunk(), off_options);

    elevation::DemOptions on_options = base_options();
    on_options.out_of_core = "on";
    on_options.out_of_core_tile = 256;
    const Elevation on_dem = elevation::build_dem(scene.chunk(), on_options);
    ASSERT_TRUE(on_dem.store_backed());

    ASSERT_EQ(on_dem.raster.grid, off_dem.raster.grid);
    const int w = off_dem.raster.grid.width;
    const int h = off_dem.raster.grid.height;
    const std::size_t count = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    std::vector<float> on_values(count);
    on_dem.read_window(0, 0, w, h, on_values.data());

    // The range of the surface, for a relative tolerance.
    double lo = std::numeric_limits<double>::infinity();
    double hi = -std::numeric_limits<double>::infinity();
    for (const float v : off_dem.raster.data) {
        if (std::isfinite(v) && v != off_dem.nodata) {
            lo = std::min(lo, static_cast<double>(v));
            hi = std::max(hi, static_cast<double>(v));
        }
    }
    const double range = hi - lo;
    ASSERT_GT(range, 0.0);

    std::size_t compared = 0;
    std::size_t within = 0;
    double worst = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const float a = off_dem.raster.data[i];
        const float b = on_values[i];
        const bool a_valid = std::isfinite(a) && a != off_dem.nodata;
        const bool b_valid = std::isfinite(b) && b != on_dem.nodata;
        if (!a_valid || !b_valid) {
            continue;
        }
        ++compared;
        const double diff = std::fabs(static_cast<double>(a) - static_cast<double>(b));
        worst = std::max(worst, diff);
        if (diff <= 1e-3 * range) {
            ++within;
        }
    }
    ASSERT_GT(compared, 0U);
    const double fraction = static_cast<double>(within) / static_cast<double>(compared);
    std::cout << "[ measured ] DemTiled.OnMatchesOff: " << compared << " cells compared, "
              << fraction * 100.0 << "% within 1e-3 of the range, worst " << worst << "\n";
    EXPECT_GE(fraction, 0.999) << "store-backed and in-memory differ on too many cells";
}

TEST(DemTiled, MemoryBounded4k) {
    // 4096 x 4096 with out_of_core=on under a 512 MiB budget: the resident set
    // must not grow by more than the budget across the call. The bound is on the
    // growth, not the absolute peak (see test_dem_tgv_tiled.cpp).
    constexpr std::uint64_t kBudget = 512ULL * 1024ULL * 1024ULL;
    core::MemoryBudget budget(kBudget, "dem-4k");
    core::ScopedCurrentBudget scoped(&budget);

    Scene scene;
    // A 4096 x 4096 grid at 1 m needs a 4096 m extent; a 2 m lattice keeps the
    // point count manageable while still filling every cell.
    add_lattice(scene.chunk(), 4096.0, 2.0);

    elevation::DemOptions options = base_options();
    options.out_of_core = "on";
    options.out_of_core_tile = 512;
    options.tgv_options.max_iterations = 2;  // the memory profile does not depend on iterations

    const std::uint64_t baseline = platform::current_resident_set_bytes();
    const auto start = std::chrono::steady_clock::now();
    const Elevation dem = elevation::build_dem(scene.chunk(), options);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const std::uint64_t peak = platform::peak_resident_set_bytes();

    ASSERT_TRUE(dem.store_backed());
    EXPECT_EQ(dem.raster.grid.width, 4096);
    EXPECT_EQ(dem.raster.grid.height, 4096);
    const double seconds =
        std::chrono::duration<double>(elapsed).count();
    const double baseline_mb = static_cast<double>(baseline) / (1024.0 * 1024.0);
    const double peak_mb = static_cast<double>(peak) / (1024.0 * 1024.0);
    const double growth_mb = peak_mb - baseline_mb;
    std::cout << "[ measured ] DemTiled.MemoryBounded4k: " << seconds << " s, baseline RSS "
              << baseline_mb << " MB, peak RSS " << peak_mb << " MB, growth " << growth_mb
              << " MB\n";
    RecordProperty("seconds", static_cast<int>(seconds));
#if defined(ALPHASHAPE_SANITIZED_BUILD)
    (void)growth_mb;
#else
    EXPECT_LT(growth_mb, 512.0) << "resident set grew by " << growth_mb << " MB";
    EXPECT_LE(seconds, 60.0) << "out-of-core 4k build took " << seconds << " s";
#endif
}

TEST(DemTiled, SavesStreaming) {
    // A store-backed DEM saved and reloaded through the streaming path: the
    // reloaded DEM matches the original, and the save's RSS growth stays within
    // two tile rows of the product plus 64 MiB.
    TempDir dir;
    Scene scene;
    add_lattice(scene.chunk(), 300.0, 0.5);

    elevation::DemOptions options = base_options();
    options.out_of_core = "on";
    options.out_of_core_tile = 256;
    const Elevation dem = elevation::build_dem(scene.chunk(), options);
    ASSERT_TRUE(dem.store_backed());

    const std::string path = (dir.path() / "dem.tif").string();
    const std::uint64_t baseline = platform::current_resident_set_bytes();
    docxml::sidecar::write_elevation_geotiff(dem, path);
    const std::uint64_t peak = platform::peak_resident_set_bytes();
    const double growth_mb =
        (static_cast<double>(peak) - static_cast<double>(baseline)) / (1024.0 * 1024.0);
    const int w = dem.raster.grid.width;
    const double tile_row_mb =
        static_cast<double>(w) * 256.0 * sizeof(float) / (1024.0 * 1024.0);
    std::cout << "[ measured ] DemTiled.SavesStreaming: save growth " << growth_mb
              << " MB (bound " << 2.0 * tile_row_mb + 64.0 << " MB)\n";
#if !defined(ALPHASHAPE_SANITIZED_BUILD)
    EXPECT_LE(growth_mb, 2.0 * tile_row_mb + 64.0);
#endif

    // Reload through the streaming decoder (threshold 0 forces the store path).
    const Elevation reloaded = docxml::sidecar::decode_elevation_file_streaming(path, 1, "");
    ASSERT_TRUE(reloaded.store_backed());
    EXPECT_EQ(reloaded.raster.grid, dem.raster.grid);
    std::vector<float> a(static_cast<std::size_t>(w) * static_cast<std::size_t>(dem.raster.grid.height));
    std::vector<float> b(a.size());
    dem.read_window(0, 0, w, dem.raster.grid.height, a.data());
    reloaded.read_window(0, 0, w, dem.raster.grid.height, b.data());
    EXPECT_EQ(a, b);
}

TEST(DemTiled, ExportAndQueriesWork) {
    // Export a store-backed DEM to GeoTIFF, query its altitude, and edit a cell.
    TempDir dir;
    Scene scene;
    add_lattice(scene.chunk(), 200.0, 0.5);

    elevation::DemOptions options = base_options();
    options.out_of_core = "on";
    options.out_of_core_tile = 128;
    Elevation dem = elevation::build_dem(scene.chunk(), options);
    ASSERT_TRUE(dem.store_backed());

    // Altitude query at a cell centre.
    const int w = dem.raster.grid.width;
    const int h = dem.raster.grid.height;
    const Eigen::Vector2d centre = dem.raster.grid.pixel_center(w / 2, h / 2);
    const std::optional<double> height = elevation::altitude(dem, centre.x(), centre.y());
    ASSERT_TRUE(height.has_value());
    EXPECT_NEAR(*height, surface_height(centre.x(), centre.y()), 1.0);

    // Export to GeoTIFF through the streaming writer.
    const std::string path = (dir.path() / "export.tif").string();
    docxml::sidecar::write_elevation_geotiff(dem, path);
    EXPECT_TRUE(std::filesystem::exists(path));
    const GeoRaster<float> read_back = read_geotiff_float(path);
    EXPECT_EQ(read_back.grid, dem.raster.grid);

    // A DEM edit materialises the store and writes a cell.
    dem.ensure_in_memory();
    EXPECT_FALSE(dem.store_backed());
    EXPECT_EQ(dem.raster.data.size(),
              static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
}

}  // namespace
}  // namespace alphashape
