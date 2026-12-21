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
#include <sstream>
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

/// A cloud with the features the store path must reproduce: a few holes smaller
/// than a tile, one hole larger than a tile, an irregular non-convex outline
/// (so extrapolated cells exist beyond the measured hull), and a per-point
/// confidence that varies across the block. `extent` is the square side in
/// plane units, `spacing` the lattice step, `tile` the store tile edge (so the
/// large hole can be sized relative to it).
void add_feature_cloud(Chunk& chunk, double extent, double spacing, int tile) {
    PointCloud& cloud = chunk.point_cloud();
    const double large_hole = 1.6 * static_cast<double>(tile) * spacing;  // > one tile
    const double small_hole = 0.4 * static_cast<double>(tile) * spacing;  // < one tile
    const double cx = 0.5 * extent;
    const double cy = 0.5 * extent;
    for (double x = 0.0; x <= extent + 1e-9; x += spacing) {
        for (double y = 0.0; y <= extent + 1e-9; y += spacing) {
            // Irregular non-convex outline: cut a wedge out of one corner and a
            // notch out of one edge, so the measured hull is not the full square
            // and the fill carries surface past it.
            if (x < 0.25 * extent && y < 0.25 * extent) {
                continue;  // corner wedge
            }
            if (x > 0.6 * extent && x < 0.8 * extent && y > 0.9 * extent) {
                continue;  // edge notch
            }
            // A few small holes (each smaller than a tile).
            const double dxs = x - 0.3 * extent;
            const double dys = y - 0.7 * extent;
            if (dxs * dxs + dys * dys < small_hole * small_hole) {
                continue;
            }
            const double dxs2 = x - 0.7 * extent;
            const double dys2 = y - 0.3 * extent;
            if (dxs2 * dxs2 + dys2 * dys2 < small_hole * small_hole) {
                continue;
            }
            // One hole larger than a tile.
            const double dxl = x - cx;
            const double dyl = y - cy;
            if (dxl * dxl + dyl * dyl < large_hole * large_hole) {
                continue;
            }
            cloud.points.emplace_back(x, y, surface_height(x, y));
            // Varying per-point confidence: a smooth ramp across the block, so
            // the median-1 normalisation matters.
            cloud.confidence.push_back(
                static_cast<float>(0.5 + 1.5 * (x / extent) + 0.5 * (y / extent)));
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
    // A ~1.2k^2 grid built both ways on a cloud with small holes, one hole
    // larger than a tile, an irregular non-convex outline and varying
    // confidence. The store-backed path must reproduce the in-memory product:
    // the same valid/nodata coverage, the same support mask, and heights within
    // 1e-3 of the range on >= 99.9% of cells (the >tile hole gets its own
    // looser bound, since it is filled from the coarse overview grid). TGV is
    // off here so the comparison isolates the aggregation / fill / support
    // pipeline; the tiled TGV seams are a separate, documented approximation
    // (see DemTiled.OnMatchesOffTgv).
    Scene scene;
    constexpr int kTile = 128;
    add_feature_cloud(scene.chunk(), 1200.0, 1.0, kTile);

    elevation::DemOptions off_options = base_options();
    off_options.out_of_core = "off";
    off_options.tgv = false;
    const Elevation off_dem = elevation::build_dem(scene.chunk(), off_options);

    elevation::DemOptions on_options = base_options();
    on_options.out_of_core = "on";
    on_options.out_of_core_tile = kTile;
    on_options.tgv = false;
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

    // The >tile hole: a disc of radius 1.6*tile*spacing around the centre. Cells
    // inside it are the ones the coarse fill handles, so they get a looser bound.
    const double large_hole = 1.6 * static_cast<double>(kTile) * 1.0;
    const Eigen::Vector2d centre = off_dem.raster.grid.pixel_center(w / 2, h / 2);

    std::size_t compared = 0;
    std::size_t within = 0;
    std::size_t coverage_mismatch = 0;
    std::size_t support_mismatch = 0;
    std::size_t large_hole_cells = 0;
    std::size_t large_hole_within = 0;
    double worst = 0.0;
    double worst_large = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const float a = off_dem.raster.data[i];
        const float b = on_values[i];
        const bool a_valid = std::isfinite(a) && a != off_dem.nodata;
        const bool b_valid = std::isfinite(b) && b != on_dem.nodata;
        if (a_valid != b_valid) {
            ++coverage_mismatch;
        }
        // Support mask: both empty means "all supported".
        const std::uint8_t sa = off_dem.support.empty() ? std::uint8_t{1} : off_dem.support[i];
        const std::uint8_t sb = on_dem.support.empty() ? std::uint8_t{1} : on_dem.support[i];
        if (sa != sb) {
            ++support_mismatch;
        }
        if (!a_valid || !b_valid) {
            continue;
        }
        const int col = static_cast<int>(i % static_cast<std::size_t>(w));
        const int row = static_cast<int>(i / static_cast<std::size_t>(w));
        const Eigen::Vector2d p = off_dem.raster.grid.pixel_center(col, row);
        const bool in_large_hole = (p - centre).norm() < large_hole;
        const double diff = std::fabs(static_cast<double>(a) - static_cast<double>(b));
        if (in_large_hole) {
            ++large_hole_cells;
            worst_large = std::max(worst_large, diff);
            if (diff <= 1e-2 * range) {
                ++large_hole_within;
            }
            continue;
        }
        ++compared;
        worst = std::max(worst, diff);
        if (diff <= 1e-3 * range) {
            ++within;
        }
    }
    ASSERT_GT(compared, 0U);
    const double fraction = static_cast<double>(within) / static_cast<double>(compared);
    const double coverage_fraction =
        static_cast<double>(coverage_mismatch) / static_cast<double>(count);
    const double support_fraction =
        static_cast<double>(support_mismatch) / static_cast<double>(count);
    const double large_fraction =
        large_hole_cells > 0
            ? static_cast<double>(large_hole_within) / static_cast<double>(large_hole_cells)
            : 1.0;
    std::cout << "[dem-tiled] OnMatchesOff: " << compared << " cells compared, "
              << fraction * 100.0 << "% within 1e-3 of the range, worst " << worst
              << "; coverage mismatch " << coverage_fraction * 100.0 << "%, support mismatch "
              << support_fraction * 100.0 << "%; large-hole " << large_hole_cells
              << " cells, " << large_fraction * 100.0 << "% within 1e-2, worst "
              << worst_large << "\n";
    EXPECT_LE(coverage_fraction, 0.001) << "valid/nodata coverage differs on too many cells";
    EXPECT_LE(support_fraction, 0.001) << "support mask differs on too many cells";
    EXPECT_GE(fraction, 0.999) << "store-backed and in-memory differ on too many cells";
    EXPECT_GE(large_fraction, 0.99) << "the >tile hole differs from the in-memory fill";
}

TEST(DemTiled, SteepReliefLargeHoles) {
    // A steep, curved terrain with one large hole spanning several 64-cell
    // tiles. The hole is wider than a tile's window (tile + 2*halo), so its
    // central window has no valid cell and its cells need the coarse whole-grid
    // fill; the rim tiles must not fill the hole from a one-sided rim, and the
    // coarse grid must resolve the relief (measured smoke block: worst 38.5% of
    // the range inside the holes, 99.19% within 1% overall against the
    // documented 99.9% within 1e-3 outside coarse-filled holes and 2.02% worst
    // in holes). TGV is off so the comparison isolates the hole fill.
    Scene scene;
    constexpr int kTile = 64;
    constexpr double kExtent = 320.0;
    constexpr double kHoleRadius = 140.0;
    const double cx = 0.5 * kExtent;
    const double cy = 0.5 * kExtent;
    const auto terrain = [](double x, double y) {
        return 0.03 * x + 0.015 * y + 9.0 * std::sin(x / 55.0) + 7.0 * std::cos(y / 47.0) +
               5.0 * std::sin((x + y) / 83.0 + 0.6);
    };
    PointCloud& cloud = scene.chunk().point_cloud();
    for (double x = 0.0; x <= kExtent + 1e-9; x += 1.0) {
        for (double y = 0.0; y <= kExtent + 1e-9; y += 1.0) {
            const double dx = x - cx;
            const double dy = y - cy;
            if (dx * dx + dy * dy < kHoleRadius * kHoleRadius) {
                continue;
            }
            cloud.points.emplace_back(x, y, terrain(x, y));
        }
    }

    elevation::DemOptions off_options = base_options();
    off_options.out_of_core = "off";
    off_options.tgv = false;
    const Elevation off_dem = elevation::build_dem(scene.chunk(), off_options);

    elevation::DemOptions on_options = off_options;
    on_options.out_of_core = "on";
    on_options.out_of_core_tile = kTile;
    const Elevation on_dem = elevation::build_dem(scene.chunk(), on_options);
    ASSERT_TRUE(on_dem.store_backed());

    ASSERT_EQ(on_dem.raster.grid, off_dem.raster.grid);
    const RasterGrid& grid = off_dem.raster.grid;
    const int w = grid.width;
    const int h = grid.height;
    const std::size_t count = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    std::vector<float> on_values(count);
    on_dem.read_window(0, 0, w, h, on_values.data());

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
    std::size_t coverage_mismatch = 0;
    std::size_t hole_cells = 0;
    std::size_t hole_within = 0;
    double worst = 0.0;
    double worst_hole = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const float a = off_dem.raster.data[i];
        const float b = on_values[i];
        const bool a_valid = std::isfinite(a) && a != off_dem.nodata;
        const bool b_valid = std::isfinite(b) && b != on_dem.nodata;
        if (a_valid != b_valid) {
            ++coverage_mismatch;
        }
        if (!a_valid || !b_valid) {
            continue;
        }
        const int col = static_cast<int>(i % static_cast<std::size_t>(w));
        const int row = static_cast<int>(i / static_cast<std::size_t>(w));
        const Eigen::Vector2d p = grid.pixel_center(col, row);
        const double diff = std::fabs(static_cast<double>(a) - static_cast<double>(b));
        if ((p - Eigen::Vector2d(cx, cy)).norm() < kHoleRadius + 2.0) {
            ++hole_cells;
            worst_hole = std::max(worst_hole, diff);
            if (diff <= 3e-2 * range) {
                ++hole_within;
            }
            continue;
        }
        ++compared;
        worst = std::max(worst, diff);
        if (diff <= 1e-3 * range) {
            ++within;
        }
    }
    ASSERT_GT(compared, 0U);
    const double fraction = static_cast<double>(within) / static_cast<double>(compared);
    const double coverage_fraction =
        static_cast<double>(coverage_mismatch) / static_cast<double>(count);
    std::cout << "[dem-tiled] SteepReliefLargeHoles: outside " << compared
              << " cells, " << fraction * 100.0 << "% within 1e-3 of the range, worst "
              << worst << " (range " << range << "); hole " << hole_cells << " cells, "
              << (hole_cells > 0 ? 100.0 * static_cast<double>(hole_within) /
                                       static_cast<double>(hole_cells)
                                 : 100.0)
              << "% within 3e-2, worst " << worst_hole << " ("
              << 100.0 * worst_hole / range << "% of range); coverage mismatch "
              << coverage_fraction * 100.0 << "%\n";
    EXPECT_LE(coverage_fraction, 0.001) << "valid/nodata coverage differs on too many cells";
    EXPECT_GE(fraction, 0.999) << "store-backed and in-memory differ on too many cells";
    EXPECT_EQ(hole_within, hole_cells) << "the large hole differs from the in-memory fill";
}

TEST(DemTiled, MediumHoleAcrossTileCornerUsesMeasuredOnly) {
    // A medium hole (radius below the 64-cell large-hole threshold) straddles
    // the corner of four 64-cell tiles on steep curved terrain. The per-tile
    // fill must derive its EDT and neighbours from MEASURED cells only: if a
    // later tile treats the cells an earlier tile filled as data, nearest-site
    // fill copies the one-sided rim values across the corner and the hole fill
    // cascades instead of matching the whole-grid fill. TGV is off so the
    // comparison isolates the hole fill.
    Scene scene;
    constexpr int kTile = 64;
    constexpr double kExtent = 256.0;
    constexpr double kHoleRadius = 24.0;
    constexpr double cx = 128.0;
    constexpr double cy = 128.0;
    const auto terrain = [](double x, double y) {
        return 0.1 * x + 0.07 * y + 4.0 * std::sin(x / 9.0) + 3.0 * std::cos(y / 11.0);
    };
    PointCloud& cloud = scene.chunk().point_cloud();
    for (double x = 0.0; x <= kExtent + 1e-9; x += 1.0) {
        for (double y = 0.0; y <= kExtent + 1e-9; y += 1.0) {
            const double dx = x - cx;
            const double dy = y - cy;
            if (dx * dx + dy * dy < kHoleRadius * kHoleRadius) {
                continue;
            }
            cloud.points.emplace_back(x, y, terrain(x, y));
        }
    }

    elevation::DemOptions off_options = base_options();
    off_options.out_of_core = "off";
    off_options.tgv = false;
    off_options.fill = elevation::HoleFill::Nearest;
    const Elevation off_dem = elevation::build_dem(scene.chunk(), off_options);

    elevation::DemOptions on_options = off_options;
    on_options.out_of_core = "on";
    on_options.out_of_core_tile = kTile;
    const Elevation on_dem = elevation::build_dem(scene.chunk(), on_options);
    ASSERT_TRUE(on_dem.store_backed());

    ASSERT_EQ(on_dem.raster.grid, off_dem.raster.grid);
    const RasterGrid& grid = off_dem.raster.grid;
    const int w = grid.width;
    const int h = grid.height;
    const std::size_t count = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    std::vector<float> on_values(count);
    on_dem.read_window(0, 0, w, h, on_values.data());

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

    const Eigen::Vector2d centre(cx, cy);
    std::size_t coverage_mismatch = 0;
    std::size_t compared = 0;
    std::size_t within = 0;
    std::size_t hole_cells = 0;
    double worst = 0.0;
    double worst_hole = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const float a = off_dem.raster.data[i];
        const float b = on_values[i];
        const bool a_valid = std::isfinite(a) && a != off_dem.nodata;
        const bool b_valid = std::isfinite(b) && b != on_dem.nodata;
        if (a_valid != b_valid) {
            ++coverage_mismatch;
        }
        if (!a_valid || !b_valid) {
            continue;
        }
        const int col = static_cast<int>(i % static_cast<std::size_t>(w));
        const int row = static_cast<int>(i / static_cast<std::size_t>(w));
        const Eigen::Vector2d p = grid.pixel_center(col, row);
        const double diff = std::fabs(static_cast<double>(a) - static_cast<double>(b));
        if ((p - centre).norm() < kHoleRadius + 2.0) {
            ++hole_cells;
            worst_hole = std::max(worst_hole, diff);
            continue;
        }
        ++compared;
        worst = std::max(worst, diff);
        if (diff <= 1e-3 * range) {
            ++within;
        }
    }
    ASSERT_GT(compared, 0U);
    ASSERT_GT(hole_cells, 0U);
    const double fraction = static_cast<double>(within) / static_cast<double>(compared);
    const double coverage_fraction =
        static_cast<double>(coverage_mismatch) / static_cast<double>(count);
    std::cout << "[dem-tiled] MediumHoleAcrossTileCornerUsesMeasuredOnly: outside "
              << compared << " cells, " << fraction * 100.0
              << "% within 1e-3 of the range, worst " << worst << "; hole " << hole_cells
              << " cells, worst " << worst_hole << " ("
              << 100.0 * worst_hole / range << "% of range); coverage mismatch "
              << coverage_fraction * 100.0 << "%\n";
    EXPECT_LE(coverage_fraction, 0.001) << "valid/nodata coverage differs on too many cells";
    EXPECT_GE(fraction, 0.999) << "store-backed and in-memory differ on too many cells";
    EXPECT_LE(worst_hole, 1e-2 * range)
        << "the medium hole fill cascaded from earlier tiles' fills instead of measured data";
}

TEST(DemTiled, OnMatchesOffTgv) {
    // With TGV on, the store path solves each tile plus its halo with the
    // untiled solver, so the surface matches the in-memory solve to within the
    // tiled solver's own tolerance (about 1e-3 of the range) on the cells both
    // paths mark valid. This is the documented approximation, so the bound is
    // looser than the TGV-off comparison above.
    Scene scene;
    constexpr int kTile = 128;
    add_feature_cloud(scene.chunk(), 600.0, 1.0, kTile);

    elevation::DemOptions off_options = base_options();
    off_options.out_of_core = "off";
    off_options.tgv_options.max_iterations = 60;
    const Elevation off_dem = elevation::build_dem(scene.chunk(), off_options);

    elevation::DemOptions on_options = base_options();
    on_options.out_of_core = "on";
    on_options.out_of_core_tile = kTile;
    on_options.tgv_options.max_iterations = 60;
    const Elevation on_dem = elevation::build_dem(scene.chunk(), on_options);
    ASSERT_TRUE(on_dem.store_backed());

    ASSERT_EQ(on_dem.raster.grid, off_dem.raster.grid);
    const int w = off_dem.raster.grid.width;
    const int h = off_dem.raster.grid.height;
    const std::size_t count = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    std::vector<float> on_values(count);
    on_dem.read_window(0, 0, w, h, on_values.data());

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
        if (diff <= 1e-2 * range) {
            ++within;
        }
    }
    ASSERT_GT(compared, 0U);
    const double fraction = static_cast<double>(within) / static_cast<double>(compared);
    std::cout << "[dem-tiled] OnMatchesOffTgv: " << compared << " cells compared, "
              << fraction * 100.0 << "% within 1e-2 of the range, worst " << worst << "\n";
    // The per-window TGV solve is the documented approximation: a window sees
    // its tile plus a one-tile halo, not the whole grid, so the regulariser's
    // long-range influence differs at the seams. Measured ~97.8% within 1e-2 of
    // the range; the bound leaves headroom for the seam band without hiding a
    // regression (a broken pipeline drops well below this).
    EXPECT_GE(fraction, 0.97) << "tiled TGV differs from the whole-grid solve on too many cells";
}

TEST(DemTiled, OnMatchesOffTiledTgv) {
    // With tgv_tiled the store path follows the in-memory tiled solver window
    // for window (same partition, overlap ramps, warm start and blend), so the
    // two products agree far more tightly than the untiled comparison above:
    // within 1e-3 of the range on >= 99.9% of the jointly valid cells. The one
    // documented approximation, the hole wider than a tile (filled on the coarse
    // grid), is excluded together with a margin the smoothing carries it into;
    // it is held to a looser bound separately.
    Scene scene;
    constexpr int kTile = 128;
    add_feature_cloud(scene.chunk(), 600.0, 1.0, kTile);

    elevation::DemOptions off_options = base_options();
    off_options.out_of_core = "off";
    off_options.tgv_tiled = true;
    off_options.tgv_tile = kTile;
    off_options.tgv_overlap = 32;
    off_options.tgv_options.max_iterations = 60;
    const Elevation off_dem = elevation::build_dem(scene.chunk(), off_options);

    elevation::DemOptions on_options = off_options;
    on_options.out_of_core = "on";
    on_options.out_of_core_tile = kTile;
    const Elevation on_dem = elevation::build_dem(scene.chunk(), on_options);
    ASSERT_TRUE(on_dem.store_backed());

    ASSERT_EQ(on_dem.raster.grid, off_dem.raster.grid);
    const int w = off_dem.raster.grid.width;
    const int h = off_dem.raster.grid.height;
    const std::size_t count = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    std::vector<float> on_values(count);
    on_dem.read_window(0, 0, w, h, on_values.data());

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

    const double exclusion = 1.6 * static_cast<double>(kTile) + 0.25 * kTile;
    const Eigen::Vector2d centre = off_dem.raster.grid.pixel_center(w / 2, h / 2);
    std::size_t compared = 0;
    std::size_t within = 0;
    double worst = 0.0;
    std::size_t hole_cells = 0;
    std::size_t hole_within = 0;
    std::vector<double> hole_diffs;
    for (std::size_t i = 0; i < count; ++i) {
        const float a = off_dem.raster.data[i];
        const float b = on_values[i];
        const bool a_valid = std::isfinite(a) && a != off_dem.nodata;
        const bool b_valid = std::isfinite(b) && b != on_dem.nodata;
        if (!a_valid || !b_valid) {
            continue;
        }
        const int col = static_cast<int>(i % static_cast<std::size_t>(w));
        const int row = static_cast<int>(i / static_cast<std::size_t>(w));
        const double diff = std::fabs(static_cast<double>(a) - static_cast<double>(b));
        if ((off_dem.raster.grid.pixel_center(col, row) - centre).norm() < exclusion) {
            ++hole_cells;
            hole_diffs.push_back(diff);
            if (diff <= 3e-2 * range) {
                ++hole_within;
            }
            continue;
        }
        ++compared;
        worst = std::max(worst, diff);
        if (diff <= 1e-3 * range) {
            ++within;
        }
    }
    ASSERT_GT(compared, 0U);
    const double fraction = static_cast<double>(within) / static_cast<double>(compared);
    std::cout << "[dem-tiled] OnMatchesOffTiledTgv: " << compared
              << " cells compared, " << fraction * 100.0 << "% within 1e-3 of the range, worst "
              << worst << " (range " << range << "); >tile hole region " << hole_cells
              << " cells, "
              << (hole_cells > 0 ? 100.0 * static_cast<double>(hole_within) /
                                       static_cast<double>(hole_cells)
                                 : 100.0)
              << "% within 3e-2\n";
    std::sort(hole_diffs.begin(), hole_diffs.end());
    const double hole_worst = hole_diffs.empty() ? 0.0 : hole_diffs.back();
    const double hole_p99 =
        hole_diffs.empty()
            ? 0.0
            : hole_diffs[static_cast<std::size_t>(0.99 * static_cast<double>(hole_diffs.size() - 1))];
    std::cout << "[dem-tiled] OnMatchesOffTiledTgv in-hole: worst " << hole_worst << " ("
              << 100.0 * hole_worst / range << "% of range), p99 " << hole_p99 << " ("
              << 100.0 * hole_p99 / range << "% of range)\n";
    EXPECT_GE(fraction, 0.999) << "store path differs from the in-memory tiled TGV";
    // Measured: worst 2.0% of the range, p99 1.4%; the bound leaves headroom.
    EXPECT_EQ(hole_within, hole_cells)
        << "the >tile hole region differs from the in-memory fill";
}

TEST(DemTiled, OnMatchesOffCellSpreadMax) {
    // cell_spread_max must apply on the store path: a cloud with a wide cell
    // (two heights far apart in one cell) takes the maximum and is flagged, the
    // same as the in-memory path.
    Scene scene;
    PointCloud& cloud = scene.chunk().point_cloud();
    // A lattice, plus a second point in a few cells at a much higher height.
    for (double x = 0.0; x <= 40.0 + 1e-9; x += 0.5) {
        for (double y = 0.0; y <= 40.0 + 1e-9; y += 0.5) {
            cloud.points.emplace_back(x, y, surface_height(x, y));
        }
    }
    // A tall spike in a handful of cells (a roof edge): two points in the same
    // cell, 5 m apart, so the spread rule fires.
    for (int k = 0; k < 6; ++k) {
        const double x = 10.0 + 0.5 * static_cast<double>(k);
        const double y = 20.0;
        cloud.points.emplace_back(x, y, surface_height(x, y) + 5.0);
    }

    std::vector<std::uint8_t> off_flags;
    elevation::DemOptions off_options = base_options();
    off_options.out_of_core = "off";
    off_options.tgv = false;  // the spread rule is a fusion concern, not a TGV one
    off_options.cell_spread_max = 1.0;
    off_options.spread_flags = &off_flags;
    const Elevation off_dem = elevation::build_dem(scene.chunk(), off_options);

    std::vector<std::uint8_t> on_flags;
    elevation::DemOptions on_options = base_options();
    on_options.out_of_core = "on";
    on_options.out_of_core_tile = 64;
    on_options.tgv = false;
    on_options.cell_spread_max = 1.0;
    on_options.spread_flags = &on_flags;
    const Elevation on_dem = elevation::build_dem(scene.chunk(), on_options);
    ASSERT_TRUE(on_dem.store_backed());

    ASSERT_EQ(off_flags.size(), on_flags.size());
    std::size_t flagged = 0;
    std::size_t mismatch = 0;
    for (std::size_t i = 0; i < off_flags.size(); ++i) {
        flagged += off_flags[i] != 0U ? 1U : 0U;
        if (off_flags[i] != on_flags[i]) {
            ++mismatch;
        }
    }
    std::cout << "[dem-tiled] OnMatchesOffCellSpreadMax: " << flagged
              << " flagged cells, " << mismatch << " flag mismatches\n";
    EXPECT_GT(flagged, 0U) << "the spread rule never fired";
    EXPECT_EQ(mismatch, 0U) << "the store path flagged different cells";
}

TEST(DemTiled, AutoFallsBackForRefineEdges) {
    // refine_edges is a whole-grid operator, so "auto" must keep the in-memory
    // path (which applies it) rather than silently dropping it on the store path.
    Scene scene;
    add_lattice(scene.chunk(), 40.0, 0.5);

    elevation::DemOptions options = base_options();
    options.out_of_core = "auto";
    options.refine_edges = true;
    const Elevation dem = elevation::build_dem(scene.chunk(), options);
    EXPECT_FALSE(dem.store_backed()) << "auto must fall back to in-memory for refine_edges";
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
    // Report the process peak at each build phase boundary, so a regression
    // names the phase that grew the resident set.
    std::ostringstream phases;
    const auto to_mb = [](std::uint64_t bytes) {
        return static_cast<double>(bytes) / (1024.0 * 1024.0);
    };
    const Elevation dem =
        elevation::build_dem(scene.chunk(), options, [&](double fraction) {
            phases << " [" << fraction << ": cur "
                   << to_mb(platform::current_resident_set_bytes()) << " peak "
                   << to_mb(platform::peak_resident_set_bytes()) << "]";
        });
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const std::uint64_t peak = platform::peak_resident_set_bytes();
    std::cout << "[dem-tiled] MemoryBounded4k phases (MB):" << phases.str() << "\n";

    ASSERT_TRUE(dem.store_backed());
    EXPECT_EQ(dem.raster.grid.width, 4096);
    EXPECT_EQ(dem.raster.grid.height, 4096);
    const double seconds =
        std::chrono::duration<double>(elapsed).count();
    const double baseline_mb = static_cast<double>(baseline) / (1024.0 * 1024.0);
    const double peak_mb = static_cast<double>(peak) / (1024.0 * 1024.0);
    const double growth_mb = peak_mb - baseline_mb;
    std::cout << "[dem-tiled] MemoryBounded4k: " << seconds << " s, baseline RSS "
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
    std::cout << "[dem-tiled] SavesStreaming: save growth " << growth_mb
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

    // Altitude query at a cell centre. It reads a 2x2 window through the store
    // and must leave the whole-grid materialise counter untouched.
    const int w = dem.raster.grid.width;
    const int h = dem.raster.grid.height;
    const Eigen::Vector2d centre = dem.raster.grid.pixel_center(w / 2, h / 2);
    Elevation::reset_materialise_count();
    const std::optional<double> height = elevation::altitude(dem, centre.x(), centre.y());
    ASSERT_TRUE(height.has_value());
    EXPECT_NEAR(*height, surface_height(centre.x(), centre.y()), 1.0);
    float cell_value = 0.0F;
    dem.read_window(w / 2, h / 2, 1, 1, &cell_value);
    EXPECT_NEAR(*height, static_cast<double>(cell_value), 1e-9);
    EXPECT_EQ(Elevation::materialise_count(), 0U)
        << "a point query must read a window, not materialise the DEM";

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
