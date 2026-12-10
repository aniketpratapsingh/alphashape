// test_dem_tgv_tiled.cpp -- tiled TGV^2 smoothing: exact equality when one tile
// covers the grid, agreement with the untiled solve (within a stated tolerance)
// otherwise, seam invisibility on an affine surface, bounded memory on a 4k x 4k
// grid, and the BuildDem opt-in.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/platform/memory.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/elevation/build_dem_task.hpp"
#include "common/algorithm/elevation/dem_builder.hpp"
#include "common/algorithm/elevation/tgv_denoise.hpp"
#include "common/algorithm/elevation/tgv_tiled.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"

namespace alphashape {
namespace {

using elevation::TgvOptions;
using elevation::TgvTileOptions;

/// Deterministic noise in [-1, 1) from a 32-bit integer hash (no RNG state).
double hash_noise(std::uint32_t x, std::uint32_t y) {
    std::uint32_t h = x * 374761393U + y * 668265263U + 1442695041U;
    h = (h ^ (h >> 13U)) * 1274126177U;
    h ^= h >> 16U;
    return static_cast<double>(h) / 2147483648.0 - 1.0;
}

struct Field {
    int width = 0;
    int height = 0;
    std::vector<float> f;
    std::vector<float> confidence;
};

/// A gently curved surface (heights in cell units) with optional noise and a
/// block of unobserved cells.
Field make_field(int width, int height, double noise, bool with_hole) {
    Field field;
    field.width = width;
    field.height = height;
    const std::size_t n = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    field.f.assign(n, 0.0F);
    field.confidence.assign(n, 1.0F);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const double fx = static_cast<double>(x);
            const double fy = static_cast<double>(y);
            const double surface = 0.05 * fx + 0.03 * fy +
                                   2.0 * std::exp(-((fx - 0.5 * width) * (fx - 0.5 * width) +
                                                    (fy - 0.5 * height) * (fy - 0.5 * height)) /
                                                  (2.0 * 400.0));
            const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                                  static_cast<std::size_t>(x);
            field.f[i] = static_cast<float>(
                surface + noise * hash_noise(static_cast<std::uint32_t>(x),
                                             static_cast<std::uint32_t>(y)));
            if (with_hole && x >= width / 3 && x < width / 3 + 12 && y >= height / 2 &&
                y < height / 2 + 12) {
                field.confidence[i] = 0.0F;
            }
        }
    }
    return field;
}

double range_of(const std::vector<float>& v) {
    const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
    return static_cast<double>(*hi) - static_cast<double>(*lo);
}

double max_difference(const std::vector<float>& a, const std::vector<float>& b) {
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return worst;
}

TgvOptions solver_options() {
    TgvOptions options;
    options.alpha1 = 0.2;
    options.alpha0 = 0.4;
    options.max_iterations = 400;
    return options;
}

TEST(DemTgvTiled, ExactWhenOneTileCoversTheGrid) {
    const Field field = make_field(100, 90, 0.05, true);
    const TgvOptions options = solver_options();
    std::vector<float> untiled;
    elevation::tgv2_denoise(field.width, field.height, field.f, field.confidence, untiled, options);
    TgvTileOptions tiles;
    tiles.tile = 128;
    EXPECT_FALSE(elevation::tgv_needs_tiling(field.width, field.height, tiles));
    std::vector<float> tiled;
    elevation::tgv2_denoise_tiled(field.width, field.height, field.f, field.confidence, tiled,
                                  options, tiles);
    ASSERT_EQ(tiled.size(), untiled.size());
    EXPECT_EQ(tiled, untiled);  // byte-identical

    // The edge case: the tile is exactly as large as the grid.
    tiles.tile = 100;
    tiles.overlap = 16;
    std::vector<float> exact;
    elevation::tgv2_denoise_tiled(field.width, field.height, field.f, field.confidence, exact,
                                  options, tiles);
    EXPECT_EQ(exact, untiled);
}

TEST(DemTgvTiled, MatchesUntiled) {
    // 150 x 140 grid, 128-cell tiles with a 64-cell overlap: a 2 x 2 tile layout
    // whose blend ramp spans the whole core. The design bound is 1e-3 of the
    // range. Two things bring the tiled result under it: the wide overlap makes
    // the seam blend invisible, and observed cells start from their own data
    // (not the coarse field), so each tile's convex solve reaches the untiled
    // minimum. Measured on CI: see the printed value.
    const Field field = make_field(150, 140, 0.02, true);
    const TgvOptions options = solver_options();
    std::vector<float> untiled;
    elevation::tgv2_denoise(field.width, field.height, field.f, field.confidence, untiled, options);
    TgvTileOptions tiles;
    tiles.tile = 128;
    tiles.overlap = 64;
    EXPECT_TRUE(elevation::tgv_needs_tiling(field.width, field.height, tiles));
    std::vector<float> tiled;
    const elevation::TgvResult result = elevation::tgv2_denoise_tiled(
        field.width, field.height, field.f, field.confidence, tiled, options, tiles);
    ASSERT_EQ(tiled.size(), untiled.size());
    EXPECT_GT(result.iterations, 0);
    for (const float v : tiled) {
        ASSERT_TRUE(std::isfinite(v));
    }
    const double relative = max_difference(tiled, untiled) / range_of(untiled);
    EXPECT_LE(relative, 1e-3) << "tiled and untiled differ by " << relative << " of the range";

    // Without the coarse solve, a tile with no observation at all starts from
    // the mean height instead of the coarse field. This fixture's hole lies
    // inside an observed tile, so both paths agree here; the bound is a guard
    // for the fully-unobserved-tile path (see UnobservedTileAndValidation).
    // Measured on CI: see the printed value.
    tiles.coarse_solve = false;
    std::vector<float> cold;
    elevation::tgv2_denoise_tiled(field.width, field.height, field.f, field.confidence, cold,
                                  options, tiles);
    const double cold_relative = max_difference(cold, untiled) / range_of(untiled);
    std::cout << "[ measured ] tiled vs untiled, 128/64 on 150x140: warm " << relative
              << ", cold " << cold_relative << " of the range\n";
    EXPECT_LE(cold_relative, 5e-3) << "cold tiled and untiled differ by " << cold_relative
                                   << " of the range";
}

TEST(DemTgvTiled, FeatherInvisibleOnAffineSurface) {
    // An exactly affine, noiseless surface is reproduced by every tile, so the
    // blend must not leave a seam.
    Field field;
    field.width = 150;
    field.height = 140;
    const std::size_t n = static_cast<std::size_t>(field.width) * static_cast<std::size_t>(field.height);
    field.f.assign(n, 0.0F);
    field.confidence.assign(n, 1.0F);
    for (int y = 0; y < field.height; ++y) {
        for (int x = 0; x < field.width; ++x) {
            field.f[static_cast<std::size_t>(y) * static_cast<std::size_t>(field.width) +
                    static_cast<std::size_t>(x)] =
                static_cast<float>(0.2 * static_cast<double>(x) + 0.1 * static_cast<double>(y));
        }
    }
    const TgvOptions options = solver_options();
    std::vector<float> untiled;
    elevation::tgv2_denoise(field.width, field.height, field.f, field.confidence, untiled, options);
    TgvTileOptions tiles;
    tiles.tile = 64;
    tiles.overlap = 16;
    std::vector<float> tiled;
    elevation::tgv2_denoise_tiled(field.width, field.height, field.f, field.confidence, tiled,
                                  options, tiles);
    EXPECT_LE(max_difference(tiled, untiled) / range_of(field.f), 1e-4);
}

TEST(DemTgvTiled, UnobservedTileAndValidation) {
    // A block of zero confidence wider than a whole tile still yields a finite
    // surface (the tile keeps its coarse warm start).
    Field field = make_field(100, 100, 0.02, false);
    for (int y = 20; y < 80; ++y) {
        for (int x = 20; x < 80; ++x) {
            field.confidence[static_cast<std::size_t>(y) * 100U + static_cast<std::size_t>(x)] = 0.0F;
        }
    }
    TgvTileOptions tiles;
    tiles.tile = 32;
    tiles.overlap = 8;
    std::vector<float> u;
    elevation::tgv2_denoise_tiled(100, 100, field.f, field.confidence, u, solver_options(), tiles);
    ASSERT_EQ(u.size(), 10000U);
    for (const float v : u) {
        ASSERT_TRUE(std::isfinite(v));
    }

    std::vector<float> none;
    const std::vector<float> zero(10000, 0.0F);
    EXPECT_THROW(elevation::tgv2_denoise_tiled(100, 100, field.f, zero, none, solver_options(), tiles),
                 alphashape::ValueError);
    TgvTileOptions bad = tiles;
    bad.tile = 8;
    EXPECT_THROW(elevation::tgv2_denoise_tiled(100, 100, field.f, field.confidence, none,
                                               solver_options(), bad),
                 alphashape::ValueError);
    bad = tiles;
    bad.overlap = 17;  // > tile / 2 (tile is 32 here)
    EXPECT_THROW(elevation::tgv2_denoise_tiled(100, 100, field.f, field.confidence, none,
                                               solver_options(), bad),
                 alphashape::ValueError);
    EXPECT_THROW(elevation::tgv2_denoise_tiled(100, 100, std::vector<float>(5), field.confidence, none,
                                               solver_options(), tiles),
                 alphashape::ValueError);
}

TEST(DemTgvTiled, MemoryBounded) {
    // 4096 x 4096 = 16.7 M cells. The untiled solver needs a dozen double
    // fields of this size (> 2 GB); the tiled driver keeps the solver to one
    // 640 x 640 tile (512 core + 2 x 64 overlap), so the solver's own working
    // set stays well under 512 MB. Iterations are cut to 2: the memory profile
    // does not depend on them.
    //
    // The bound is on the *growth* of the process's resident set across the
    // call, not on its absolute peak. Peak RSS is a process-wide high-water
    // mark: it includes the test binary, gtest, and the input vectors this test
    // allocates before the call, none of which the solver owns. Measuring the
    // delta from the resident set taken immediately before the call isolates
    // the solver's own allocation (its tile buffers plus the output grid).
    // gtest_discover_tests runs each test in its own process, so that baseline
    // is the fresh-process footprint rather than another test's leftovers.
    const int size = 4096;
    const std::size_t n = static_cast<std::size_t>(size) * static_cast<std::size_t>(size);
    std::vector<float> f(n);
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            f[static_cast<std::size_t>(y) * static_cast<std::size_t>(size) +
              static_cast<std::size_t>(x)] =
                static_cast<float>(0.01 * static_cast<double>(x) + 0.02 * static_cast<double>(y));
        }
    }
    const std::vector<float> confidence(n, 1.0F);
    std::vector<float> u;
    TgvOptions options = solver_options();
    options.max_iterations = 2;
    TgvTileOptions tiles;  // 512 / 64

    const std::uint64_t baseline = platform::current_resident_set_bytes();
    elevation::tgv2_denoise_tiled(size, size, f, confidence, u, options, tiles);
    const std::uint64_t peak = platform::peak_resident_set_bytes();

    ASSERT_EQ(u.size(), n);
    EXPECT_TRUE(std::isfinite(u[n / 2 + 1000]));
    ASSERT_GT(baseline, 0U) << "the platform cannot report the resident set size";
    ASSERT_GT(peak, 0U) << "the platform cannot report the peak resident set size";
    const double baseline_mb = static_cast<double>(baseline) / (1024.0 * 1024.0);
    const double peak_mb = static_cast<double>(peak) / (1024.0 * 1024.0);
    const double growth_mb = peak_mb - baseline_mb;
    std::cout << "[ measured ] tiled TGV 4096x4096, 512/64: baseline RSS " << baseline_mb
              << " MB, peak RSS " << peak_mb << " MB, growth " << growth_mb << " MB\n";
#if defined(ALPHASHAPE_SANITIZED_BUILD)
    // ASan's redzones and quarantine inflate process RSS by several times, so an
    // absolute bound here would measure the instrumentation, not the solver.
    // The functional assertions above still run; the memory bound is checked in
    // the ordinary build.
    (void)growth_mb;
#else
    EXPECT_LT(growth_mb, 512.0) << "resident set grew by " << growth_mb << " MB (baseline "
                                << baseline_mb << " MB, peak " << peak_mb << " MB)";
#endif
}

// ------------------------------------------------------------- BuildDem ----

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

elevation::DemOptions smoothed_options() {
    elevation::DemOptions options;
    options.source = "point_cloud";
    options.interpolation = "enabled";
    options.resolution = 1.0;
    options.tgv = true;
    return options;
}

TEST(DemTgvTiled, BuildDemIsOptIn) {
    const elevation::DemOptions defaults;
    EXPECT_FALSE(defaults.tgv_tiled);
    Params params = make_params(builtin_registry().require("BuildDem"));
    EXPECT_FALSE(params.get_bool("tgv_tiled"));
    EXPECT_EQ(params.get_int("tgv_tile"), 512);
    EXPECT_EQ(params.get_int("tgv_overlap"), 64);

    Scene scene;
    add_lattice(scene.chunk(), 40.0, 0.25);
    const Elevation plain = elevation::build_dem(scene.chunk(), smoothed_options());

    // A grid that fits one tile: byte-identical output even with the option on.
    elevation::DemOptions one_tile = smoothed_options();
    one_tile.tgv_tiled = true;
    const Elevation same = elevation::build_dem(scene.chunk(), one_tile);
    EXPECT_EQ(plain.raster, same.raster);

    // Forcing several tiles: the same grid and nodata pattern, heights close.
    elevation::DemOptions many = smoothed_options();
    many.tgv_tiled = true;
    many.tgv_tile = 24;
    many.tgv_overlap = 6;
    const Elevation split = elevation::build_dem(scene.chunk(), many);
    ASSERT_EQ(plain.raster.grid, split.raster.grid);
    double worst = 0.0;
    for (std::size_t i = 0; i < plain.raster.data.size(); ++i) {
        ASSERT_EQ(plain.raster.data[i] == plain.nodata, split.raster.data[i] == split.nodata);
        if (plain.raster.data[i] != plain.nodata) {
            worst = std::max(worst, std::fabs(static_cast<double>(plain.raster.data[i]) -
                                              static_cast<double>(split.raster.data[i])));
        }
    }
    EXPECT_LT(worst, 0.1) << "largest height change " << worst << " m";

    // Bad tile parameters are rejected at the task layer.
    Scene other;
    add_lattice(other.chunk(), 10.0, 0.5);
    Params bad = make_params(builtin_registry().require("BuildDem"));
    bad.set("source_data", ParamValue{std::string("point_cloud")});
    bad.set("tgv_tiled", ParamValue{true});
    bad.set("tgv_tile", ParamValue{std::int64_t{8}});
    EXPECT_THROW(run_task(builtin_registry(), other.document, "BuildDem", bad), ValueError);
}

}  // namespace
}  // namespace alphashape
