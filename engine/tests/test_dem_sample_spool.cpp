// test_dem_sample_spool.cpp -- BuildDem keeps the plane-frame samples within a
// memory cap and spills the rest to a scratch file. A spilled build must give
// the same DEM as one that kept every sample in memory, and the resident set of
// a build must not grow with the point count.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/platform/memory.hpp"
#include "base/utils/rss_sampler.hpp"
#include "common/algorithm/elevation/dem_builder.hpp"
#include "common/algorithm/elevation/dem_sample_spool.hpp"
#include "common/core/budget_tile_gate.hpp"
#include "common/core/document.hpp"
#include "common/core/memory_budget.hpp"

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

/// A lattice of `extent` x `extent` with `spacing`, a per-point confidence that
/// varies in exactly representable steps, plus a few far outliers (well under
/// 0.5% of the points) that the robust extent must ignore.
void add_cloud(Chunk& chunk, double extent, double spacing, bool outliers) {
    PointCloud& cloud = chunk.point_cloud();
    int n = 0;
    for (double x = 0.0; x <= extent + 1e-9; x += spacing) {
        for (double y = 0.0; y <= extent + 1e-9; y += spacing) {
            cloud.points.emplace_back(x, y, surface_height(x, y) + 0.01 * (n % 7));
            cloud.confidence.push_back(0.5F + 0.25F * static_cast<float>(n % 5));
            ++n;
        }
    }
    if (outliers) {
        for (int i = 0; i < 40; ++i) {
            cloud.points.emplace_back(6.0 * extent + i, -5.0 * extent, 10.0);
            cloud.confidence.push_back(1.0F);
        }
    }
}

elevation::DemOptions options_for(const std::string& out_of_core) {
    elevation::DemOptions options;
    options.source = "point_cloud";
    options.interpolation = "enabled";
    options.resolution = 1.0;
    options.tgv = false;
    options.out_of_core = out_of_core;
    options.out_of_core_tile = 64;
    return options;
}

std::vector<float> window_of(const Elevation& dem) {
    const int w = dem.raster.grid.width;
    const int h = dem.raster.grid.height;
    std::vector<float> values(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
    dem.read_window(0, 0, w, h, values.data());
    return values;
}

bool same_bytes(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

double to_mb(std::uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

TEST(DemSamples, SpoolKeepsInsertionOrderAcrossSpills) {
    // A tiny cap forces many spills; the chunks must replay in insertion order
    // with every field intact, and samples outside the clip must be dropped.
    elevation::PlaneRect clip;
    clip.min = Eigen::Vector2d(0.0, 0.0);
    clip.max = Eigen::Vector2d(1.0e6, 1.0e6);
    elevation::SampleSpool spool(/*memory_bytes=*/4096, std::filesystem::path(), clip);
    std::vector<elevation::PlaneSample> sent;
    for (int i = 0; i < 5000; ++i) {
        elevation::PlaneSample s;
        s.p = Eigen::Vector2d(i % 2 == 0 ? i : -i - 1, 2.0 * i);
        s.h = 0.5 * i;
        s.confidence = static_cast<float>(i % 9) + 0.5F;
        s.repaired = (i % 3) == 0;
        spool.push(s);
        if (clip.contains(s.p)) {
            sent.push_back(s);
        }
    }
    spool.finish();
    EXPECT_TRUE(spool.spilled());
    EXPECT_EQ(spool.offered(), 5000U);
    ASSERT_EQ(spool.size(), sent.size());
    std::size_t at = 0;
    spool.for_each_chunk([&](const elevation::PlaneSample* begin, const elevation::PlaneSample* end) {
        for (const elevation::PlaneSample* it = begin; it != end; ++it, ++at) {
            ASSERT_LT(at, sent.size());
            EXPECT_EQ(it->p, sent[at].p);
            EXPECT_EQ(it->h, sent[at].h);
            EXPECT_EQ(it->confidence, sent[at].confidence);
            EXPECT_EQ(it->repaired, sent[at].repaired);
        }
    });
    EXPECT_EQ(at, sent.size());
}

TEST(DemSamples, SpilledStoreBuildMatchesInMemory) {
    // The store-backed build over a spilled sample set (exact robust extent from
    // streamed passes, per-tile bucket files) equals the one that held every
    // sample, down to the bytes, on a cloud with outliers that the robust extent
    // must clip.
    Scene scene;
    add_cloud(scene.chunk(), 300.0, 0.5, true);

    elevation::DemOptions whole = options_for("on");
    const Elevation reference = elevation::build_dem(scene.chunk(), whole);
    ASSERT_TRUE(reference.store_backed());

    elevation::DemOptions spilled = options_for("on");
    spilled.sample_memory_bytes = 1024ULL * 1024ULL;  // ~26k of 360k samples
    const Elevation dem = elevation::build_dem(scene.chunk(), spilled);
    ASSERT_TRUE(dem.store_backed());

    ASSERT_EQ(dem.raster.grid, reference.raster.grid);
    EXPECT_LT(dem.raster.grid.width, 700) << "the outliers must not widen the grid";
    EXPECT_TRUE(same_bytes(window_of(dem), window_of(reference)));
}

TEST(DemSamples, SpilledAutoSelectsStoreAndOffReadsBack) {
    // Under "auto" a spilled sample set forces the store-backed path even though
    // the grid is small; "off" reads the samples back and reproduces the
    // in-memory result exactly.
    Scene scene;
    add_cloud(scene.chunk(), 120.0, 0.5, true);

    const Elevation in_memory = elevation::build_dem(scene.chunk(), options_for("off"));
    ASSERT_FALSE(in_memory.store_backed());

    elevation::DemOptions auto_spilled = options_for("auto");
    auto_spilled.sample_memory_bytes = 256ULL * 1024ULL;
    const Elevation automatic = elevation::build_dem(scene.chunk(), auto_spilled);
    EXPECT_TRUE(automatic.store_backed());
    EXPECT_EQ(automatic.raster.grid, in_memory.raster.grid);

    elevation::DemOptions off_spilled = options_for("off");
    off_spilled.sample_memory_bytes = 256ULL * 1024ULL;
    const Elevation off = elevation::build_dem(scene.chunk(), off_spilled);
    ASSERT_FALSE(off.store_backed());
    EXPECT_EQ(off.raster, in_memory.raster);
}

TEST(DemSamples, MemoryBoundedByPointCount) {
    // A 2000 x 2000 lattice (4 million points, one per cell) under a 256 MiB
    // budget. Holding every plane-frame sample would add 40 bytes a point
    // (160 MB) on top of the cloud, which the spool must not: the resident set
    // grows by well under that, whatever the point count.
    constexpr std::uint64_t kBudget = 256ULL * 1024ULL * 1024ULL;
    core::MemoryBudget budget(kBudget, "dem-samples");
    core::ScopedCurrentBudget scoped(&budget);

    Scene scene;
    add_cloud(scene.chunk(), 1999.0, 1.0, false);
    ASSERT_GE(scene.chunk().point_cloud().points.size(), 4000000U);

    elevation::DemOptions options = options_for("auto");
    options.out_of_core_tile = 256;

    base::RssSampler sampler(std::chrono::milliseconds(20), 65536);
    const std::uint64_t baseline = platform::current_resident_set_bytes();
    const Elevation dem = elevation::build_dem(scene.chunk(), options);
    const std::uint64_t peak = std::max(sampler.peak(), platform::current_resident_set_bytes());
    sampler.stop();

    ASSERT_TRUE(dem.store_backed());
    EXPECT_GE(dem.raster.grid.width, 1999);
    EXPECT_GE(dem.raster.grid.height, 1999);
    const double growth_mb = to_mb(peak) - to_mb(baseline);
    std::cout << "[dem-samples] MemoryBoundedByPointCount: "
              << scene.chunk().point_cloud().points.size() << " points, baseline RSS "
              << to_mb(baseline) << " MB, peak RSS " << to_mb(peak) << " MB, growth "
              << growth_mb << " MB\n";
#if defined(ALPHASHAPE_SANITIZED_BUILD)
    (void)growth_mb;
#else
    EXPECT_LT(growth_mb, 110.0) << "resident set grew by " << growth_mb << " MB";
#endif
}

}  // namespace
}  // namespace alphashape
