// Point-cloud smoothing, confidence/speckle cleaning, and compaction with restore.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"
#include "common/commands/command.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "model/cloud/cleaning.hpp"
#include "model/cloud/smoothing.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

/// A `side` x `side` grid over [0, extent]^2 in the z = 0 plane with Gaussian noise
/// of deviation `sigma` on z.
PointCloud noisy_plane(std::size_t side, double extent, double sigma, std::uint64_t seed) {
    PointCloud cloud;
    cloud.points.reserve(side * side);
    std::mt19937_64 engine(seed);
    for (std::size_t y = 0; y < side; ++y) {
        for (std::size_t x = 0; x < side; ++x) {
            const double noise = sigma > 0.0 ? rng::normal(engine, 0.0, sigma) : 0.0;
            cloud.points.emplace_back(extent * static_cast<double>(x) / static_cast<double>(side - 1),
                                      extent * static_cast<double>(y) / static_cast<double>(side - 1),
                                      noise);
        }
    }
    return cloud;
}

double variance_of_z(const PointCloud& cloud) {
    double mean = 0.0;
    for (const Eigen::Vector3d& p : cloud.points) {
        mean += p.z();
    }
    mean /= static_cast<double>(cloud.points.size());
    double sum = 0.0;
    for (const Eigen::Vector3d& p : cloud.points) {
        sum += (p.z() - mean) * (p.z() - mean);
    }
    return sum / static_cast<double>(cloud.points.size());
}

double mean_of_z(const PointCloud& cloud) {
    double mean = 0.0;
    for (const Eigen::Vector3d& p : cloud.points) {
        mean += p.z();
    }
    return mean / static_cast<double>(cloud.points.size());
}

struct CloudScene {
    Document document;
    Chunk* chunk = nullptr;

    explicit CloudScene(PointCloud cloud) {
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());
        chunk->point_cloud() = std::move(cloud);
    }
    CloudScene(const CloudScene&) = delete;
    CloudScene& operator=(const CloudScene&) = delete;

    void run(const std::string& task, const std::vector<std::pair<std::string, ParamValue>>& extra) {
        Params params = make_params(builtin_registry().require(task));
        for (const auto& [name, value] : extra) {
            params.set(name, value);
        }
        run_task(builtin_registry(), document, task, params);
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// Smoothing
// ---------------------------------------------------------------------------

TEST(PointSmooth, ReducesNoiseVariance) {
    const double sigma = 0.01;
    PointCloud cloud = noisy_plane(100, 10.0, sigma, 7);
    const double before = variance_of_z(cloud);
    cloud::SmoothOptions options;  // strength 0.5, 8 neighbours
    const std::size_t moved = cloud::smooth_points(cloud, options);
    EXPECT_GT(moved, cloud.points.size() / 2);
    const double after = variance_of_z(cloud);
    EXPECT_LE(after, 0.5 * before);
    EXPECT_LE(std::abs(mean_of_z(cloud)), 0.5 * sigma);
}

TEST(PointSmooth, StrengthZeroAndTinyCloudsAreUnchanged) {
    PointCloud cloud = noisy_plane(20, 2.0, 0.01, 3);
    const PointCloud original = cloud;
    cloud::SmoothOptions options;
    options.strength = 0.0;
    EXPECT_EQ(cloud::smooth_points(cloud, options), 0U);
    EXPECT_EQ(cloud, original);
    PointCloud tiny;
    tiny.points = {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(1, 0, 0), Eigen::Vector3d(0, 1, 0)};
    EXPECT_EQ(cloud::smooth_points(tiny, cloud::SmoothOptions{}), 0U);
}

TEST(PointSmooth, RejectsBadOptions) {
    PointCloud cloud = noisy_plane(10, 1.0, 0.0, 1);
    cloud::SmoothOptions options;
    options.strength = 1.5;
    EXPECT_THROW(cloud::smooth_points(cloud, options), ValueError);
    options.strength = 0.5;
    options.neighbours = 2;
    EXPECT_THROW(cloud::smooth_points(cloud, options), ValueError);
}

TEST(PointSmooth, PreservesEdges) {
    // Two noise-free planes meeting at 90 degrees along the y axis: z = 0 for x >= 0
    // and x = 0 for z >= 0, both sampled every 0.05.
    PointCloud cloud;
    const double step = 0.05;
    for (int iy = 0; iy < 40; ++iy) {
        for (int ix = 0; ix < 40; ++ix) {
            cloud.points.emplace_back(step * ix, step * iy, 0.0);
        }
        for (int iz = 1; iz < 40; ++iz) {
            cloud.points.emplace_back(0.0, step * iy, step * iz);
        }
    }
    const PointCloud original = cloud;
    cloud::smooth_points(cloud, cloud::SmoothOptions{});
    std::size_t near_crease = 0;
    double worst = 0.0;
    for (std::size_t i = 0; i < cloud.points.size(); ++i) {
        const Eigen::Vector3d& p = original.points[i];
        if (std::min(std::abs(p.x()), std::abs(p.z())) <= 0.001 && p.x() == 0.0 && p.z() == 0.0) {
            ++near_crease;
            worst = std::max(worst, (cloud.points[i] - p).norm());
        }
    }
    EXPECT_EQ(near_crease, 40U);
    EXPECT_LE(worst, 0.002);
}

TEST(PointSmooth, TaskIsOneUndoableEditAndKeepsAttributes) {
    PointCloud cloud = noisy_plane(40, 4.0, 0.01, 5);
    cloud.colours.assign(cloud.points.size() * 3, 9);
    cloud.confidence.assign(cloud.points.size(), 0.5F);
    CloudScene scene(cloud);
    scene.run("SmoothPointCloud", {{"strength", ParamValue{0.8}}});
    const PointCloud& after = scene.chunk->point_cloud();
    EXPECT_EQ(after.points.size(), cloud.points.size());
    EXPECT_EQ(after.colours, cloud.colours);
    EXPECT_EQ(after.confidence, cloud.confidence);
    EXPECT_LT(variance_of_z(after), variance_of_z(cloud));

    UndoStack stack(&scene.document);
    PointCloud before = scene.chunk->point_cloud();
    PointCloud shifted = before;
    shifted.points[0].z() += 1.0;
    stack.execute(make_set_point_cloud_command(scene.chunk->id(), shifted, "Edit"));
    EXPECT_EQ(scene.chunk->point_cloud(), shifted);
    stack.undo();
    EXPECT_EQ(scene.chunk->point_cloud(), before);
}

TEST(PointSmooth, TaskNeedsACloud) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Params params = make_params(builtin_registry().require("SmoothPointCloud"));
    EXPECT_THROW(run_task(builtin_registry(), document, "SmoothPointCloud", params), ValueError);
}

TEST(PointSmooth, PerfOneMillionPoints) {
    PointCloud cloud = noisy_plane(1000, 100.0, 0.01, 11);
    const auto start = std::chrono::steady_clock::now();
    cloud::smooth_points(cloud, cloud::SmoothOptions{});
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "[perf] 1M point smoothing: " << seconds << " s\n";
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(seconds, 30.0);
    }
}

// ---------------------------------------------------------------------------
// Cleaning
// ---------------------------------------------------------------------------

TEST(PointClean, ConfidenceThreshold) {
    PointCloud cloud = noisy_plane(20, 2.0, 0.0, 1);  // 400 points
    for (std::size_t i = 0; i < cloud.points.size(); ++i) {
        cloud.confidence.push_back(static_cast<float>(i) / static_cast<float>(cloud.points.size()));
    }
    const std::vector<std::uint8_t> weak = cloud::weak_by_confidence(cloud, 0.5, 1.0);
    EXPECT_EQ(std::count(weak.begin(), weak.end(), std::uint8_t{1}), 200);

    CloudScene scene(cloud);
    scene.run("CleanPointCloud", {{"min_confidence", ParamValue{0.5}}});
    const PointCloud& kept = scene.chunk->point_cloud();
    EXPECT_EQ(kept.points.size(), 200U);
    ASSERT_EQ(kept.confidence.size(), 200U);
    for (const float c : kept.confidence) {
        EXPECT_GE(c, 0.5F);
    }

    // An upper bound below 1 drops the strongest points instead.
    CloudScene upper(cloud);
    upper.run("CleanPointCloud", {{"max_confidence", ParamValue{0.25}}});
    EXPECT_EQ(upper.chunk->point_cloud().points.size(), 100U + 1U);

    // select_only marks without removing.
    CloudScene marked(cloud);
    marked.run("CleanPointCloud",
               {{"min_confidence", ParamValue{0.5}}, {"select_only", ParamValue{true}}});
    const PointCloud& after = marked.chunk->point_cloud();
    EXPECT_EQ(after.points.size(), cloud.points.size());
    EXPECT_EQ(std::count(after.selected.begin(), after.selected.end(), std::uint8_t{1}), 200);
}

TEST(PointClean, DefaultsChangeNothingAndMissingConfidenceIsAnError) {
    PointCloud cloud = noisy_plane(10, 1.0, 0.0, 1);
    CloudScene scene(cloud);
    scene.run("CleanPointCloud", {});
    EXPECT_EQ(scene.chunk->point_cloud(), cloud);
    EXPECT_THROW(scene.run("CleanPointCloud", {{"min_confidence", ParamValue{0.3}}}), ValueError);
    EXPECT_THROW(cloud::weak_by_confidence(cloud, 0.8, 0.2), ValueError);
}

TEST(PointClean, SpeckleRemoval) {
    PointCloud cloud;
    for (int z = 0; z < 5; ++z) {
        for (int y = 0; y < 10; ++y) {
            for (int x = 0; x < 10; ++x) {
                cloud.points.emplace_back(0.01 * x, 0.01 * y, 0.01 * z);
            }
        }
    }
    const std::size_t body = cloud.points.size();  // 500
    for (int i = 0; i < 20; ++i) {                 // isolated singles, far apart
        cloud.points.emplace_back(5.0 + 2.0 * i, 3.0, 3.0);
    }
    for (int i = 0; i < 5; ++i) {                  // pairs
        cloud.points.emplace_back(-5.0 - 2.0 * i, -3.0, 0.0);
        cloud.points.emplace_back(-5.0 - 2.0 * i, -3.0, 0.01);
    }
    const std::vector<std::uint8_t> small = cloud::small_components(cloud, 0.03, 10);
    EXPECT_EQ(std::count(small.begin(), small.end(), std::uint8_t{1}), 30);
    for (std::size_t i = 0; i < body; ++i) {
        EXPECT_EQ(small[i], 0);
    }

    CloudScene scene(cloud);
    scene.run("CleanPointCloud",
              {{"min_component_points", ParamValue{std::int64_t{10}}},
               {"component_radius", ParamValue{0.03}}});
    EXPECT_EQ(scene.chunk->point_cloud().points.size(), body);

    // The automatic radius (twice the estimated spacing) finds the same body.
    CloudScene automatic(cloud);
    automatic.run("CleanPointCloud", {{"min_component_points", ParamValue{std::int64_t{10}}}});
    EXPECT_EQ(automatic.chunk->point_cloud().points.size(), body);

    EXPECT_THROW(cloud::small_components(cloud, 0.0, 10), ValueError);
}

TEST(PointClean, RemovingEverythingIsAnError) {
    PointCloud cloud = noisy_plane(5, 1.0, 0.0, 1);
    cloud.confidence.assign(cloud.points.size(), 0.1F);
    CloudScene scene(cloud);
    EXPECT_THROW(scene.run("CleanPointCloud", {{"min_confidence", ParamValue{0.9}}}), ValueError);
    EXPECT_EQ(scene.chunk->point_cloud(), cloud);
}

// ---------------------------------------------------------------------------
// Compaction and restore
// ---------------------------------------------------------------------------

namespace {

PointCloud full_attribute_cloud(std::size_t n, std::uint64_t seed) {
    PointCloud cloud;
    std::mt19937_64 engine(seed);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = rng::uniform_real(engine, -5.0, 5.0);
        const double y = rng::uniform_real(engine, -5.0, 5.0);
        const double z = rng::uniform_real(engine, -5.0, 5.0);
        cloud.points.emplace_back(x, y, z);
        cloud.normals.emplace_back(0.0F, 0.0F, 1.0F);
        cloud.colours.push_back(static_cast<std::uint8_t>(i % 251));
        cloud.colours.push_back(static_cast<std::uint8_t>((i * 7) % 251));
        cloud.colours.push_back(static_cast<std::uint8_t>((i * 13) % 251));
        cloud.confidence.push_back(static_cast<float>(i % 17) / 17.0F);
        cloud.classes.push_back(static_cast<std::uint8_t>(i % 5));
        cloud.selected.push_back(static_cast<std::uint8_t>(i % 3 == 0 ? 1 : 0));
        cloud.source_camera.push_back(static_cast<std::int32_t>(i % 11) - 1);
    }
    return cloud;
}

}  // namespace

TEST(PointCompact, RoundTripRestore) {
    const PointCloud original = full_attribute_cloud(3000, 21);
    CloudScene scene(original);
    scene.run("CompactPointCloud", {});
    const PointCloud& compacted = scene.chunk->point_cloud();
    EXPECT_EQ(compacted.points.size(), 2000U);
    for (const std::uint8_t flag : compacted.selected) {
        EXPECT_EQ(flag, 0);
    }
    ASSERT_TRUE(scene.chunk->compaction_record() != nullptr);

    scene.run("RestorePoints", {});
    EXPECT_EQ(scene.chunk->point_cloud(), original);  // bit-exact, every attribute
    EXPECT_TRUE(scene.chunk->compaction_record() == nullptr);
}

TEST(PointCompact, NothingSelectedAndNothingToRestoreAreNoOps) {
    PointCloud cloud = full_attribute_cloud(100, 4);
    cloud.selected.assign(cloud.points.size(), 0);
    CloudScene scene(cloud);
    scene.run("CompactPointCloud", {});
    EXPECT_EQ(scene.chunk->point_cloud(), cloud);
    EXPECT_TRUE(scene.chunk->compaction_record() == nullptr);
    scene.run("RestorePoints", {});
    EXPECT_EQ(scene.chunk->point_cloud(), cloud);
}

TEST(PointCompact, EverythingSelectedIsAnError) {
    PointCloud cloud = full_attribute_cloud(50, 4);
    cloud.selected.assign(cloud.points.size(), 1);
    CloudScene scene(cloud);
    EXPECT_THROW(scene.run("CompactPointCloud", {}), ValueError);
    EXPECT_EQ(scene.chunk->point_cloud(), cloud);
}

TEST(PointCompact, RestoreRefusesAChangedCloud) {
    CloudScene scene(full_attribute_cloud(300, 8));
    scene.run("CompactPointCloud", {});
    scene.chunk->point_cloud().points[0].x() += 1.0;
    EXPECT_THROW(scene.run("RestorePoints", {}), ValueError);
}

TEST(PointCompact, SelectedCleanThenCompactRestoresTheFullCloud) {
    PointCloud cloud = full_attribute_cloud(600, 2);
    cloud.selected.assign(cloud.points.size(), 0);
    CloudScene scene(cloud);
    scene.run("CleanPointCloud",
              {{"min_confidence", ParamValue{0.5}}, {"select_only", ParamValue{true}}});
    const std::size_t selected =
        static_cast<std::size_t>(std::count(scene.chunk->point_cloud().selected.begin(),
                                            scene.chunk->point_cloud().selected.end(),
                                            std::uint8_t{1}));
    ASSERT_GT(selected, 0U);
    const PointCloud marked = scene.chunk->point_cloud();
    scene.run("CompactPointCloud", {});
    EXPECT_EQ(scene.chunk->point_cloud().points.size(), cloud.points.size() - selected);
    scene.run("RestorePoints", {});
    EXPECT_EQ(scene.chunk->point_cloud(), marked);
}

TEST(PointCompact, UndoRestoresOneMillionPoints) {
    PointCloud original = full_attribute_cloud(1000000, 99);
    CloudScene scene(original);
    UndoStack stack(&scene.document);
    cloud::CompactionRecord record;
    PointCloud kept = cloud::split_removed(original, original.selected, record);
    stack.execute(make_set_point_cloud_command(scene.chunk->id(), std::move(kept), "Compact"));
    EXPECT_EQ(scene.chunk->point_cloud().points.size(), 1000000U - record.removed.points.size());
    const auto start = std::chrono::steady_clock::now();
    stack.undo();
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "[perf] undo of a 1M point compaction: " << seconds << " s\n";
    EXPECT_EQ(scene.chunk->point_cloud(), original);
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(seconds, 2.0);
    }
}

}  // namespace alphashape
