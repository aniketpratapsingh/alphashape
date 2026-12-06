// Point spacing estimate, voxel-hash thinning and the FilterPointCloud task.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"
#include "common/algorithm/point_cloud/filter_task.hpp"
#include "common/algorithm/point_cloud/sampling.hpp"
#include "common/commands/command.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "model/cloud/point_attributes.hpp"
#include "model/mesh/point_cloud.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

PointCloud random_cube(std::size_t count, std::uint64_t seed, bool with_confidence = false) {
    std::mt19937_64 engine(seed);
    PointCloud cloud;
    cloud.points.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const double x = rng::uniform_real(engine, 0.0, 1.0);
        const double y = rng::uniform_real(engine, 0.0, 1.0);
        const double z = rng::uniform_real(engine, 0.0, 1.0);
        cloud.points.emplace_back(x, y, z);
    }
    if (with_confidence) {
        cloud.confidence.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            cloud.confidence.push_back(static_cast<float>(rng::uniform_real(engine, 0.0, 1.0)));
        }
    }
    return cloud;
}

using Cell = std::tuple<std::int64_t, std::int64_t, std::int64_t>;

Cell cell_of(const Eigen::Vector3d& p, double spacing) {
    return {static_cast<std::int64_t>(std::floor(p.x() / spacing)),
            static_cast<std::int64_t>(std::floor(p.y() / spacing)),
            static_cast<std::int64_t>(std::floor(p.z() / spacing))};
}

double centre_distance(const Eigen::Vector3d& p, const Cell& c, double spacing) {
    const Eigen::Vector3d centre((static_cast<double>(std::get<0>(c)) + 0.5) * spacing,
                                 (static_cast<double>(std::get<1>(c)) + 0.5) * spacing,
                                 (static_cast<double>(std::get<2>(c)) + 0.5) * spacing);
    return (p - centre).norm();
}

}  // namespace

TEST(Sampling, SpacingEstimateOnGrid) {
    PointCloud cloud;
    const double pitch = 0.05;
    for (int i = 0; i < 20; ++i) {
        for (int j = 0; j < 20; ++j) {
            for (int k = 0; k < 20; ++k) {
                cloud.points.emplace_back(i * pitch, j * pitch, k * pitch);
            }
        }
    }
    const double spacing = cloud::estimate_spacing(cloud);
    EXPECT_NEAR(spacing, pitch, pitch * 0.02);
}

TEST(Sampling, SpacingOfTinyCloudsIsZeroOrFinite) {
    PointCloud empty;
    EXPECT_EQ(cloud::estimate_spacing(empty), 0.0);
    PointCloud one;
    one.points.emplace_back(1.0, 2.0, 3.0);
    EXPECT_EQ(cloud::estimate_spacing(one), 0.0);
    PointCloud three;
    three.points = {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(1, 0, 0), Eigen::Vector3d(0, 2, 0)};
    EXPECT_GT(cloud::estimate_spacing(three), 0.0);
}

TEST(Sampling, UniformKeepsOnePointPerCell) {
    const double spacing = 0.1;
    const PointCloud original = random_cube(5000, 7, true);
    PointCloud thinned = original;
    const std::size_t kept = cloud::uniform_sample(thinned, spacing);
    ASSERT_EQ(kept, thinned.points.size());
    ASSERT_EQ(thinned.confidence.size(), kept);

    // Group the originals by cell.
    std::map<Cell, std::vector<std::size_t>> by_cell;
    for (std::size_t i = 0; i < original.points.size(); ++i) {
        by_cell[cell_of(original.points[i], spacing)].push_back(i);
    }
    EXPECT_EQ(kept, by_cell.size());

    std::map<Cell, std::size_t> seen;
    for (std::size_t i = 0; i < thinned.points.size(); ++i) {
        const Cell cell = cell_of(thinned.points[i], spacing);
        EXPECT_EQ(seen.count(cell), 0U) << "two survivors in one cell";
        seen[cell] = i;
        // The survivor is the point closest to the cell centre, and carries the
        // largest confidence of the cell.
        double best = 1e300;
        float max_conf = 0.0F;
        for (const std::size_t j : by_cell[cell]) {
            best = std::min(best, centre_distance(original.points[j], cell, spacing));
            max_conf = std::max(max_conf, original.confidence[j]);
        }
        EXPECT_DOUBLE_EQ(centre_distance(thinned.points[i], cell, spacing), best);
        EXPECT_FLOAT_EQ(thinned.confidence[i], max_conf);
    }
}

TEST(Sampling, FilterReducesByExpectedFraction) {
    // Cube of side 1, cells of 0.1: 1000 cells, one point per cell on average
    // (lambda = 1). A cell is occupied with probability 1 - exp(-lambda).
    const double spacing = 0.1;
    const double lambda = 1.0;
    PointCloud cloud = random_cube(1000, 42);
    const std::size_t before = cloud.points.size();
    const std::size_t kept = cloud::uniform_sample(cloud, spacing);
    const double expected = static_cast<double>(before) * (1.0 - std::exp(-lambda)) / lambda;
    EXPECT_NEAR(static_cast<double>(kept), expected, 0.15 * expected);

    // A coarser spacing never keeps more.
    PointCloud fine = random_cube(1000, 42);
    PointCloud coarse = random_cube(1000, 42);
    EXPECT_GE(cloud::uniform_sample(fine, 0.05), cloud::uniform_sample(coarse, 0.2));
}

TEST(Sampling, Deterministic) {
    const PointCloud original = random_cube(4000, 99, true);
    PointCloud a = original;
    PointCloud b = original;
    cloud::uniform_sample(a, 0.07);
    cloud::uniform_sample(b, 0.07);
    EXPECT_EQ(a, b);
}

TEST(Sampling, KeepsAttributesAlignedAndRejectsBadSpacing) {
    PointCloud cloud = random_cube(300, 3);
    const std::size_t n = cloud.points.size();
    cloud.colours.assign(3 * n, 0);
    cloud.classes.assign(n, 2);
    cloud.selected.assign(n, 0);
    cloud.source_camera.assign(n, 5);
    for (std::size_t i = 0; i < n; ++i) {
        cloud.colours[3 * i] = static_cast<std::uint8_t>(i % 251);
        cloud.classes[i] = static_cast<std::uint8_t>(i % 18);
    }
    const PointCloud original = cloud;
    const cloud::SampleResult result = cloud::sample_indices(original, 0.3);
    cloud::uniform_sample(cloud, 0.3);
    ASSERT_EQ(cloud.points.size(), result.kept.size());
    ASSERT_EQ(cloud.classes.size(), cloud.points.size());
    ASSERT_EQ(cloud.colours.size(), 3 * cloud.points.size());
    ASSERT_EQ(cloud.source_camera.size(), cloud.points.size());
    for (std::size_t i = 0; i < result.kept.size(); ++i) {
        EXPECT_EQ(cloud.points[i], original.points[result.kept[i]]);
        EXPECT_EQ(cloud.classes[i], original.classes[result.kept[i]]);
        EXPECT_EQ(cloud.colours[3 * i], original.colours[3 * result.kept[i]]);
    }
    EXPECT_THROW(cloud::sample_indices(original, 0.0), ValueError);
    EXPECT_THROW(cloud::sample_indices(original, -1.0), ValueError);
    EXPECT_THROW(cloud::sample_indices(original, std::nan("")), ValueError);
}

TEST(Sampling, PerfFiveMillionPoints) {
    PointCloud cloud = random_cube(5000000, 1);
    const auto start = std::chrono::steady_clock::now();
    const std::size_t kept = cloud::uniform_sample(cloud, 0.01);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "[perf] uniform_sample 5M points -> " << kept << " in " << seconds << " s\n";
    EXPECT_GT(kept, 0U);
    EXPECT_LE(kept, 1000000U);
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(seconds, 30.0);
    }
}

// ---------------------------------------------------------------------------
// FilterPointCloud task
// ---------------------------------------------------------------------------

namespace {

struct CloudScene {
    Document document;
    Chunk* chunk = nullptr;

    explicit CloudScene(const PointCloud& cloud) {
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());
        chunk->point_cloud() = cloud;
    }
    CloudScene(const CloudScene&) = delete;
    CloudScene& operator=(const CloudScene&) = delete;

    void run(const std::vector<std::pair<std::string, ParamValue>>& extra) {
        Params params = make_params(builtin_registry().require("FilterPointCloud"));
        for (const auto& [name, value] : extra) {
            params.set(name, value);
        }
        run_task(builtin_registry(), document, "FilterPointCloud", params);
    }
};

}  // namespace

TEST(FilterPointCloudTask, ThinsTheActiveCloud) {
    const PointCloud original = random_cube(3000, 5);
    CloudScene scene(original);
    scene.run({{"point_spacing", ParamValue{0.1}}});
    PointCloud expected = original;
    cloud::uniform_sample(expected, 0.1);
    EXPECT_EQ(scene.chunk->point_cloud(), expected);
    EXPECT_LT(scene.chunk->point_cloud().points.size(), original.points.size());
}

TEST(FilterPointCloudTask, SpacingIsRequired) {
    CloudScene scene(random_cube(100, 1));
    EXPECT_THROW(scene.run({}), ValueError);
    EXPECT_THROW(scene.run({{"point_spacing", ParamValue{-0.5}}}), ValueError);
}

TEST(FilterPointCloudTask, NeedsACloud) {
    CloudScene scene(random_cube(10, 1));
    scene.chunk->point_cloud() = PointCloud{};
    EXPECT_THROW(scene.run({{"point_spacing", ParamValue{0.1}}}), ValueError);
}

TEST(FilterPointCloudTask, SourceClassOnlyThinsThatClass) {
    PointCloud cloud = random_cube(2000, 8);
    cloud.classes.assign(cloud.points.size(), class_index(PointClass::Unclassified));
    std::size_t ground = 0;
    for (std::size_t i = 0; i < cloud.points.size(); i += 2) {
        cloud.classes[i] = class_index(PointClass::Ground);
        ++ground;
    }
    CloudScene scene(cloud);
    scene.run({{"point_spacing", ParamValue{0.2}},
               {"source", ParamValue{std::vector<std::string>{"Ground"}}}});
    const PointCloud& after = scene.chunk->point_cloud();
    std::size_t ground_after = 0;
    std::size_t other_after = 0;
    for (const std::uint8_t c : after.classes) {
        (c == class_index(PointClass::Ground) ? ground_after : other_after) += 1;
    }
    EXPECT_EQ(other_after, cloud.points.size() - ground);
    EXPECT_LE(ground_after, 125U);  // at most one per 0.2 cell in the unit cube
    EXPECT_LT(ground_after, ground);
}

TEST(FilterPointCloudTask, TargetClassWinsItsCell) {
    PointCloud cloud;
    // One cell, two points: the unclassified one sits at the centre, the ground
    // one off to the side.
    cloud.points = {Eigen::Vector3d(0.5, 0.5, 0.5), Eigen::Vector3d(0.9, 0.9, 0.9)};
    cloud.classes = {class_index(PointClass::Unclassified), class_index(PointClass::Ground)};
    CloudScene scene(cloud);
    scene.run({{"point_spacing", ParamValue{1.0}},
               {"target", ParamValue{std::vector<std::string>{"Ground"}}}});
    ASSERT_EQ(scene.chunk->point_cloud().points.size(), 1U);
    EXPECT_EQ(scene.chunk->point_cloud().classes[0], class_index(PointClass::Ground));
}

TEST(FilterPointCloudTask, ClassFilterNeedsClasses) {
    CloudScene scene(random_cube(100, 2));
    EXPECT_THROW(scene.run({{"point_spacing", ParamValue{0.1}},
                            {"source", ParamValue{std::vector<std::string>{"Ground"}}}}),
                 ValueError);
    CloudScene classed([] {
        PointCloud c = random_cube(100, 2);
        c.classes.assign(c.points.size(), 1);
        return c;
    }());
    EXPECT_THROW(classed.run({{"point_spacing", ParamValue{0.1}},
                              {"source", ParamValue{std::vector<std::string>{"Nonsense"}}}}),
                 ValueError);
}

TEST(FilterPointCloudTask, Undo) {
    const PointCloud original = random_cube(2000, 12);
    CloudScene scene(original);
    UndoStack stack(&scene.document);
    stack.execute(make_filter_point_cloud_command(*scene.chunk, 0.2, {}, {}));
    const PointCloud thinned = scene.chunk->point_cloud();
    ASSERT_LT(thinned.points.size(), original.points.size());
    EXPECT_EQ(stack.undo_name(), "Filter Point Cloud");
    stack.undo();
    EXPECT_EQ(scene.chunk->point_cloud(), original);
    stack.redo();
    EXPECT_EQ(scene.chunk->point_cloud(), thinned);
}

TEST(BuildPointCloudTask, UniformSamplingIsOffByDefault) {
    Params params = make_params(builtin_registry().require("BuildPointCloud"));
    EXPECT_FALSE(params.get_bool("uniform_sampling"));
    EXPECT_EQ(params.get_float("points_spacing"), 0.0);
}

}  // namespace alphashape
