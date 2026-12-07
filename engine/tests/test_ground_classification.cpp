// Ground classification: the Axelsson TIN filter and the cloth simulation filter on
// a synthetic scene (hill, building, trees), the helpers they share, and the
// ClassifyGroundPoints task with its undoable edit.

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "common/algorithm/point_cloud/ground_filter.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "model/cloud/point_attributes.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

struct Scene {
    std::vector<Eigen::Vector3d> points;
    std::vector<std::uint8_t> truth;  // 1 = bare earth
};

/// Smooth hill used as the terrain: a Gaussian bump of height 2.5 and sigma 12 (steepest
/// slope about 7 degrees) centred at (20, 20).
double terrain_height(double x, double y) {
    const double dx = x - 20.0;
    const double dy = y - 20.0;
    return 2.5 * std::exp(-(dx * dx + dy * dy) / (2.0 * 12.0 * 12.0));
}

/// `extent` metres square scene sampled every `step` metres: the terrain everywhere
/// except under the 14 x 14 m, 8 m tall building at [35, 49]^2 (roof and wall points
/// instead), plus four 6 m trees (a trunk and a canopy disc of radius 2 m over the
/// terrain, which stays in the cloud beneath them).
Scene make_scene(double extent, double step) {
    Scene scene;
    const int n = static_cast<int>(extent / step) + 1;
    auto add = [&](double x, double y, double z, bool ground) {
        scene.points.emplace_back(x, y, z);
        scene.truth.push_back(ground ? 1 : 0);
    };
    auto in_building = [](double x, double y) {
        return x >= 35.0 && x <= 49.0 && y >= 35.0 && y <= 49.0;
    };
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            const double x = c * step;
            const double y = r * step;
            if (in_building(x, y)) {
                add(x, y, terrain_height(x, y) + 8.0, false);
            } else {
                add(x, y, terrain_height(x, y), true);
            }
        }
    }
    // Walls: every 0.5 m up the four sides.
    for (double t = 35.0; t <= 49.0; t += step) {
        for (double h = 0.5; h < 8.0; h += 0.5) {
            add(t, 35.0, terrain_height(t, 35.0) + h, false);
            add(t, 49.0, terrain_height(t, 49.0) + h, false);
            add(35.0, t, terrain_height(35.0, t) + h, false);
            add(49.0, t, terrain_height(49.0, t) + h, false);
        }
    }
    const double trees[4][2] = {{10.0, 45.0}, {52.0, 12.0}, {25.0, 55.0}, {8.0, 8.0}};
    for (const auto& tree : trees) {
        const double base = terrain_height(tree[0], tree[1]);
        for (double h = 0.5; h <= 4.0; h += 0.5) {
            add(tree[0], tree[1], base + h, false);
        }
        for (double dx = -2.0; dx <= 2.0; dx += 0.5) {
            for (double dy = -2.0; dy <= 2.0; dy += 0.5) {
                if (dx * dx + dy * dy <= 4.0) {
                    add(tree[0] + dx, tree[1] + dy, base + 6.0, false);
                }
            }
        }
    }
    return scene;
}

double f1_score(const std::vector<std::uint8_t>& truth, const std::vector<std::uint8_t>& found) {
    double tp = 0.0;
    double fp = 0.0;
    double fn = 0.0;
    for (std::size_t i = 0; i < truth.size(); ++i) {
        if (truth[i] != 0 && found[i] != 0) {
            tp += 1.0;
        } else if (truth[i] == 0 && found[i] != 0) {
            fp += 1.0;
        } else if (truth[i] != 0 && found[i] == 0) {
            fn += 1.0;
        }
    }
    return 2.0 * tp / (2.0 * tp + fp + fn);
}

ground::Options scene_options() {
    ground::Options options;
    options.cell_size = 15.0;
    options.max_distance = 1.0;
    return options;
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

    void run(const std::vector<std::pair<std::string, ParamValue>>& extra) {
        Params params = make_params(builtin_registry().require("ClassifyGroundPoints"));
        for (const auto& [name, value] : extra) {
            params.set(name, value);
        }
        run_task(builtin_registry(), document, "ClassifyGroundPoints", params);
    }
};

PointCloud cloud_of(const Scene& scene) {
    PointCloud cloud;
    cloud.points = scene.points;
    return cloud;
}

std::size_t count_class(const PointCloud& cloud, PointClass c) {
    std::size_t n = 0;
    for (const std::uint8_t v : cloud.classes) {
        n += v == class_index(c) ? 1U : 0U;
    }
    return n;
}

}  // namespace

TEST(GroundAxelsson, SyntheticTerrainF1) {
    const Scene scene = make_scene(60.0, 0.5);
    const std::vector<std::uint8_t> found =
        ground::axelsson_ground(scene.points, {}, {}, scene_options(), {});
    ASSERT_EQ(found.size(), scene.points.size());
    EXPECT_GE(f1_score(scene.truth, found), 0.98);
}

TEST(GroundCsf, SyntheticTerrainF1) {
    const Scene scene = make_scene(60.0, 0.5);
    ground::Options options = scene_options();
    options.cell_size = 10.0;
    const std::vector<std::uint8_t> found = ground::csf_ground(scene.points, {}, {}, options, {});
    ASSERT_EQ(found.size(), scene.points.size());
    EXPECT_GE(f1_score(scene.truth, found), 0.97);
}

TEST(Ground, Deterministic) {
    const Scene scene = make_scene(60.0, 1.0);
    ground::Options options = scene_options();
    EXPECT_EQ(ground::axelsson_ground(scene.points, {}, {}, options, {}),
              ground::axelsson_ground(scene.points, {}, {}, options, {}));
    options.cell_size = 10.0;
    EXPECT_EQ(ground::csf_ground(scene.points, {}, {}, options, {}),
              ground::csf_ground(scene.points, {}, {}, options, {}));
}

TEST(Ground, ValidatesOptions) {
    const Scene scene = make_scene(20.0, 2.0);
    ground::Options options = scene_options();
    options.max_angle = 0.0;
    EXPECT_THROW(ground::axelsson_ground(scene.points, {}, {}, options, {}), ValueError);
    options = scene_options();
    options.max_distance = -1.0;
    EXPECT_THROW(ground::csf_ground(scene.points, {}, {}, options, {}), ValueError);
    options = scene_options();
    options.cell_size = 0.0;
    EXPECT_THROW(ground::axelsson_ground(scene.points, {}, {}, options, {}), ValueError);
    options = scene_options();
    EXPECT_THROW(ground::axelsson_ground(scene.points, std::vector<std::uint8_t>(3, 1), {}, options,
                                         {}),
                 ValueError);
}

TEST(Ground, FixedGroundIsAlwaysKept) {
    const Scene scene = make_scene(60.0, 1.0);
    // A roof point declared fixed ground stays ground in the result.
    std::vector<std::uint8_t> fixed(scene.points.size(), 0);
    std::size_t roof = scene.points.size();
    for (std::size_t i = 0; i < scene.points.size(); ++i) {
        if (scene.truth[i] == 0 && scene.points[i].x() == 40.0 && scene.points[i].y() == 40.0) {
            roof = i;
            break;
        }
    }
    ASSERT_LT(roof, scene.points.size());
    fixed[roof] = 1;
    const std::vector<std::uint8_t> found =
        ground::axelsson_ground(scene.points, {}, fixed, scene_options(), {});
    EXPECT_EQ(found[roof], 1);
}

TEST(Ground, ErosionDropsIsolatedLowPoints) {
    Scene scene = make_scene(60.0, 1.0);
    // Two points far below the terrain: they would otherwise seed the TIN.
    scene.points.emplace_back(10.0, 10.0, -20.0);
    scene.truth.push_back(0);
    scene.points.emplace_back(30.0, 15.0, -20.0);
    scene.truth.push_back(0);
    const std::size_t low_a = scene.points.size() - 2;
    const std::size_t low_b = scene.points.size() - 1;

    ground::Options options = scene_options();
    options.erosion_radius = 5.0;
    std::vector<std::uint8_t> candidate(scene.points.size(), 1);
    EXPECT_EQ(ground::drop_points_below_ground(scene.points, candidate, options), 2U);
    EXPECT_EQ(candidate[low_a], 0);
    EXPECT_EQ(candidate[low_b], 0);

    const std::vector<std::uint8_t> found =
        ground::axelsson_ground(scene.points, {}, {}, options, {});
    EXPECT_EQ(found[low_a], 0);
    EXPECT_EQ(found[low_b], 0);
    EXPECT_GE(f1_score(scene.truth, found), 0.97);

    options.erosion_radius = 0.0;
    std::vector<std::uint8_t> untouched(scene.points.size(), 1);
    EXPECT_EQ(ground::drop_points_below_ground(scene.points, untouched, options), 0U);
}

TEST(Ground, TaskClassifiesAndUndoes) {
    const Scene scene = make_scene(60.0, 1.0);
    CloudScene doc(cloud_of(scene));
    doc.run({{"cell_size", 15.0}});
    const PointCloud& after = doc.chunk->point_cloud();
    ASSERT_EQ(after.classes.size(), scene.points.size());
    std::vector<std::uint8_t> found(scene.points.size(), 0);
    for (std::size_t i = 0; i < found.size(); ++i) {
        found[i] = after.classes[i] == class_index(PointClass::Ground) ? 1 : 0;
        EXPECT_TRUE(after.classes[i] == class_index(PointClass::Ground) ||
                    after.classes[i] == class_index(PointClass::Unclassified));
    }
    EXPECT_GE(f1_score(scene.truth, found), 0.98);

    CloudScene csf(cloud_of(scene));
    csf.run({{"cell_size", 10.0}, {"algorithm", std::string("csf")}});
    EXPECT_GT(count_class(csf.chunk->point_cloud(), PointClass::Ground), scene.points.size() / 2);
}

TEST(Ground, KeepExistingRespected) {
    const Scene scene = make_scene(60.0, 1.0);
    PointCloud cloud = cloud_of(scene);
    cloud.classes.assign(cloud.points.size(), class_index(PointClass::Unclassified));
    // A roof point wrongly marked ground by hand, and a real ground point marked as
    // vegetation (outside the default source class).
    std::size_t roof = 0;
    std::size_t vegetation_ground = 0;
    for (std::size_t i = 0; i < scene.points.size(); ++i) {
        if (scene.truth[i] == 0 && scene.points[i].x() == 40.0 && scene.points[i].y() == 40.0) {
            roof = i;
        }
        if (scene.truth[i] == 1 && scene.points[i].x() == 5.0 && scene.points[i].y() == 30.0) {
            vegetation_ground = i;
        }
    }
    cloud.classes[roof] = class_index(PointClass::Ground);
    cloud.classes[vegetation_ground] = class_index(PointClass::LowVegetation);

    CloudScene kept(cloud);
    kept.run({{"cell_size", 15.0}, {"keep_existing", true}});
    EXPECT_EQ(kept.chunk->point_cloud().classes[roof], class_index(PointClass::Ground));
    EXPECT_EQ(kept.chunk->point_cloud().classes[vegetation_ground],
              class_index(PointClass::LowVegetation));

    CloudScene retested(cloud);
    retested.run({{"cell_size", 15.0}});
    // Without keep_existing the bad ground point is tested again and demoted.
    EXPECT_EQ(retested.chunk->point_cloud().classes[roof], class_index(PointClass::Unclassified));
    EXPECT_EQ(retested.chunk->point_cloud().classes[vegetation_ground],
              class_index(PointClass::LowVegetation));

    CloudScene any(cloud);
    any.run({{"cell_size", 15.0}, {"source_class", std::string("Any")}});
    EXPECT_EQ(any.chunk->point_cloud().classes[vegetation_ground],
              class_index(PointClass::Ground));
}

TEST(Ground, TaskErrors) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Params params = make_params(builtin_registry().require("ClassifyGroundPoints"));
    EXPECT_THROW(run_task(builtin_registry(), document, "ClassifyGroundPoints", params),
                 ValueError);

    const Scene scene = make_scene(20.0, 2.0);
    CloudScene doc(cloud_of(scene));
    EXPECT_THROW(doc.run({{"source_class", std::string("NotAClass")}}), ValueError);
    EXPECT_THROW(doc.run({{"max_angle", 120.0}}), ValueError);
    EXPECT_THROW(doc.run({{"algorithm", std::string("tin")}}), ValueError);
    EXPECT_NO_THROW(doc.run({{"return_number", std::int64_t{2}}, {"cell_size", 10.0}}));
}

TEST(Ground, PerfAxelssonOneMillionPoints) {
    const Scene scene = make_scene(500.0, 0.5);
    ground::Options options;
    options.cell_size = 20.0;
    const auto start = std::chrono::steady_clock::now();
    const std::vector<std::uint8_t> found =
        ground::axelsson_ground(scene.points, {}, {}, options, {});
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "[perf] axelsson ground on " << scene.points.size() << " points: " << seconds
              << " s\n";
    ASSERT_EQ(found.size(), scene.points.size());
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(seconds, 60.0);
    }
}

}  // namespace alphashape
