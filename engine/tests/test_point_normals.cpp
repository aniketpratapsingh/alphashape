// Point normals: the plane fit, the orientation pass, the CalculatePointNormals
// task and its undoable edit.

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
#include "model/cloud/normals.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

constexpr double kPi = 3.14159265358979323846;

/// Fibonacci lattice on the unit sphere: near-uniform, deterministic.
PointCloud make_sphere(std::size_t n) {
    PointCloud cloud;
    const double golden = kPi * (3.0 - std::sqrt(5.0));
    for (std::size_t i = 0; i < n; ++i) {
        const double z = 1.0 - 2.0 * (static_cast<double>(i) + 0.5) / static_cast<double>(n);
        const double r = std::sqrt(1.0 - z * z);
        const double phi = golden * static_cast<double>(i);
        cloud.points.emplace_back(r * std::cos(phi), r * std::sin(phi), z);
    }
    return cloud;
}

/// A square grid in the z = 0 plane, `side` points per edge over [0, 1]^2, with
/// Gaussian noise of standard deviation `sigma` on z.
PointCloud make_plane(std::size_t side, double sigma, std::uint64_t seed) {
    PointCloud cloud;
    std::mt19937_64 engine(seed);
    for (std::size_t y = 0; y < side; ++y) {
        for (std::size_t x = 0; x < side; ++x) {
            const double noise = sigma > 0.0 ? rng::normal(engine, 0.0, sigma) : 0.0;
            cloud.points.emplace_back(static_cast<double>(x) / static_cast<double>(side - 1),
                                      static_cast<double>(y) / static_cast<double>(side - 1),
                                      noise);
        }
    }
    return cloud;
}

/// Angle in degrees between `normal` and `target`.
double angle_degrees(const Eigen::Vector3f& normal, const Eigen::Vector3d& target) {
    const double dot = std::clamp(normal.cast<double>().dot(target.normalized()), -1.0, 1.0);
    return std::acos(dot) * 180.0 / kPi;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

}  // namespace

TEST(PointNormals, SphereConverges) {
    PointCloud cloud = make_sphere(20000);
    cloud::NormalOptions options;
    cloud::calculate_normals(cloud, options);
    ASSERT_EQ(cloud.normals.size(), cloud.points.size());

    std::vector<double> errors;
    std::size_t within = 0;
    for (std::size_t i = 0; i < cloud.points.size(); ++i) {
        // Ignore the sign: orientation has its own test.
        const double a = angle_degrees(cloud.normals[i], cloud.points[i]);
        const double err = std::min(a, 180.0 - a);
        errors.push_back(err);
        if (err <= 5.0) {
            ++within;
        }
    }
    EXPECT_GE(static_cast<double>(within) / static_cast<double>(errors.size()), 0.99);
    EXPECT_LE(median(errors), 1.0);
}

TEST(PointNormals, OrientationOutward) {
    PointCloud cloud = make_sphere(20000);
    cloud::calculate_normals(cloud, cloud::NormalOptions{});
    std::size_t outward = 0;
    for (std::size_t i = 0; i < cloud.points.size(); ++i) {
        if (cloud.normals[i].cast<double>().dot(cloud.points[i]) > 0.0) {
            ++outward;
        }
    }
    EXPECT_GE(static_cast<double>(outward) / static_cast<double>(cloud.points.size()), 0.99);
}

TEST(PointNormals, NoisyPlane) {
    PointCloud cloud = make_plane(50, 0.001, 5);
    cloud::calculate_normals(cloud, cloud::NormalOptions{});
    std::vector<double> errors;
    for (const Eigen::Vector3f& n : cloud.normals) {
        errors.push_back(angle_degrees(n, Eigen::Vector3d::UnitZ()));
    }
    EXPECT_LE(median(errors), 3.0);
    // Aerial orientation: with no camera information every normal faces up.
    for (const double e : errors) {
        EXPECT_LT(e, 90.0);
    }
}

TEST(PointNormals, CameraOrientationWins) {
    PointCloud cloud = make_plane(20, 0.0, 1);
    cloud.source_camera.assign(cloud.points.size(), 7);
    cloud::NormalOptions options;
    options.camera_centres[7] = Eigen::Vector3d(0.5, 0.5, -5.0);  // below the plane
    cloud::calculate_normals(cloud, options);
    for (const Eigen::Vector3f& n : cloud.normals) {
        EXPECT_LT(n.z(), -0.99F);
    }
    // A point whose camera is unknown falls back to the consistent walk (up).
    cloud.source_camera.assign(cloud.points.size(), 99);
    cloud::calculate_normals(cloud, options);
    for (const Eigen::Vector3f& n : cloud.normals) {
        EXPECT_GT(n.z(), 0.99F);
    }
}

TEST(PointNormals, CurvatureAndDeterminism) {
    PointCloud flat = make_plane(20, 0.0, 1);
    std::vector<float> curvature;
    cloud::NormalOptions options;
    options.curvature = &curvature;
    cloud::calculate_normals(flat, options);
    ASSERT_EQ(curvature.size(), flat.points.size());
    for (const float c : curvature) {
        EXPECT_LT(c, 1e-6F);
    }

    PointCloud a = make_sphere(3000);
    PointCloud b = a;
    cloud::calculate_normals(a, cloud::NormalOptions{});
    cloud::calculate_normals(b, cloud::NormalOptions{});
    EXPECT_EQ(a.normals, b.normals);
}

TEST(PointNormals, AlignAndInvert) {
    PointCloud cloud = make_plane(10, 0.0, 1);
    cloud::calculate_normals(cloud, cloud::NormalOptions{});
    const std::vector<Eigen::Vector3f> up = cloud.normals;
    cloud::invert_normals(cloud);
    for (std::size_t i = 0; i < up.size(); ++i) {
        EXPECT_EQ(cloud.normals[i], -up[i]);
    }
    const std::size_t flipped = cloud::align_normals_to(cloud, Eigen::Vector3d(0.5, 0.5, 3.0));
    EXPECT_EQ(flipped, up.size());
    EXPECT_EQ(cloud.normals, up);

    PointCloud bare = make_plane(3, 0.0, 1);
    EXPECT_THROW(cloud::align_normals_to(bare, Eigen::Vector3d::Zero()), ValueError);
}

TEST(PointNormals, RejectsBadOptions) {
    PointCloud cloud = make_plane(5, 0.0, 1);
    cloud::NormalOptions options;
    options.neighbours = 2;
    EXPECT_THROW(cloud::calculate_normals(cloud, options), ValueError);
    options.neighbours = 12;
    options.orientation_neighbours = 0;
    EXPECT_THROW(cloud::calculate_normals(cloud, options), ValueError);
    PointCloud empty;
    cloud::calculate_normals(empty, cloud::NormalOptions{});
    EXPECT_TRUE(empty.normals.empty());
}

namespace {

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
        Params params = make_params(builtin_registry().require("CalculatePointNormals"));
        for (const auto& [name, value] : extra) {
            params.set(name, value);
        }
        run_task(builtin_registry(), document, "CalculatePointNormals", params);
    }
};

}  // namespace

TEST(PointNormals, LeavesTaskStateClean) {
    CloudScene scene(make_sphere(10000));
    const PointCloud before = scene.chunk->point_cloud();
    const auto start = std::chrono::steady_clock::now();
    scene.run({});
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const PointCloud& after = scene.chunk->point_cloud();
    EXPECT_EQ(after.points, before.points);
    EXPECT_EQ(after.normals.size(), before.points.size());
    EXPECT_TRUE(after.colours.empty());
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(seconds, 2.0);
    }
}

TEST(PointNormals, TaskUsesTheSourceCameraAndUndoes) {
    PointCloud cloud = make_plane(15, 0.0, 1);
    cloud.source_camera.assign(cloud.points.size(), 3);
    CloudScene scene(std::move(cloud));
    Camera camera;
    camera.id = 3;
    camera.enabled = true;
    camera.pose = Transform::Identity();
    camera.pose(2, 3) = 5.0;  // world -> camera translation: the centre is at z = -5
    scene.chunk->cameras().push_back(camera);

    scene.run({{"neighbours", std::int64_t{8}}});
    ASSERT_EQ(scene.chunk->point_cloud().normals.size(), scene.chunk->point_cloud().points.size());
    for (const Eigen::Vector3f& n : scene.chunk->point_cloud().normals) {
        EXPECT_LT(n.z(), -0.99F);
    }
    scene.run({{"orient", false}});
    EXPECT_EQ(scene.chunk->point_cloud().normals.size(), scene.chunk->point_cloud().points.size());

    UndoStack stack(&scene.document);
    std::vector<Eigen::Vector3f> replacement(scene.chunk->point_cloud().points.size(),
                                             Eigen::Vector3f::UnitX());
    const std::vector<Eigen::Vector3f> before = scene.chunk->point_cloud().normals;
    stack.execute(make_set_point_normals_command(scene.chunk->id(), replacement, "Set Normals"));
    EXPECT_EQ(scene.chunk->point_cloud().normals, replacement);
    stack.undo();
    EXPECT_EQ(scene.chunk->point_cloud().normals, before);
}

TEST(PointNormals, TaskWithoutCloudIsAnError) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Params params = make_params(builtin_registry().require("CalculatePointNormals"));
    EXPECT_THROW(run_task(builtin_registry(), document, "CalculatePointNormals", params),
                 ValueError);
}

TEST(PointNormals, PerfThreeHundredThousand) {
    PointCloud cloud = make_sphere(300000);
    const auto start = std::chrono::steady_clock::now();
    cloud::calculate_normals(cloud, cloud::NormalOptions{});
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "[perf] 300k point normals: " << seconds << " s\n";
    ASSERT_EQ(cloud.normals.size(), cloud.points.size());
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(seconds, 30.0);
    }
}

}  // namespace alphashape
