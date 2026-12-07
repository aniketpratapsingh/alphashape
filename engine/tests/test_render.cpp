// Point-cloud and mesh geometry renderers (depth, mask, normal map, preview) and
// the point-cloud statistics / ray pick.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "base/utils/error.hpp"
#include "common/algorithm/point_cloud/render.hpp"
#include "common/algorithm/point_cloud/statistics.hpp"
#include "model/camera/calibration.hpp"
#include "model/cloud/point_attributes.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/point_cloud.hpp"
#include "model/mesh/rasterize.hpp"
#include "model/mesh/render.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kWidth = 200;
constexpr int kHeight = 150;
constexpr double kFocal = 180.0;
constexpr double kPlaneZ = 5.0;

Calibration test_calibration() {
    return Calibration::initial(CameraType::Frame, kWidth, kHeight, kFocal);
}

/// One point per pixel centre, on the plane z = kPlaneZ (stride > 1 thins the grid).
PointCloud plane_cloud(const Calibration& calibration, int stride) {
    PointCloud cloud;
    for (int y = 0; y < kHeight; y += stride) {
        for (int x = 0; x < kWidth; x += stride) {
            const Eigen::Vector3d ray = calibration.unproject(Eigen::Vector2d(x + 0.5, y + 0.5));
            cloud.points.push_back(ray * (kPlaneZ / ray.z()));
        }
    }
    return cloud;
}

Mesh sphere_mesh(double radius, const Eigen::Vector3d& centre, int rings, int segments) {
    Mesh mesh;
    for (int i = 0; i <= rings; ++i) {
        const double phi = kPi * i / rings;
        for (int j = 0; j < segments; ++j) {
            const double theta = 2.0 * kPi * j / segments;
            mesh.vertices.push_back(centre + radius * Eigen::Vector3d(std::sin(phi) * std::cos(theta),
                                                                      std::cos(phi),
                                                                      std::sin(phi) * std::sin(theta)));
        }
    }
    for (int i = 0; i < rings; ++i) {
        for (int j = 0; j < segments; ++j) {
            const int a = i * segments + j;
            const int b = i * segments + (j + 1) % segments;
            const int c = (i + 1) * segments + j;
            const int d = (i + 1) * segments + (j + 1) % segments;
            // Counter-clockwise seen from outside.
            mesh.faces.emplace_back(a, b, c);
            mesh.faces.emplace_back(b, d, c);
        }
    }
    return mesh;
}

TEST(Render, CloudDepthOnPlane) {
    const Calibration calibration = test_calibration();
    cloud::RenderOptions options;
    options.splat_radius = 0;
    const DepthBuffer depth = cloud::render_depth(plane_cloud(calibration, 1), calibration,
                                                  Eigen::Matrix3d::Identity(),
                                                  Eigen::Vector3d::Zero(), options);
    ASSERT_EQ(depth.width, kWidth);
    ASSERT_EQ(depth.height, kHeight);
    double worst = 0.0;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const std::size_t k = static_cast<std::size_t>(y) * kWidth + static_cast<std::size_t>(x);
            ASSERT_GE(depth.face[k], 0);
            const Eigen::Vector3d ray = calibration.unproject(Eigen::Vector2d(x + 0.5, y + 0.5));
            worst = std::max(worst, std::abs(static_cast<double>(depth.depth[k]) - kPlaneZ / ray.z()));
        }
    }
    EXPECT_LT(worst, 1e-4);
}

TEST(Render, CloudNearestPointWins) {
    const Calibration calibration = test_calibration();
    PointCloud cloud;
    cloud.points = {Eigen::Vector3d(0.0, 0.0, 6.0), Eigen::Vector3d(0.0, 0.0, 4.0),
                    Eigen::Vector3d(0.0, 0.0, 8.0)};
    cloud.colours = {10, 20, 30, 200, 100, 50, 1, 2, 3};
    cloud::RenderOptions options;
    options.splat_radius = 0;
    const MeshRender image = cloud::render_image(cloud, calibration, Eigen::Matrix3d::Identity(),
                                                 Eigen::Vector3d::Zero(), options);
    const int cx = kWidth / 2;
    const int cy = kHeight / 2;
    EXPECT_EQ(image.image.at(cx, cy, 0), 200);
    EXPECT_EQ(image.image.at(cx, cy, 1), 100);
    EXPECT_EQ(image.image.at(cx, cy, 2), 50);
    EXPECT_EQ(image.coverage[static_cast<std::size_t>(cy) * kWidth + static_cast<std::size_t>(cx)], 255);
    EXPECT_EQ(image.coverage[0], 0);
}

TEST(Render, CloudSplatsFillSparsePlane) {
    const Calibration calibration = test_calibration();
    const PointCloud cloud = plane_cloud(calibration, 3);
    const std::vector<std::uint8_t> mask = cloud::render_mask(
        cloud, calibration, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
    std::size_t covered = 0;
    for (const std::uint8_t v : mask) {
        covered += v;
    }
    EXPECT_GE(static_cast<double>(covered) / static_cast<double>(mask.size()), 0.99);
}

TEST(Render, CloudNormalMap) {
    const Calibration calibration = test_calibration();
    PointCloud cloud = plane_cloud(calibration, 1);
    cloud.normals.assign(cloud.points.size(), Eigen::Vector3f(0.0F, 0.0F, 1.0F));
    cloud::RenderOptions options;
    options.splat_radius = 0;
    const MeshRender map = cloud::render_normal_map(cloud, calibration, Eigen::Matrix3d::Identity(),
                                                    Eigen::Vector3d::Zero(), options);
    // The normal points away from the camera, so it is flipped to (0, 0, -1).
    EXPECT_EQ(map.image.at(kWidth / 2, kHeight / 2, 0), 128);
    EXPECT_EQ(map.image.at(kWidth / 2, kHeight / 2, 1), 128);
    EXPECT_EQ(map.image.at(kWidth / 2, kHeight / 2, 2), 0);

    PointCloud bare;
    bare.points = cloud.points;
    EXPECT_THROW(cloud::render_normal_map(bare, calibration, Eigen::Matrix3d::Identity(),
                                          Eigen::Vector3d::Zero()),
                 ValueError);
}

TEST(Render, MeshDepthMatchesRaycast) {
    const Calibration calibration = test_calibration();
    const Eigen::Vector3d centre(0.2, -0.1, kPlaneZ);
    const double radius = 1.0;
    const Mesh mesh = sphere_mesh(radius, centre, 64, 128);
    const DepthBuffer depth = render_depth(mesh, calibration, Eigen::Matrix3d::Identity(),
                                           Eigen::Vector3d::Zero());
    int checked = 0;
    for (int y = 0; y < kHeight; y += 3) {
        for (int x = 0; x < kWidth; x += 3) {
            const Eigen::Vector3d ray = calibration.unproject(Eigen::Vector2d(x + 0.5, y + 0.5));
            const double b = ray.dot(centre);
            const double disc = b * b - (centre.squaredNorm() - radius * radius);
            if (disc <= 0.0) {
                continue;
            }
            const double hit = b - std::sqrt(disc);
            const Eigen::Vector3d normal = (hit * ray - centre).normalized();
            if (normal.dot(ray) > -0.5) {
                continue;  // grazing: the facets deviate most there
            }
            const std::size_t k = static_cast<std::size_t>(y) * kWidth + static_cast<std::size_t>(x);
            ASSERT_GE(depth.face[k], 0);
            // The rendered depth must equal the ray's intersection with the facet the
            // renderer reports. The faceted sphere itself lies up to ~1.2e-3 inside the
            // analytic sphere along these rays (64 x 128 tessellation, rays up to 60
            // degrees off the normal), so the analytic hit is only a loose check.
            const Eigen::Vector3i& f = mesh.faces[static_cast<std::size_t>(depth.face[k])];
            const Eigen::Vector3d& v0 = mesh.vertices[static_cast<std::size_t>(f[0])];
            const Eigen::Vector3d& v1 = mesh.vertices[static_cast<std::size_t>(f[1])];
            const Eigen::Vector3d& v2 = mesh.vertices[static_cast<std::size_t>(f[2])];
            const Eigen::Vector3d facet_normal = (v1 - v0).cross(v2 - v0);
            const double facet_hit = facet_normal.dot(v0) / facet_normal.dot(ray);
            EXPECT_NEAR(static_cast<double>(depth.depth[k]), facet_hit, 1e-4);
            EXPECT_NEAR(static_cast<double>(depth.depth[k]), hit, 3e-3);
            ++checked;
        }
    }
    EXPECT_GT(checked, 100);
}

TEST(Render, MaskCoversSilhouette) {
    const Calibration calibration = test_calibration();
    const double radius = 1.0;
    const Mesh mesh = sphere_mesh(radius, Eigen::Vector3d(0.0, 0.0, kPlaneZ), 64, 128);
    const std::vector<std::uint8_t> mask =
        render_mesh_mask(mesh, calibration, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
    double area = 0.0;
    for (const std::uint8_t v : mask) {
        area += v;
    }
    const double expected =
        kPi * (kFocal * radius) * (kFocal * radius) / (kPlaneZ * kPlaneZ - radius * radius);
    EXPECT_NEAR(area / expected, 1.0, 0.03);
}

TEST(Render, MeshNormalMapFacesCamera) {
    const Calibration calibration = test_calibration();
    Mesh mesh;
    mesh.vertices = {Eigen::Vector3d(-3, -3, kPlaneZ), Eigen::Vector3d(3, -3, kPlaneZ),
                     Eigen::Vector3d(0, 4, kPlaneZ)};
    mesh.faces = {Eigen::Vector3i(0, 1, 2)};
    const MeshRender map = render_mesh_normal_map(mesh, calibration, Eigen::Matrix3d::Identity(),
                                                  Eigen::Vector3d::Zero());
    EXPECT_EQ(map.coverage[static_cast<std::size_t>(kHeight / 2) * kWidth + kWidth / 2], 255);
    EXPECT_EQ(map.image.at(kWidth / 2, kHeight / 2, 0), 128);
    EXPECT_EQ(map.image.at(kWidth / 2, kHeight / 2, 2), 0);
}

TEST(Render, PreviewAspect) {
    const Calibration calibration = test_calibration();
    const PointCloud cloud = plane_cloud(calibration, 2);
    const MeshRender small = cloud::render_preview(cloud, calibration, Eigen::Matrix3d::Identity(),
                                                   Eigen::Vector3d::Zero(), 100);
    EXPECT_EQ(small.image.width(), 100);
    EXPECT_EQ(small.image.height(), 75);
    EXPECT_EQ(small.coverage.size(), 100U * 75U);
    const MeshRender same = cloud::render_preview(cloud, calibration, Eigen::Matrix3d::Identity(),
                                                  Eigen::Vector3d::Zero(), 4000);
    EXPECT_EQ(same.image.width(), kWidth);
    EXPECT_EQ(same.image.height(), kHeight);
    EXPECT_THROW(cloud::render_preview(cloud, calibration, Eigen::Matrix3d::Identity(),
                                       Eigen::Vector3d::Zero(), 0),
                 ValueError);

    const Mesh mesh = sphere_mesh(1.0, Eigen::Vector3d(0.0, 0.0, kPlaneZ), 16, 32);
    const MeshRender mesh_preview = render_mesh_preview(mesh, {}, calibration,
                                                        Eigen::Matrix3d::Identity(),
                                                        Eigen::Vector3d::Zero(), 60);
    EXPECT_EQ(mesh_preview.image.width(), 60);
    EXPECT_EQ(mesh_preview.image.height(), 45);
}

TEST(Statistics, PerClassCounts) {
    PointCloud cloud;
    cloud.points = {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(2, 4, 6), Eigen::Vector3d(-2, 1, 3),
                    Eigen::Vector3d(4, -1, 3)};
    cloud.classes = {2, 2, 5, 200};
    cloud.confidence = {1.0F, 2.0F, 3.0F, 6.0F};
    const cloud::Statistics stats = cloud::compute_statistics(cloud);
    EXPECT_EQ(stats.count, 4U);
    EXPECT_EQ(stats.per_class[2], 2U);
    EXPECT_EQ(stats.per_class[5], 1U);
    EXPECT_EQ(stats.per_class[0], 0U);
    EXPECT_EQ(stats.min, Eigen::Vector3d(-2, -1, 0));
    EXPECT_EQ(stats.max, Eigen::Vector3d(4, 4, 6));
    EXPECT_NEAR(stats.centroid.x(), 1.0, 1e-12);
    EXPECT_NEAR(stats.centroid.z(), 3.0, 1e-12);
    EXPECT_FLOAT_EQ(stats.mean_confidence, 3.0F);

    const cloud::Statistics empty = cloud::compute_statistics(PointCloud{});
    EXPECT_EQ(empty.count, 0U);

    PointCloud broken = cloud;
    broken.classes.pop_back();
    EXPECT_THROW(cloud::compute_statistics(broken), ValueError);
}

TEST(Statistics, PickPointAlongRay) {
    PointCloud cloud;
    cloud.points = {Eigen::Vector3d(0.0, 0.05, 5.0), Eigen::Vector3d(0.0, 0.0, 3.0),
                    Eigen::Vector3d(1.0, 0.0, 2.0), Eigen::Vector3d(0.0, 0.0, -1.0)};
    const auto nearest = cloud::pick_point(cloud, Eigen::Vector3d::Zero(), Eigen::Vector3d(0, 0, 2), 0.1);
    ASSERT_TRUE(nearest.has_value());
    EXPECT_EQ(*nearest, 1U);
    EXPECT_FALSE(cloud::pick_point(cloud, Eigen::Vector3d::Zero(), Eigen::Vector3d(0, 1, 0), 0.1)
                     .has_value());
    EXPECT_FALSE(cloud::pick_point(cloud, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), 0.1)
                     .has_value());
}

TEST(Render, CloudPerfTwoMillionPoints) {
    Calibration calibration = Calibration::initial(CameraType::Frame, 1024, 1024, 900.0);
    PointCloud cloud;
    const int side = 1414;
    cloud.points.reserve(static_cast<std::size_t>(side) * static_cast<std::size_t>(side));
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            cloud.points.emplace_back(-1.0 + 2.0 * x / side, -1.0 + 2.0 * y / side,
                                      4.0 + 0.1 * std::sin(0.01 * x));
        }
    }
    const auto start = std::chrono::steady_clock::now();
    const DepthBuffer depth = cloud::render_depth(cloud, calibration, Eigen::Matrix3d::Identity(),
                                                  Eigen::Vector3d::Zero());
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    EXPECT_EQ(depth.width, 1024);
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(seconds, 3.0);
    }
}

}  // namespace
}  // namespace alphashape
