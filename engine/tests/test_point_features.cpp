// WP-15.14: multi-scale eigenvalue features of a point cloud.

#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"
#include "common/algorithm/point_cloud/features.hpp"

namespace alphashape {
namespace {

namespace pc = point_classification;

/// An n x n lattice in the plane z = 0 with the given spacing.
PointCloud plane_cloud(int n, double spacing) {
    PointCloud cloud;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            cloud.points.emplace_back(spacing * i, spacing * j, 0.0);
        }
    }
    return cloud;
}

const float* row_of(const pc::PointFeatures& f, std::size_t point) {
    return &f.values[point * static_cast<std::size_t>(pc::kFeatureCount)];
}

TEST(PointFeatures, KnownPlane) {
    // 15 x 15 unit lattice: each in-plane variance is (15^2 - 1) / 12.
    std::vector<Eigen::Vector3d> points;
    for (int i = 0; i < 15; ++i) {
        for (int j = 0; j < 15; ++j) {
            points.emplace_back(static_cast<double>(i), static_cast<double>(j), 0.0);
        }
    }
    const pc::NeighbourhoodShape shape = pc::neighbourhood_shape(points, {});
    ASSERT_TRUE(shape.valid);
    const double variance = (15.0 * 15.0 - 1.0) / 12.0;
    EXPECT_NEAR(shape.l1, variance, 1e-3);
    EXPECT_NEAR(shape.l2, variance, 1e-3);
    EXPECT_NEAR(shape.l3, 0.0, 1e-3);
    EXPECT_NEAR(shape.planarity, 1.0, 1e-6);
    EXPECT_NEAR(shape.linearity, 0.0, 1e-6);
    EXPECT_NEAR(shape.sphericity, 0.0, 1e-6);
    EXPECT_NEAR(shape.normal_z, 1.0, 1e-9);

    // Through the full pipeline: a flat lattice reads as planar at every scale that
    // stays inside it, with a vertical normal.
    const PointCloud cloud = plane_cloud(41, 0.1);
    pc::FeatureOptions options;
    options.radii = {0.3, 0.6, 0.9, 1.2, 1.5, 1.8};
    const pc::PointFeatures f = pc::compute_features(cloud, options);
    ASSERT_EQ(f.point_count, cloud.points.size());
    ASSERT_EQ(f.values.size(), cloud.points.size() * 24U);
    const std::size_t centre = 20 * 41 + 20;
    const float* r = row_of(f, centre);
    for (int s = 0; s < pc::kFeatureScales; ++s) {
        EXPECT_GT(r[s * 4 + 0], 0.999F) << "scale " << s;   // normal_z
        EXPECT_LT(r[s * 4 + 1], 0.4F) << "scale " << s;     // linearity
        EXPECT_GT(r[s * 4 + 2], 0.6F) << "scale " << s;     // planarity
        EXPECT_LT(r[s * 4 + 3], 1e-3F) << "scale " << s;    // sphericity
    }
}

TEST(PointFeatures, KnownLine) {
    std::vector<Eigen::Vector3d> points;
    for (int i = 0; i < 50; ++i) {
        points.emplace_back(0.5 * i, 0.0, 0.0);
    }
    const pc::NeighbourhoodShape shape = pc::neighbourhood_shape(points, {});
    ASSERT_TRUE(shape.valid);
    EXPECT_NEAR(shape.linearity, 1.0, 1e-9);
    EXPECT_NEAR(shape.planarity, 0.0, 1e-9);
    EXPECT_NEAR(shape.sphericity, 0.0, 1e-9);

    PointCloud cloud;
    for (int i = 0; i < 200; ++i) {
        cloud.points.emplace_back(0.05 * i, 0.0, 0.0);
    }
    pc::FeatureOptions options;
    options.radii = {0.2, 0.4, 0.8, 1.6, 3.2, 6.4};
    const pc::PointFeatures f = pc::compute_features(cloud, options);
    const float* r = row_of(f, 100);
    for (int s = 0; s < pc::kFeatureScales; ++s) {
        EXPECT_GT(r[s * 4 + 1], 0.99F) << "scale " << s;
        EXPECT_LT(r[s * 4 + 2], 0.01F) << "scale " << s;
    }
}

TEST(PointFeatures, ScaleInvariance) {
    std::mt19937 engine(5);
    PointCloud cloud;
    for (int i = 0; i < 600; ++i) {
        const double x = rng::uniform_real(engine, 0.0, 2.0);
        const double y = rng::uniform_real(engine, 0.0, 2.0);
        const double z = rng::normal(engine, 0.0, 0.05);
        cloud.points.emplace_back(x, y, z);
    }
    pc::FeatureOptions options;
    options.radii = {0.1, 0.2, 0.4, 0.8, 1.6, 3.2};
    const pc::PointFeatures base = pc::compute_features(cloud, options);

    PointCloud doubled = cloud;
    for (Eigen::Vector3d& p : doubled.points) {
        p *= 2.0;
    }
    pc::FeatureOptions scaled = options;
    for (double& r : scaled.radii) {
        r *= 2.0;
    }
    const pc::PointFeatures other = pc::compute_features(doubled, scaled);
    ASSERT_EQ(base.values.size(), other.values.size());
    for (std::size_t i = 0; i < base.values.size(); ++i) {
        EXPECT_NEAR(base.values[i], other.values[i], 1e-3F) << "value " << i;
    }
}

TEST(PointFeatures, DefaultRadiiFollowMedianSpacing) {
    const PointCloud cloud = plane_cloud(20, 0.5);
    EXPECT_NEAR(pc::median_spacing(cloud.points), 0.5, 1e-9);
    const std::vector<double> radii = pc::default_radii(cloud.points);
    ASSERT_EQ(radii.size(), 6U);
    EXPECT_NEAR(radii[0], 1.5, 1e-9);
    EXPECT_NEAR(radii[5], 1.5 * 32.0, 1e-9);
    const pc::PointFeatures f = pc::compute_features(cloud, pc::FeatureOptions{});
    EXPECT_EQ(f.values.size(), cloud.points.size() * 24U);
}

TEST(PointFeatures, DegenerateInputs) {
    EXPECT_TRUE(pc::compute_features(PointCloud{}, pc::FeatureOptions{}).values.empty());

    PointCloud one;
    one.points.emplace_back(1.0, 2.0, 3.0);
    pc::FeatureOptions options;
    options.radii = {1, 2, 3, 4, 5, 6};
    const pc::PointFeatures f = pc::compute_features(one, options);
    ASSERT_EQ(f.values.size(), 24U);
    for (const float v : f.values) {
        EXPECT_EQ(v, 0.0F);  // no neighbourhood: all zeros, never NaN
    }

    options.radii = {1.0, 2.0};
    EXPECT_THROW(pc::compute_features(one, options), ValueError);
    options.radii = {1, 2, 3, 4, 5, -6};
    EXPECT_THROW(pc::compute_features(one, options), ValueError);
}

}  // namespace
}  // namespace alphashape
