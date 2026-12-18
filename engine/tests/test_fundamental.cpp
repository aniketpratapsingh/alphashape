// test_fundamental.cpp -- tests for the uncalibrated fundamental-matrix RANSAC.

#include "common/algorithm/sfm/fundamental.hpp"
#include "common/algorithm/sfm/essential.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"

namespace {

constexpr double kPi = 3.14159265358979323846;

Eigen::Vector2d project(const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                        const Eigen::Vector3d& X, double focal, double cx, double cy) {
    const Eigen::Vector3d Xc = R * X + t;
    return {focal * Xc.x() / Xc.z() + cx, focal * Xc.y() / Xc.z() + cy};
}

struct PairScene {
    std::vector<Eigen::Vector2d> p1, p2;
    std::size_t inlier_count = 0;
};

/// A synthetic two-view scene with a true focal of 500 px, a relative rotation
/// of 3 degrees and a sideways baseline, observed with a wrong focal seed.
PairScene make_pair(double wrong_focal, std::size_t true_matches, std::size_t outliers) {
    std::mt19937_64 rng(2024);
    const double focal = 500.0;
    const double cx = 240.0, cy = 180.0;
    const Eigen::Matrix3d R =
        Eigen::AngleAxisd(12.0 * kPi / 180.0, Eigen::Vector3d::UnitX()).toRotationMatrix() *
        Eigen::AngleAxisd(10.0 * kPi / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Vector3d t(2.0, 0.5, 0.0);
    PairScene scene;
    for (std::size_t i = 0; i < true_matches; ++i) {
        const double z = 10.0 + static_cast<double>(i % 5);
        const double x = ((static_cast<double>((i * 37) % 400) / 400.0) - 0.5) * (400.0 / focal) * z;
        const double y = ((static_cast<double>((i * 91) % 300) / 300.0) - 0.5) * (300.0 / focal) * z;
        const Eigen::Vector3d X(x, y, z);
        scene.p1.push_back(project(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), X, focal, cx, cy));
        scene.p2.push_back(project(R, t, X, focal, cx, cy));
    }
    scene.inlier_count = true_matches;
    for (std::size_t i = 0; i < outliers; ++i) {
        const double u1 = static_cast<double>((i * 53) % 480);
        const double v1 = static_cast<double>((i * 29) % 360);
        const double u2 = static_cast<double>((i * 17 + 7) % 480);
        const double v2 = static_cast<double>((i * 43 + 11) % 360);
        scene.p1.emplace_back(u1, v1);
        scene.p2.emplace_back(u2, v2);
    }
    (void)wrong_focal;
    return scene;
}

}  // namespace

TEST(Fundamental, RecoversAllTrueMatchesWithOutliers) {
    const PairScene scene = make_pair(800.0, 80, 40);
    alphashape::sfm::FundamentalOptions options;
    options.threshold_px = 2.0;
    options.seed = 7;
    options.progressive = true;
    const alphashape::sfm::FundamentalResult result =
        alphashape::sfm::estimate_fundamental_ransac(scene.p1, scene.p2, options);
    ASSERT_TRUE(result.success);
    EXPECT_GE(result.inlier_count, scene.inlier_count - 5);
    EXPECT_LE(result.inlier_count, scene.inlier_count + 3);
    // Every true correspondence is inside the threshold for the recovered F.
    for (std::size_t i = 0; i < scene.inlier_count; ++i) {
        EXPECT_LT(alphashape::sfm::fundamental_error_px(result.F, scene.p1[i], scene.p2[i]), 2.0);
    }
}

TEST(Fundamental, SucceedsWhereAWrongFocalSeedBreaksTheEssentialMatrix) {
    // The product case: the lens focal is a rough default (60% too long) and the
    // pair has a few degrees of relative rotation. Bearings computed with the
    // wrong focal cannot satisfy an essential matrix within the pixel threshold,
    // while a fundamental matrix fits the correspondences exactly.
    const PairScene scene = make_pair(800.0, 80, 0);
    const double wrong_focal = 800.0;
    std::vector<Eigen::Vector3d> b1, b2;
    for (std::size_t i = 0; i < scene.p1.size(); ++i) {
        const Eigen::Vector3d a((scene.p1[i].x() - 240.0) / wrong_focal,
                                (scene.p1[i].y() - 180.0) / wrong_focal, 1.0);
        const Eigen::Vector3d b((scene.p2[i].x() - 240.0) / wrong_focal,
                                (scene.p2[i].y() - 180.0) / wrong_focal, 1.0);
        b1.push_back(a.normalized());
        b2.push_back(b.normalized());
    }
    alphashape::sfm::RansacOptions essential_options;
    essential_options.threshold_rad = 2.0 / wrong_focal;
    essential_options.seed = 3;
    const alphashape::sfm::EssentialResult essential =
        alphashape::sfm::estimate_essential_ransac(b1, b2, essential_options);
    EXPECT_LT(essential.inlier_count, scene.inlier_count / 2)
        << "the essential matrix should reject most true matches under a wrong focal";

    alphashape::sfm::FundamentalOptions options;
    options.threshold_px = 2.0;
    options.seed = 3;
    const alphashape::sfm::FundamentalResult fundamental =
        alphashape::sfm::estimate_fundamental_ransac(scene.p1, scene.p2, options);
    EXPECT_TRUE(fundamental.success);
    EXPECT_GE(fundamental.inlier_count, scene.inlier_count - 2);
}

TEST(Fundamental, RejectsInconsistentCorrespondences) {
    std::vector<Eigen::Vector2d> p1, p2;
    std::uint64_t state = 0x123456789abcdef0ULL;
    const auto next = [&state]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };
    for (int i = 0; i < 60; ++i) {
        p1.emplace_back(static_cast<double>(next() % 480), static_cast<double>(next() % 360));
        p2.emplace_back(static_cast<double>(next() % 480), static_cast<double>(next() % 360));
    }
    alphashape::sfm::FundamentalOptions options;
    options.threshold_px = 2.0;
    options.seed = 5;
    const alphashape::sfm::FundamentalResult result =
        alphashape::sfm::estimate_fundamental_ransac(p1, p2, options);
    EXPECT_LT(result.inlier_count, 10U);
}

TEST(Fundamental, DeterministicForASeed) {
    const PairScene scene = make_pair(800.0, 60, 30);
    alphashape::sfm::FundamentalOptions options;
    options.threshold_px = 2.0;
    options.seed = 11;
    options.progressive = true;
    const auto a = alphashape::sfm::estimate_fundamental_ransac(scene.p1, scene.p2, options);
    const auto b = alphashape::sfm::estimate_fundamental_ransac(scene.p1, scene.p2, options);
    EXPECT_EQ(a.inlier_count, b.inlier_count);
    EXPECT_EQ(a.inliers, b.inliers);
    EXPECT_TRUE(a.F == b.F);
}

TEST(Fundamental, ValidatesInput) {
    std::vector<Eigen::Vector2d> p(4, Eigen::Vector2d::Zero());
    alphashape::sfm::FundamentalOptions options;
    options.threshold_px = 2.0;
    const auto short_result = alphashape::sfm::estimate_fundamental_ransac(p, p, options);
    EXPECT_FALSE(short_result.success);
    options.threshold_px = 0.0;
    EXPECT_THROW(alphashape::sfm::estimate_fundamental_ransac(p, p, options),
                 alphashape::ValueError);
}
