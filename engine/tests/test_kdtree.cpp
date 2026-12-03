// WP-15.14: the engine's k-d tree, checked against brute force.

#include <algorithm>
#include <cstddef>
#include <random>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "base/algorithm/kdtree.hpp"
#include "base/utils/portable_rng.hpp"

namespace alphashape {
namespace {

std::vector<Eigen::Vector3d> random_points(std::size_t n, unsigned seed) {
    std::mt19937 engine(seed);
    std::vector<Eigen::Vector3d> points;
    points.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = rng::uniform_real(engine, 0.0, 10.0);
        const double y = rng::uniform_real(engine, 0.0, 10.0);
        const double z = rng::uniform_real(engine, 0.0, 2.0);
        points.emplace_back(x, y, z);
    }
    return points;
}

std::vector<std::pair<double, std::size_t>> brute(const std::vector<Eigen::Vector3d>& points,
                                                  const Eigen::Vector3d& q) {
    std::vector<std::pair<double, std::size_t>> all;
    for (std::size_t i = 0; i < points.size(); ++i) {
        all.emplace_back((points[i] - q).squaredNorm(), i);
    }
    std::sort(all.begin(), all.end());
    return all;
}

TEST(KdTree, KnnMatchesBruteForce) {
    const std::vector<Eigen::Vector3d> points = random_points(2000, 11);
    const KdTree tree = KdTree::build(points);
    ASSERT_EQ(tree.size(), points.size());
    const std::vector<Eigen::Vector3d> queries = random_points(60, 12);
    for (const Eigen::Vector3d& q : queries) {
        std::vector<std::size_t> idx;
        std::vector<double> d2;
        tree.knn(q, 9, &idx, &d2);
        const auto expected = brute(points, q);
        ASSERT_EQ(idx.size(), 9U);
        ASSERT_EQ(d2.size(), 9U);
        for (std::size_t i = 0; i < 9; ++i) {
            EXPECT_EQ(idx[i], expected[i].second);
            EXPECT_DOUBLE_EQ(d2[i], expected[i].first);
        }
    }
}

TEST(KdTree, RadiusMatchesBruteForce) {
    const std::vector<Eigen::Vector3d> points = random_points(1500, 21);
    const KdTree tree = KdTree::build(points);
    const std::vector<Eigen::Vector3d> queries = random_points(40, 22);
    for (const Eigen::Vector3d& q : queries) {
        std::vector<std::size_t> idx;
        tree.radius_search(q, 0.8, &idx, nullptr);
        const auto expected = brute(points, q);
        std::size_t within = 0;
        while (within < expected.size() && expected[within].first <= 0.8 * 0.8) {
            ++within;
        }
        ASSERT_EQ(idx.size(), within);
        for (std::size_t i = 0; i < within; ++i) {
            EXPECT_EQ(idx[i], expected[i].second);
        }
    }
}

TEST(KdTree, EdgeCases) {
    const KdTree empty = KdTree::build({});
    std::vector<std::size_t> idx{1, 2, 3};
    empty.knn(Eigen::Vector3d::Zero(), 4, &idx, nullptr);
    EXPECT_TRUE(idx.empty());
    empty.radius_search(Eigen::Vector3d::Zero(), 1.0, &idx, nullptr);
    EXPECT_TRUE(idx.empty());

    const std::vector<Eigen::Vector3d> three = {
        {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {5.0, 0.0, 0.0}};
    const KdTree tree = KdTree::build(three);
    std::vector<double> d2;
    tree.knn(Eigen::Vector3d(0.9, 0.0, 0.0), 10, &idx, &d2);
    ASSERT_EQ(idx.size(), 3U);  // k beyond the point count returns every point
    EXPECT_EQ(idx[0], 1U);
    EXPECT_EQ(idx[1], 0U);
    EXPECT_EQ(idx[2], 2U);
    tree.knn(Eigen::Vector3d::Zero(), 0, &idx, &d2);
    EXPECT_TRUE(idx.empty());
}

TEST(KdTree, DuplicatePointsAreAllReturned) {
    std::vector<Eigen::Vector3d> points(100, Eigen::Vector3d(1.0, 2.0, 3.0));
    points.emplace_back(9.0, 9.0, 9.0);
    const KdTree tree = KdTree::build(points);
    std::vector<std::size_t> idx;
    tree.radius_search(Eigen::Vector3d(1.0, 2.0, 3.0), 0.1, &idx, nullptr);
    EXPECT_EQ(idx.size(), 100U);
    tree.knn(Eigen::Vector3d(1.0, 2.0, 3.0), 100, &idx, nullptr);
    EXPECT_EQ(idx.size(), 100U);
}

}  // namespace
}  // namespace alphashape
