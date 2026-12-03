#pragma once

// A static 3-D k-d tree (WP-15.14): median split on the widest axis, leaves of at
// most 16 points. Built once, queried many times; every query is const and touches
// no shared mutable state, so concurrent queries from several threads are safe.
//
// This is the engine's one k-d tree. Feature extraction (M15), ground
// classification and view-selection prefiltering (M16, M18) all use it.

#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

namespace alphashape {

class KdTree {
public:
    /// An empty tree (size() == 0; every query returns nothing).
    KdTree() = default;

    /// Builds the tree over a copy of `points`. Indices reported by queries are
    /// positions in this vector. Deterministic: the same input gives the same tree.
    static KdTree build(const std::vector<Eigen::Vector3d>& points);

    /// The k nearest points to `q`, nearest first (ties by index). `idx` and `d2`
    /// (squared distances) are replaced; `d2` may be null. Fewer than k entries are
    /// returned when the tree holds fewer than k points.
    void knn(const Eigen::Vector3d& q, int k, std::vector<std::size_t>* idx,
             std::vector<double>* d2) const;

    /// Every point within `radius` of `q` (inclusive), nearest first (ties by
    /// index). `d2` may be null.
    void radius_search(const Eigen::Vector3d& q, double radius, std::vector<std::size_t>* idx,
                       std::vector<double>* d2) const;

    std::size_t size() const { return points_.size(); }

private:
    struct Node {
        double split = 0.0;
        std::uint32_t begin = 0;  ///< range into order_ (leaves)
        std::uint32_t end = 0;
        std::uint32_t left = 0;   ///< child node indices (inner nodes)
        std::uint32_t right = 0;
        int axis = -1;            ///< -1 for a leaf
    };

    struct KnnState;
    struct RadiusState;

    std::uint32_t build_node(std::uint32_t begin, std::uint32_t end);
    void search_knn(std::uint32_t node, KnnState& state) const;
    void search_radius(std::uint32_t node, RadiusState& state) const;

    std::vector<Eigen::Vector3d> points_;
    std::vector<std::uint32_t> order_;
    std::vector<Node> nodes_;
};

}  // namespace alphashape
