#pragma once

// A small bounding-volume hierarchy over triangles, for visibility queries.
//
// Built once with a median split along the widest axis of the triangle centroids;
// queried with any_hit(), which answers "does this segment touch any triangle"
// without finding the nearest one. Header-only: it is a few dozen lines and used
// by baking code that only needs occlusion tests.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace alphashape {

class TriangleBvh {
public:
    /// Build over `faces` (indices into `vertices`); the triangle corners are copied.
    TriangleBvh(const std::vector<Eigen::Vector3d>& vertices,
                const std::vector<Eigen::Vector3i>& faces) {
        tris_.reserve(faces.size());
        for (const Eigen::Vector3i& f : faces) {
            tris_.push_back({vertices[static_cast<std::size_t>(f.x())],
                             vertices[static_cast<std::size_t>(f.y())],
                             vertices[static_cast<std::size_t>(f.z())]});
        }
        order_.resize(tris_.size());
        for (std::size_t i = 0; i < order_.size(); ++i) {
            order_[i] = static_cast<std::int32_t>(i);
        }
        if (!tris_.empty()) {
            nodes_.reserve(2 * tris_.size() / kLeafSize + 2);
            build(0, tris_.size());
        }
    }

    /// True when the segment origin + t * dir, t in (0, t_max), crosses a
    /// triangle. `dir` need not be unit length; t_max is in units of `dir`.
    bool any_hit(const Eigen::Vector3d& origin, const Eigen::Vector3d& dir, double t_max) const {
        if (nodes_.empty()) {
            return false;
        }
        const Eigen::Vector3d inv(1.0 / (dir.x() != 0.0 ? dir.x() : 1e-300),
                                  1.0 / (dir.y() != 0.0 ? dir.y() : 1e-300),
                                  1.0 / (dir.z() != 0.0 ? dir.z() : 1e-300));
        std::int32_t stack[64];
        int top = 0;
        stack[top++] = 0;
        while (top > 0) {
            const Node& node = nodes_[static_cast<std::size_t>(stack[--top])];
            if (!hits_box(node, origin, inv, t_max)) {
                continue;
            }
            if (node.count > 0) {
                for (std::int32_t i = 0; i < node.count; ++i) {
                    const Tri& t = tris_[static_cast<std::size_t>(
                        order_[static_cast<std::size_t>(node.first + i)])];
                    if (hits_triangle(t, origin, dir, t_max)) {
                        return true;
                    }
                }
            } else if (top + 2 <= 64) {
                stack[top++] = node.first;
                stack[top++] = node.right;
            }
        }
        return false;
    }

private:
    static constexpr std::size_t kLeafSize = 4;

    struct Tri {
        Eigen::Vector3d a, b, c;
    };
    struct Node {
        Eigen::Vector3d lo, hi;
        std::int32_t first = 0;  // leaf: first slot in order_; inner: left child
        std::int32_t right = 0;  // inner: right child
        std::int32_t count = 0;  // leaf: triangle count; inner: 0
    };

    static bool hits_box(const Node& n, const Eigen::Vector3d& o, const Eigen::Vector3d& inv,
                         double t_max) {
        double t0 = 0.0;
        double t1 = t_max;
        for (int k = 0; k < 3; ++k) {
            double a = (n.lo[k] - o[k]) * inv[k];
            double b = (n.hi[k] - o[k]) * inv[k];
            if (a > b) {
                std::swap(a, b);
            }
            t0 = std::max(t0, a);
            t1 = std::min(t1, b);
            if (t0 > t1) {
                return false;
            }
        }
        return true;
    }

    static bool hits_triangle(const Tri& t, const Eigen::Vector3d& o, const Eigen::Vector3d& d,
                              double t_max) {
        const Eigen::Vector3d e1 = t.b - t.a;
        const Eigen::Vector3d e2 = t.c - t.a;
        const Eigen::Vector3d p = d.cross(e2);
        const double det = e1.dot(p);
        if (std::abs(det) < 1e-18) {
            return false;
        }
        const double inv_det = 1.0 / det;
        const Eigen::Vector3d s = o - t.a;
        const double u = s.dot(p) * inv_det;
        if (u < 0.0 || u > 1.0) {
            return false;
        }
        const Eigen::Vector3d q = s.cross(e1);
        const double v = d.dot(q) * inv_det;
        if (v < 0.0 || u + v > 1.0) {
            return false;
        }
        const double dist = e2.dot(q) * inv_det;
        return dist > 0.0 && dist < t_max;
    }

    std::int32_t build(std::size_t begin, std::size_t end) {
        const std::int32_t index = static_cast<std::int32_t>(nodes_.size());
        nodes_.emplace_back();
        Eigen::Vector3d lo = Eigen::Vector3d::Constant(1e300);
        Eigen::Vector3d hi = Eigen::Vector3d::Constant(-1e300);
        Eigen::Vector3d clo = lo;
        Eigen::Vector3d chi = hi;
        for (std::size_t i = begin; i < end; ++i) {
            const Tri& t = tris_[static_cast<std::size_t>(order_[i])];
            lo = lo.cwiseMin(t.a).cwiseMin(t.b).cwiseMin(t.c);
            hi = hi.cwiseMax(t.a).cwiseMax(t.b).cwiseMax(t.c);
            const Eigen::Vector3d c = (t.a + t.b + t.c) / 3.0;
            clo = clo.cwiseMin(c);
            chi = chi.cwiseMax(c);
        }
        nodes_[static_cast<std::size_t>(index)].lo = lo;
        nodes_[static_cast<std::size_t>(index)].hi = hi;
        if (end - begin <= kLeafSize) {
            nodes_[static_cast<std::size_t>(index)].first = static_cast<std::int32_t>(begin);
            nodes_[static_cast<std::size_t>(index)].count = static_cast<std::int32_t>(end - begin);
            return index;
        }
        int axis = 0;
        (chi - clo).maxCoeff(&axis);
        const std::size_t mid = begin + (end - begin) / 2;
        std::nth_element(order_.begin() + static_cast<std::ptrdiff_t>(begin),
                         order_.begin() + static_cast<std::ptrdiff_t>(mid),
                         order_.begin() + static_cast<std::ptrdiff_t>(end),
                         [&](std::int32_t x, std::int32_t y) {
                             const Tri& a = tris_[static_cast<std::size_t>(x)];
                             const Tri& b = tris_[static_cast<std::size_t>(y)];
                             return (a.a[axis] + a.b[axis] + a.c[axis]) <
                                    (b.a[axis] + b.b[axis] + b.c[axis]);
                         });
        const std::int32_t left = build(begin, mid);
        const std::int32_t right = build(mid, end);
        nodes_[static_cast<std::size_t>(index)].first = left;
        nodes_[static_cast<std::size_t>(index)].right = right;
        return index;
    }

    std::vector<Tri> tris_;
    std::vector<std::int32_t> order_;
    std::vector<Node> nodes_;
};

}  // namespace alphashape
