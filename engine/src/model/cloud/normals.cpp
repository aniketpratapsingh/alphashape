#include "model/cloud/normals.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <queue>
#include <utility>

#include <Eigen/Eigenvalues>

#include "base/algorithm/kdtree.hpp"
#include "base/utils/error.hpp"
#include "base/utils/omp.hpp"

namespace alphashape::cloud {
namespace {

struct Fit {
    Eigen::Vector3f normal = Eigen::Vector3f::UnitZ();
    float curvature = 0.0F;
};

Fit fit_plane(const std::vector<Eigen::Vector3d>& points, const std::vector<std::size_t>& idx) {
    Fit fit;
    if (idx.size() < 3) {
        return fit;
    }
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (const std::size_t j : idx) {
        mean += points[j];
    }
    mean /= static_cast<double>(idx.size());
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (const std::size_t j : idx) {
        const Eigen::Vector3d d = points[j] - mean;
        cov += d * d.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);
    if (solver.info() != Eigen::Success) {
        return fit;
    }
    const Eigen::Vector3d values = solver.eigenvalues();  // ascending
    const double total = values.sum();
    if (!(total > 0.0) || !(values[1] > 0.0)) {
        return fit;  // all points coincide or lie on a line: the plane is undefined
    }
    Eigen::Vector3d n = solver.eigenvectors().col(0);
    // Fix the sign so the fit is deterministic whatever the solver returns.
    int major = 0;
    for (int a = 1; a < 3; ++a) {
        if (std::abs(n[a]) > std::abs(n[major])) {
            major = a;
        }
    }
    if (n[major] < 0.0) {
        n = -n;
    }
    fit.normal = n.normalized().cast<float>();
    fit.curvature = static_cast<float>(std::max(0.0, values[0]) / total);
    return fit;
}

struct Edge {
    float weight;
    std::size_t from;
    std::size_t to;
    bool operator>(const Edge& o) const {
        if (weight != o.weight) {
            return weight > o.weight;
        }
        if (to != o.to) {
            return to > o.to;
        }
        return from > o.from;
    }
};
using EdgeQueue = std::priority_queue<Edge, std::vector<Edge>, std::greater<Edge>>;

/// Hoppe-style consistent orientation: Prim's walk over the kNN graph, cheapest
/// edge first, flipping each reached normal to agree with the one it was reached
/// from. Each connected component starts at its highest point, facing +Z.
void orient_by_propagation(PointCloud& cloud, const KdTree& tree, int k) {
    const std::size_t n = cloud.points.size();
    std::vector<std::uint8_t> done(n, 0);
    std::vector<std::size_t> by_height(n);
    for (std::size_t i = 0; i < n; ++i) {
        by_height[i] = i;
    }
    std::stable_sort(by_height.begin(), by_height.end(), [&](std::size_t a, std::size_t b) {
        return cloud.points[a].z() > cloud.points[b].z();
    });

    std::vector<std::size_t> idx;
    const auto push_edges = [&](std::size_t from, EdgeQueue& q) {
        tree.knn(cloud.points[from], k + 1, &idx, nullptr);
        for (const std::size_t to : idx) {
            if (to != from && done[to] == 0) {
                const float dot = std::abs(cloud.normals[from].dot(cloud.normals[to]));
                q.push(Edge{1.0F - dot, from, to});
            }
        }
    };
    for (const std::size_t seed : by_height) {
        if (done[seed] != 0) {
            continue;
        }
        if (cloud.normals[seed].z() < 0.0F) {
            cloud.normals[seed] = -cloud.normals[seed];
        }
        done[seed] = 1;
        EdgeQueue queue;
        push_edges(seed, queue);
        while (!queue.empty()) {
            const Edge e = queue.top();
            queue.pop();
            if (done[e.to] != 0) {
                continue;
            }
            if (cloud.normals[e.from].dot(cloud.normals[e.to]) < 0.0F) {
                cloud.normals[e.to] = -cloud.normals[e.to];
            }
            done[e.to] = 1;
            push_edges(e.to, queue);
        }
    }
}

}  // namespace

void calculate_normals(PointCloud& cloud, const NormalOptions& options) {
    if (options.neighbours < 3) {
        throw ValueError("normals: neighbours must be at least 3");
    }
    if (options.orientation_neighbours < 1) {
        throw ValueError("normals: orientation_neighbours must be at least 1");
    }
    const std::size_t n = cloud.points.size();
    cloud.normals.assign(n, Eigen::Vector3f::UnitZ());
    if (options.curvature != nullptr) {
        options.curvature->assign(n, 0.0F);
    }
    if (n == 0) {
        return;
    }
    const KdTree tree = KdTree::build(cloud.points);
    const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(n);
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < count; ++i) {
        const std::size_t row = static_cast<std::size_t>(i);
        std::vector<std::size_t> idx;
        tree.knn(cloud.points[row], options.neighbours, &idx, nullptr);
        const Fit fit = fit_plane(cloud.points, idx);
        cloud.normals[row] = fit.normal;
        if (options.curvature != nullptr) {
            (*options.curvature)[row] = fit.curvature;
        }
    }
    if (!options.orient) {
        return;
    }
    orient_by_propagation(cloud, tree, options.orientation_neighbours);
    if (!options.camera_centres.empty() && cloud.source_camera.size() == n) {
        for (std::size_t i = 0; i < n; ++i) {
            const auto it = options.camera_centres.find(cloud.source_camera[i]);
            if (it == options.camera_centres.end()) {
                continue;
            }
            const Eigen::Vector3f to_camera = (it->second - cloud.points[i]).cast<float>();
            if (cloud.normals[i].dot(to_camera) < 0.0F) {
                cloud.normals[i] = -cloud.normals[i];
            }
        }
    }
}

std::size_t align_normals_to(PointCloud& cloud, const Eigen::Vector3d& centre) {
    if (cloud.normals.size() != cloud.points.size()) {
        throw ValueError("normals: the point cloud has no normals");
    }
    std::size_t flipped = 0;
    for (std::size_t i = 0; i < cloud.points.size(); ++i) {
        const Eigen::Vector3f to_camera = (centre - cloud.points[i]).cast<float>();
        if (cloud.normals[i].dot(to_camera) < 0.0F) {
            cloud.normals[i] = -cloud.normals[i];
            ++flipped;
        }
    }
    return flipped;
}

void invert_normals(PointCloud& cloud) {
    for (Eigen::Vector3f& n : cloud.normals) {
        n = -n;
    }
}

}  // namespace alphashape::cloud
