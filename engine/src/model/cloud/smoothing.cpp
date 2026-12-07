#include "model/cloud/smoothing.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Eigenvalues>

#include "base/algorithm/kdtree.hpp"
#include "base/utils/error.hpp"
#include "base/utils/omp.hpp"

namespace alphashape::cloud {
namespace {

/// Unit normal of the best-fit plane through `idx` (points of the cloud) and the
/// rms distance of those points from it. Degenerate sets give +Z and a zero rms.
struct LocalPlane {
    Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    double rms = 0.0;
    bool valid = false;
};

LocalPlane fit_local_plane(const std::vector<Eigen::Vector3d>& points,
                           const std::vector<std::size_t>& idx) {
    LocalPlane plane;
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
    plane.centroid = mean;
    if (solver.info() != Eigen::Success) {
        return plane;
    }
    const Eigen::Vector3d values = solver.eigenvalues();  // ascending
    if (!(values[1] > 0.0)) {
        return plane;  // coincident or collinear points: no plane
    }
    plane.normal = solver.eigenvectors().col(0).normalized();
    plane.rms = std::sqrt(std::max(0.0, values[0]) / static_cast<double>(idx.size()));
    plane.valid = true;
    return plane;
}

double median_of(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    const auto mid = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), mid, values.end());
    return *mid;
}

}  // namespace

std::size_t smooth_points(PointCloud& cloud, const SmoothOptions& options) {
    if (!std::isfinite(options.strength) || options.strength < 0.0 || options.strength > 1.0) {
        throw ValueError("smooth points: strength must be within 0..1");
    }
    if (options.neighbours < 3) {
        throw ValueError("smooth points: neighbours must be at least 3");
    }
    const std::size_t n = cloud.points.size();
    if (n < 4 || options.strength == 0.0) {
        return 0;
    }
    const KdTree tree = KdTree::build(cloud.points);
    const std::size_t k = std::min<std::size_t>(static_cast<std::size_t>(options.neighbours) + 1, n);

    // Pass 1: the plane residual of each point's neighbourhood and the distance to its
    // farthest neighbour. Their medians give the cloud's noise level and point spacing.
    std::vector<double> rms(n, 0.0);
    std::vector<double> reach(n, 0.0);
    const std::int64_t count = static_cast<std::int64_t>(n);
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count; ++i) {
        std::vector<std::size_t> idx;
        std::vector<double> d2;
        tree.knn(cloud.points[static_cast<std::size_t>(i)], static_cast<int>(k), &idx, &d2);
        if (idx.size() < 3) {
            continue;
        }
        const LocalPlane plane = fit_local_plane(cloud.points, idx);
        rms[static_cast<std::size_t>(i)] = plane.rms;
        reach[static_cast<std::size_t>(i)] = std::sqrt(d2.back());
    }
    // A plane fit through k noisy points leaves a residual of sqrt((k-3)/k) of the
    // noise sigma, so scale the median back up. The floor keeps a noise-free cloud
    // (median residual 0) from letting far-off-plane neighbours back in.
    const double correction =
        k > 3 ? std::sqrt(static_cast<double>(k) / static_cast<double>(k - 3)) : 1.0;
    const double noise = median_of(rms) * correction;
    const double spacing = median_of(reach);
    const double range_sigma = std::max(3.0 * noise, 0.02 * spacing);
    if (!(range_sigma > 0.0)) {
        return 0;  // every point coincides
    }

    // Pass 2: the displacement of every point, from the input positions.
    std::vector<Eigen::Vector3d> moved(n);
    std::vector<std::uint8_t> changed(n, 0);
#pragma omp parallel for schedule(static)
    for (std::int64_t ii = 0; ii < count; ++ii) {
        const std::size_t i = static_cast<std::size_t>(ii);
        const Eigen::Vector3d& p = cloud.points[i];
        moved[i] = p;
        std::vector<std::size_t> idx;
        std::vector<double> d2;
        tree.knn(p, static_cast<int>(k), &idx, &d2);
        if (idx.size() < 3 || !(d2.back() > 0.0)) {
            continue;
        }
        const LocalPlane plane = fit_local_plane(cloud.points, idx);
        if (!plane.valid) {
            continue;
        }
        const double spatial_var = d2.back();  // sigma = the distance to the farthest neighbour
        double weight_sum = 1.0;  // the point itself: weight 1, offset 0
        double offset_sum = 0.0;
        for (std::size_t m = 0; m < idx.size(); ++m) {
            if (idx[m] == i) {
                continue;
            }
            const double h = plane.normal.dot(cloud.points[idx[m]] - p);
            const double w = std::exp(-d2[m] / (2.0 * spatial_var)) *
                             std::exp(-h * h / (2.0 * range_sigma * range_sigma));
            weight_sum += w;
            offset_sum += w * h;
        }
        const double step = options.strength * offset_sum / weight_sum;
        if (step != 0.0) {
            moved[i] = p + step * plane.normal;
            changed[i] = 1;
        }
    }
    std::size_t moved_count = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (changed[i] != 0) {
            cloud.points[i] = moved[i];
            ++moved_count;
        }
    }
    return moved_count;
}

}  // namespace alphashape::cloud
