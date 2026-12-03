#include "common/algorithm/point_cloud/features.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

#include <Eigen/Eigenvalues>

#include "base/algorithm/kdtree.hpp"
#include "base/utils/error.hpp"
#include "base/utils/omp.hpp"

namespace alphashape::point_classification {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr std::size_t kSpacingSamples = 2000;
constexpr std::uint64_t kAxisBits = 21;
constexpr double kMaxAxisCells = 2097151.0;  // 2^21 - 1

/// One weighted centroid per occupied voxel of edge `voxel`.
void thin_cloud(const std::vector<Eigen::Vector3d>& points, double voxel,
                std::vector<Eigen::Vector3d>& reps, std::vector<double>& weights) {
    reps.clear();
    weights.clear();
    if (points.empty()) {
        return;
    }
    Eigen::Vector3d lo = points[0];
    Eigen::Vector3d hi = points[0];
    for (const Eigen::Vector3d& p : points) {
        lo = lo.cwiseMin(p);
        hi = hi.cwiseMax(p);
    }
    // Three 21-bit cell coordinates pack into one 64-bit key; widen the voxel for an
    // extent that would not fit.
    const double extent = (hi - lo).maxCoeff();
    const double edge = std::max(voxel, extent / kMaxAxisCells * 1.0000001);
    std::vector<std::pair<std::uint64_t, std::uint32_t>> keyed(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        const Eigen::Vector3d cell = ((points[i] - lo) / edge).array().floor().matrix();
        const std::uint64_t cx = static_cast<std::uint64_t>(cell.x());
        const std::uint64_t cy = static_cast<std::uint64_t>(cell.y());
        const std::uint64_t cz = static_cast<std::uint64_t>(cell.z());
        keyed[i] = {(cx << (2 * kAxisBits)) | (cy << kAxisBits) | cz,
                    static_cast<std::uint32_t>(i)};
    }
    std::sort(keyed.begin(), keyed.end());
    std::size_t begin = 0;
    while (begin < keyed.size()) {
        std::size_t end = begin;
        Eigen::Vector3d sum = Eigen::Vector3d::Zero();
        while (end < keyed.size() && keyed[end].first == keyed[begin].first) {
            sum += points[keyed[end].second];
            ++end;
        }
        const double count = static_cast<double>(end - begin);
        reps.push_back(sum / count);
        weights.push_back(count);
        begin = end;
    }
}

}  // namespace

NeighbourhoodShape neighbourhood_shape(const std::vector<Eigen::Vector3d>& points,
                                       const std::vector<double>& weights) {
    NeighbourhoodShape shape;
    if (points.size() < 3) {
        return shape;
    }
    const bool weighted = weights.size() == points.size();
    double total = 0.0;
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < points.size(); ++i) {
        const double w = weighted ? weights[i] : 1.0;
        total += w;
        mean += w * points[i];
    }
    mean /= total;
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (std::size_t i = 0; i < points.size(); ++i) {
        const double w = weighted ? weights[i] : 1.0;
        const Eigen::Vector3d d = points[i] - mean;
        cov += w * (d * d.transpose());
    }
    cov /= total;
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);
    // Ascending eigenvalues; clamp the tiny negatives rounding can produce.
    const double e3 = std::max(solver.eigenvalues()[0], 0.0);
    const double e2 = std::max(solver.eigenvalues()[1], 0.0);
    const double e1 = std::max(solver.eigenvalues()[2], 0.0);
    if (!(e1 > 0.0)) {
        return shape;
    }
    shape.valid = true;
    shape.l1 = e1;
    shape.l2 = e2;
    shape.l3 = e3;
    shape.normal_z = std::fabs(solver.eigenvectors().col(0)[2]);
    shape.linearity = (e1 - e2) / e1;
    shape.planarity = (e2 - e3) / e1;
    shape.sphericity = e3 / e1;
    return shape;
}

double median_spacing(const std::vector<Eigen::Vector3d>& points) {
    if (points.size() < 2) {
        return 1.0;
    }
    const KdTree tree = KdTree::build(points);
    const std::size_t stride = std::max<std::size_t>(1, points.size() / kSpacingSamples);
    std::vector<double> nearest;
    std::vector<std::size_t> idx;
    std::vector<double> d2;
    for (std::size_t i = 0; i < points.size(); i += stride) {
        tree.knn(points[i], 2, &idx, &d2);
        if (d2.size() == 2) {
            nearest.push_back(std::sqrt(d2[1]));
        }
    }
    if (!nearest.empty()) {
        const auto mid = nearest.begin() + static_cast<std::ptrdiff_t>(nearest.size() / 2);
        std::nth_element(nearest.begin(), mid, nearest.end());
        if (*mid > 0.0) {
            return *mid;
        }
    }
    // Duplicate points everywhere: fall back to the mean spacing of the bounding box.
    Eigen::Vector3d lo = points[0];
    Eigen::Vector3d hi = points[0];
    for (const Eigen::Vector3d& p : points) {
        lo = lo.cwiseMin(p);
        hi = hi.cwiseMax(p);
    }
    const double diagonal = (hi - lo).norm();
    const double fallback = diagonal / std::cbrt(static_cast<double>(points.size()));
    return fallback > 0.0 ? fallback : 1.0;
}

std::vector<double> default_radii(const std::vector<Eigen::Vector3d>& points) {
    const double r0 = 3.0 * median_spacing(points);
    std::vector<double> radii;
    double scale = 1.0;
    for (int s = 0; s < kFeatureScales; ++s) {
        radii.push_back(r0 * scale);
        scale *= 2.0;
    }
    return radii;
}

PointFeatures compute_features(const PointCloud& cloud, const FeatureOptions& options) {
    PointFeatures out;
    out.point_count = cloud.points.size();
    if (options.neighbours < 3) {
        throw ValueError("features: neighbours must be at least 3");
    }
    std::vector<double> radii = options.radii;
    if (radii.empty()) {
        radii = default_radii(cloud.points);
    }
    if (radii.size() != static_cast<std::size_t>(kFeatureScales)) {
        throw ValueError("features: expected " + std::to_string(kFeatureScales) + " radii, got " +
                         std::to_string(radii.size()));
    }
    for (const double r : radii) {
        if (!(r > 0.0) || !std::isfinite(r)) {
            throw ValueError("features: radii must be positive and finite");
        }
    }
    const std::size_t n = cloud.points.size();
    out.values.assign(n * static_cast<std::size_t>(kFeatureCount), 0.0F);
    if (n == 0) {
        return out;
    }

    const double voxel_per_radius = std::sqrt(kPi / static_cast<double>(options.neighbours));
    std::vector<Eigen::Vector3d> reps;
    std::vector<double> weights;
    for (int s = 0; s < kFeatureScales; ++s) {
        const double radius = radii[static_cast<std::size_t>(s)];
        thin_cloud(cloud.points, radius * voxel_per_radius, reps, weights);
        const KdTree tree = KdTree::build(reps);
        const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(n);
#pragma omp parallel for schedule(dynamic, 256)
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const std::size_t row = static_cast<std::size_t>(i);
            std::vector<std::size_t> idx;
            tree.radius_search(cloud.points[row], radius, &idx, nullptr);
            std::vector<Eigen::Vector3d> local;
            std::vector<double> local_w;
            local.reserve(idx.size());
            local_w.reserve(idx.size());
            for (const std::size_t j : idx) {
                local.push_back(reps[j]);
                local_w.push_back(weights[j]);
            }
            const NeighbourhoodShape shape = neighbourhood_shape(local, local_w);
            if (shape.valid) {
                float* dst = &out.values[row * static_cast<std::size_t>(kFeatureCount) +
                                         static_cast<std::size_t>(s * kFeaturesPerScale)];
                dst[0] = static_cast<float>(shape.normal_z);
                dst[1] = static_cast<float>(shape.linearity);
                dst[2] = static_cast<float>(shape.planarity);
                dst[3] = static_cast<float>(shape.sphericity);
            }
        }
    }
    return out;
}

}  // namespace alphashape::point_classification
