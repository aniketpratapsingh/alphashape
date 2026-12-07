#include "common/algorithm/point_cloud/statistics.hpp"

#include <cmath>
#include <limits>

#include "base/utils/error.hpp"

namespace alphashape::cloud {

Statistics compute_statistics(const PointCloud& cloud) {
    validate_attributes(cloud);
    Statistics stats;
    stats.count = cloud.points.size();
    if (stats.count == 0) {
        return stats;
    }
    Eigen::Vector3d lo = cloud.points.front();
    Eigen::Vector3d hi = cloud.points.front();
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    for (const Eigen::Vector3d& p : cloud.points) {
        lo = lo.cwiseMin(p);
        hi = hi.cwiseMax(p);
        sum += p;
    }
    stats.min = lo;
    stats.max = hi;
    stats.centroid = sum / static_cast<double>(stats.count);
    for (const std::uint8_t c : cloud.classes) {
        if (c < kPointClassCount) {
            ++stats.per_class[c];
        }
    }
    if (!cloud.confidence.empty()) {
        double total = 0.0;
        for (const float c : cloud.confidence) {
            total += static_cast<double>(c);
        }
        stats.mean_confidence = static_cast<float>(total / static_cast<double>(stats.count));
    }
    return stats;
}

std::optional<std::size_t> pick_point(const PointCloud& cloud, const Eigen::Vector3d& origin,
                                      const Eigen::Vector3d& direction, double radius) {
    const double norm = direction.norm();
    if (!(norm > 0.0) || !std::isfinite(norm) || !(radius >= 0.0)) {
        return std::nullopt;
    }
    const Eigen::Vector3d dir = direction / norm;
    const double r2 = radius * radius;
    double best_t = std::numeric_limits<double>::infinity();
    std::optional<std::size_t> best;
    for (std::size_t i = 0; i < cloud.points.size(); ++i) {
        const Eigen::Vector3d rel = cloud.points[i] - origin;
        const double t = rel.dot(dir);
        if (t < 0.0 || !(t < best_t)) {
            continue;
        }
        if ((rel - t * dir).squaredNorm() <= r2) {
            best_t = t;
            best = i;
        }
    }
    return best;
}

}  // namespace alphashape::cloud
