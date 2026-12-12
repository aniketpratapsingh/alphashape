#include "common/algorithm/mesh/histogram_ray.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace alphashape::meshing::detail {

double histogram_bin_centre(const int k, const int bins) {
    if (bins <= 1) {
        return 0.0;
    }
    return -1.0 + 2.0 * static_cast<double>(k) / static_cast<double>(bins - 1);
}

int histogram_bin_of(const double f, const int bins) {
    const double scaled = 0.5 * (f + 1.0) * static_cast<double>(bins - 1);
    int index = static_cast<int>(std::lround(scaled));
    index = std::max(0, std::min(bins - 1, index));
    return index;
}

void histogram_ray_samples(const GridSpec& grid, const Eigen::Vector3d& camera_centre,
                           const Eigen::Vector3d& direction, const double depth,
                           const double band, const double truncation, const double step, const int bins,
                           std::vector<HistogramRaySample>& out) {
    out.clear();
    const double t_begin = depth - band;
    const double t_end = depth + truncation;
    std::size_t previous = std::numeric_limits<std::size_t>::max();
    for (double t = t_begin; t <= t_end; t += step) {
        const Eigen::Vector3d point = camera_centre + t * direction;
        const Eigen::Vector3d local = (point - grid.origin) / grid.voxel;
        const int vx = static_cast<int>(std::floor(local.x()));
        const int vy = static_cast<int>(std::floor(local.y()));
        const int vz = static_cast<int>(std::floor(local.z()));
        if (!grid.contains(vx, vy, vz)) {
            continue;
        }
        const std::size_t index = grid.index(vx, vy, vz);
        if (index == previous) {
            continue;  // same voxel as the previous sample on this ray
        }
        previous = index;

        const double along = (grid.centre(vx, vy, vz) - camera_centre).dot(direction);
        const double signed_distance = depth - along;
        const double ratio = signed_distance / truncation;
        const double clamped = std::max(-1.0, std::min(1.0, ratio));
        HistogramRaySample sample;
        sample.x = vx;
        sample.y = vy;
        sample.z = vz;
        sample.bin = histogram_bin_of(clamped, bins);
        sample.side = ratio > 1.0 ? 1 : (ratio < -1.0 ? -1 : 0);
        out.push_back(sample);
    }
}

}  // namespace alphashape::meshing::detail
