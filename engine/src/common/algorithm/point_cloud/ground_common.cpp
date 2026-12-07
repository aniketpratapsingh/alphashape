#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/point_cloud/ground_common.hpp"
#include "common/algorithm/point_cloud/ground_filter.hpp"

namespace alphashape::ground {

void validate(const Options& options) {
    if (!(options.max_angle > 0.0 && options.max_angle < 90.0)) {
        throw ValueError("ClassifyGroundPoints: max_angle must be within (0, 90) degrees");
    }
    if (!(options.max_terrain_slope > 0.0 && options.max_terrain_slope < 90.0)) {
        throw ValueError("ClassifyGroundPoints: max_terrain_slope must be within (0, 90) degrees");
    }
    if (!(options.max_distance > 0.0) || !std::isfinite(options.max_distance)) {
        throw ValueError("ClassifyGroundPoints: max_distance must be greater than 0");
    }
    if (!(options.cell_size > 0.0) || !std::isfinite(options.cell_size)) {
        throw ValueError("ClassifyGroundPoints: cell_size must be greater than 0");
    }
    if (!(options.erosion_radius >= 0.0) || !std::isfinite(options.erosion_radius)) {
        throw ValueError("ClassifyGroundPoints: erosion_radius must not be negative");
    }
    if (options.rigidness < 1 || options.rigidness > 3) {
        throw ValueError("ClassifyGroundPoints: rigidness must be 1, 2 or 3");
    }
    if (options.max_passes < 1) {
        throw ValueError("ClassifyGroundPoints: max_passes must be at least 1");
    }
}

std::size_t drop_points_below_ground(const std::vector<Eigen::Vector3d>& points,
                                     std::vector<std::uint8_t>& candidate,
                                     const Options& options) {
    if (options.erosion_radius <= 0.0) {
        return 0;
    }
    const double inf = std::numeric_limits<double>::infinity();
    const detail::Grid grid = detail::Grid::over(points, candidate, options.erosion_radius, 0.0);
    // A grid this large would only be built for a degenerate radius; refuse rather
    // than allocate without bound.
    if (grid.cells() > 64'000'000) {
        throw ValueError("ClassifyGroundPoints: erosion_radius is too small for the cloud extent");
    }
    std::vector<double> minima(static_cast<std::size_t>(grid.cells()), inf);
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (candidate[i] != 0) {
            double& m = minima[static_cast<std::size_t>(grid.index(points[i]))];
            m = std::min(m, points[i].z());
        }
    }
    // Reference surface: the median of the occupied 3x3 cell minima around each cell.
    // A pit (low noise) is one cell minimum far below the median of its neighbours.
    const double tolerance =
        options.max_distance +
        1.5 * options.erosion_radius * std::tan(detail::radians(options.max_terrain_slope));
    std::vector<double> reference(minima.size(), inf);
    std::vector<double> window;
    for (std::int64_t r = 0; r < grid.ny; ++r) {
        for (std::int64_t c = 0; c < grid.nx; ++c) {
            window.clear();
            for (std::int64_t dr = -1; dr <= 1; ++dr) {
                for (std::int64_t dc = -1; dc <= 1; ++dc) {
                    const std::int64_t rr = r + dr;
                    const std::int64_t cc = c + dc;
                    if (rr < 0 || cc < 0 || rr >= grid.ny || cc >= grid.nx) {
                        continue;
                    }
                    const double m = minima[static_cast<std::size_t>(rr * grid.nx + cc)];
                    if (m != inf) {
                        window.push_back(m);
                    }
                }
            }
            if (!window.empty()) {
                std::sort(window.begin(), window.end());
                reference[static_cast<std::size_t>(r * grid.nx + c)] =
                    window[(window.size() - 1) / 2];
            }
        }
    }
    std::size_t dropped = 0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (candidate[i] == 0) {
            continue;
        }
        const double ref = reference[static_cast<std::size_t>(grid.index(points[i]))];
        if (ref != inf && points[i].z() < ref - tolerance) {
            candidate[i] = 0;
            ++dropped;
        }
    }
    return dropped;
}

}  // namespace alphashape::ground
