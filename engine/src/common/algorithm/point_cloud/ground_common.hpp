#pragma once

// Helpers shared by the two ground filters (internal to point_cloud/).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "common/algorithm/point_cloud/ground_filter.hpp"

namespace alphashape::ground::detail {

constexpr double kPi = 3.14159265358979323846;

inline double radians(double degrees) { return degrees * kPi / 180.0; }

/// Candidate flags with the defaults of ground_filter.hpp applied.
inline std::vector<std::uint8_t> resolve_candidate(std::size_t n,
                                                   const std::vector<std::uint8_t>& candidate,
                                                   const std::vector<std::uint8_t>& fixed) {
    std::vector<std::uint8_t> out(n, 1);
    if (!candidate.empty()) {
        out = candidate;
    }
    if (!fixed.empty()) {
        for (std::size_t i = 0; i < n; ++i) {
            if (fixed[i] != 0) {
                out[i] = 0;
            }
        }
    }
    return out;
}

/// A regular grid over the xy extent of a point subset.
struct Grid {
    double x0 = 0.0;
    double y0 = 0.0;
    double cell = 1.0;
    std::int64_t nx = 1;
    std::int64_t ny = 1;

    /// Grid covering the points selected by `use` (all when `use` is empty), padded
    /// by `margin` on every side.
    static Grid over(const std::vector<Eigen::Vector3d>& points,
                     const std::vector<std::uint8_t>& use, double cell, double margin) {
        double lo_x = 1e300;
        double lo_y = 1e300;
        double hi_x = -1e300;
        double hi_y = -1e300;
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (!use.empty() && use[i] == 0) {
                continue;
            }
            lo_x = std::min(lo_x, points[i].x());
            hi_x = std::max(hi_x, points[i].x());
            lo_y = std::min(lo_y, points[i].y());
            hi_y = std::max(hi_y, points[i].y());
        }
        Grid g;
        g.cell = cell;
        g.x0 = lo_x - margin;
        g.y0 = lo_y - margin;
        g.nx = std::max<std::int64_t>(1, static_cast<std::int64_t>((hi_x + margin - g.x0) / cell) + 1);
        g.ny = std::max<std::int64_t>(1, static_cast<std::int64_t>((hi_y + margin - g.y0) / cell) + 1);
        return g;
    }

    std::int64_t col(double x) const {
        return std::clamp<std::int64_t>(static_cast<std::int64_t>(std::floor((x - x0) / cell)), 0,
                                        nx - 1);
    }
    std::int64_t row(double y) const {
        return std::clamp<std::int64_t>(static_cast<std::int64_t>(std::floor((y - y0) / cell)), 0,
                                        ny - 1);
    }
    std::int64_t index(const Eigen::Vector3d& p) const { return row(p.y()) * nx + col(p.x()); }
    std::int64_t cells() const { return nx * ny; }
};

}  // namespace alphashape::ground::detail
