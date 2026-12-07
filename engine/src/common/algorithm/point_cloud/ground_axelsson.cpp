// Adaptive TIN densification (Axelsson 2000). Seed a triangulation with the lowest
// point of every cell, then repeatedly add the points that sit close to the current
// surface and make a shallow angle with the facet they fall in, until a pass adds
// nothing (or the pass cap is reached).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "base/algorithm/delaunay2d.hpp"
#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/point_cloud/ground_common.hpp"
#include "common/algorithm/point_cloud/ground_filter.hpp"

namespace alphashape::ground {
namespace {

/// Candidate order that keeps consecutive points close in xy (boustrophedon rows of
/// a coarse grid), so the point-location walk of one point starts next to the answer
/// of the previous one.
std::vector<std::size_t> spatial_order(const std::vector<Eigen::Vector3d>& points,
                                       const std::vector<std::size_t>& indices, double cell) {
    std::vector<std::uint8_t> use(points.size(), 0);
    for (const std::size_t i : indices) {
        use[i] = 1;
    }
    const detail::Grid grid = detail::Grid::over(points, use, cell, 0.0);
    std::vector<std::pair<std::int64_t, std::size_t>> keyed;
    keyed.reserve(indices.size());
    for (const std::size_t i : indices) {
        const std::int64_t r = grid.row(points[i].y());
        std::int64_t c = grid.col(points[i].x());
        if (r % 2 != 0) {
            c = grid.nx - 1 - c;
        }
        keyed.emplace_back(r * grid.nx + c, i);
    }
    std::sort(keyed.begin(), keyed.end());
    std::vector<std::size_t> out;
    out.reserve(keyed.size());
    for (const auto& k : keyed) {
        out.push_back(k.second);
    }
    return out;
}

/// The lowest candidate of every cell that holds no fixed ground point.
std::vector<std::size_t> seed_points(const std::vector<Eigen::Vector3d>& points,
                                     const std::vector<std::uint8_t>& candidate,
                                     const std::vector<std::uint8_t>& fixed,
                                     const Options& options) {
    std::vector<std::uint8_t> any(points.size(), 1);
    const detail::Grid grid = detail::Grid::over(points, any, options.cell_size, 0.0);
    if (grid.cells() > 64'000'000) {
        throw ValueError("ClassifyGroundPoints: cell_size is too small for the cloud extent");
    }
    constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> lowest(static_cast<std::size_t>(grid.cells()), kNone);
    std::vector<std::uint8_t> has_fixed(static_cast<std::size_t>(grid.cells()), 0);
    for (std::size_t i = 0; i < points.size(); ++i) {
        const std::size_t cell = static_cast<std::size_t>(grid.index(points[i]));
        if (!fixed.empty() && fixed[i] != 0) {
            has_fixed[cell] = 1;
        } else if (candidate[i] != 0) {
            if (lowest[cell] == kNone || points[i].z() < points[lowest[cell]].z()) {
                lowest[cell] = i;
            }
        }
    }
    std::vector<std::size_t> seeds;
    for (std::size_t c = 0; c < lowest.size(); ++c) {
        if (lowest[c] != kNone && has_fixed[c] == 0) {
            seeds.push_back(lowest[c]);
        }
    }
    return seeds;
}

}  // namespace

std::vector<std::uint8_t> axelsson_ground(const std::vector<Eigen::Vector3d>& points,
                                          const std::vector<std::uint8_t>& candidate_in,
                                          const std::vector<std::uint8_t>& fixed,
                                          const Options& options, const Progress& progress) {
    validate(options);
    const std::size_t n = points.size();
    if ((!candidate_in.empty() && candidate_in.size() != n) ||
        (!fixed.empty() && fixed.size() != n)) {
        throw ValueError("ClassifyGroundPoints: flag vectors must match the point count");
    }
    std::vector<std::uint8_t> candidate = detail::resolve_candidate(n, candidate_in, fixed);
    std::vector<std::uint8_t> ground(n, 0);
    if (!fixed.empty()) {
        for (std::size_t i = 0; i < n; ++i) {
            ground[i] = fixed[i] != 0 ? 1 : 0;
        }
    }
    drop_points_below_ground(points, candidate, options);

    std::vector<std::size_t> remaining;
    for (std::size_t i = 0; i < n; ++i) {
        if (candidate[i] != 0) {
            remaining.push_back(i);
        }
    }
    if (remaining.empty()) {
        return ground;
    }
    for (const std::size_t i : seed_points(points, candidate, fixed, options)) {
        ground[i] = 1;
    }
    remaining.erase(std::remove_if(remaining.begin(), remaining.end(),
                                   [&](std::size_t i) { return ground[i] != 0; }),
                    remaining.end());
    remaining = spatial_order(points, remaining, options.cell_size / 4.0);

    const double sin_angle = std::sin(detail::radians(options.max_angle));
    const double max_slope = detail::radians(options.max_terrain_slope);
    // Anything closer to the plane than this is accepted without the angle test (it
    // would be numerically meaningless right on a vertex).
    const double flat_epsilon = 1e-3 * options.max_distance;

    std::vector<std::uint8_t> use_all(n, 1);
    const detail::Grid extent = detail::Grid::over(points, use_all, 1.0, 0.0);
    const double margin = std::max(1.0, options.cell_size);
    const double lo_x = extent.x0 - margin;
    const double lo_y = extent.y0 - margin;
    const double hi_x = extent.x0 + static_cast<double>(extent.nx) + margin;
    const double hi_y = extent.y0 + static_cast<double>(extent.ny) + margin;

    int pass = 0;
    for (; pass < options.max_passes && !remaining.empty(); ++pass) {
        if (progress.is_cancelled()) {
            throw CancelledError("ClassifyGroundPoints: cancelled");
        }
        progress.update("classify", static_cast<double>(pass) / options.max_passes);

        // Sites: the current ground points, then four virtual corners that extend the
        // surface flat from the nearest ground point so every candidate is covered.
        std::vector<std::size_t> ground_index;
        std::vector<Eigen::Vector2d> sites;
        for (std::size_t i = 0; i < n; ++i) {
            if (ground[i] != 0) {
                ground_index.push_back(i);
                sites.emplace_back(points[i].x(), points[i].y());
            }
        }
        const std::size_t real = ground_index.size();
        if (real == 0) {
            break;
        }
        const std::array<Eigen::Vector2d, 4> corners = {
            Eigen::Vector2d(lo_x, lo_y), Eigen::Vector2d(hi_x, lo_y), Eigen::Vector2d(hi_x, hi_y),
            Eigen::Vector2d(lo_x, hi_y)};
        std::array<double, 4> corner_z{};
        for (std::size_t k = 0; k < 4; ++k) {
            double best = std::numeric_limits<double>::infinity();
            for (std::size_t g = 0; g < real; ++g) {
                const double d = (sites[g] - corners[k]).squaredNorm();
                if (d < best) {
                    best = d;
                    corner_z[k] = points[ground_index[g]].z();
                }
            }
            sites.push_back(corners[k]);
        }
        const Delaunay2D tin(sites);
        if (tin.degenerate()) {
            break;
        }
        auto vertex = [&](int id) {
            const std::size_t u = static_cast<std::size_t>(id);
            if (u < real) {
                return points[ground_index[u]];
            }
            return Eigen::Vector3d(sites[u].x(), sites[u].y(), corner_z[u - real]);
        };

        std::vector<std::size_t> accepted;
        std::vector<std::size_t> kept;
        kept.reserve(remaining.size());
        int hint = -1;
        for (const std::size_t i : remaining) {
            const Eigen::Vector3d& p = points[i];
            const int t = tin.locate(Eigen::Vector2d(p.x(), p.y()), hint);
            if (t < 0) {
                kept.push_back(i);
                continue;
            }
            hint = t;
            const auto& tri = tin.triangle(t);
            const std::array<Eigen::Vector3d, 3> v = {vertex(tri.v[0]), vertex(tri.v[1]),
                                                      vertex(tri.v[2])};
            const Eigen::Vector3d normal = (v[1] - v[0]).cross(v[2] - v[0]);
            if (!(normal.z() > 1e-12)) {
                kept.push_back(i);
                continue;
            }
            const double plane_z =
                v[0].z() - (normal.x() * (p.x() - v[0].x()) + normal.y() * (p.y() - v[0].y())) /
                               normal.z();
            const double dz = p.z() - plane_z;
            bool ok = std::abs(dz) <= options.max_distance;
            const Eigen::Vector3d unit = normal.normalized();
            const bool real_facet = static_cast<std::size_t>(tri.v[0]) < real &&
                                    static_cast<std::size_t>(tri.v[1]) < real &&
                                    static_cast<std::size_t>(tri.v[2]) < real;
            if (ok && real_facet && std::acos(std::min(1.0, unit.z())) > max_slope) {
                ok = false;
            }
            if (ok) {
                for (std::size_t k = 0; k < 3 && ok; ++k) {
                    if (static_cast<std::size_t>(tri.v[k]) >= real) {
                        continue;
                    }
                    const Eigen::Vector3d d = p - v[k];
                    const double len = d.norm();
                    const double off = std::abs(unit.dot(d));
                    if (off > flat_epsilon && off > len * sin_angle) {
                        ok = false;
                    }
                }
            }
            if (ok) {
                accepted.push_back(i);
            } else {
                kept.push_back(i);
            }
        }
        if (accepted.empty()) {
            break;
        }
        for (const std::size_t i : accepted) {
            ground[i] = 1;
        }
        remaining.swap(kept);
    }
    if (pass >= options.max_passes && !remaining.empty() && Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ClassifyGroundPoints: stopped after " << options.max_passes
                            << " densification passes";
    }
    progress.update("classify", 1.0);
    return ground;
}

}  // namespace alphashape::ground
