// Cloth simulation filter (Zhang et al. 2016), written from the paper. The cloud is
// turned upside down and a rectangular cloth of particles is dropped onto it. Each
// particle falls under gravity (Verlet integration) until it meets the inverted
// terrain; neighbouring particles pull on each other, so the cloth bridges the
// objects that hang below the inverted ground (buildings, trees) and follows the
// ground itself. Points close to the settled cloth are ground.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "common/algorithm/point_cloud/ground_common.hpp"
#include "common/algorithm/point_cloud/ground_filter.hpp"

namespace alphashape::ground {
namespace {

constexpr double kTimeStep = 0.65;
constexpr double kDamping = 0.2;
constexpr double kStopDisplacement = 0.005;
constexpr int kBaseIterations = 500;
constexpr std::int64_t kMaxParticles = 16'000'000;

}  // namespace

std::vector<std::uint8_t> csf_ground(const std::vector<Eigen::Vector3d>& points,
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

    // The cloth is shaped by every point still in play (candidates and fixed ground);
    // only candidates are labelled.
    std::vector<std::uint8_t> shape(n, 0);
    bool any_candidate = false;
    for (std::size_t i = 0; i < n; ++i) {
        shape[i] = (candidate[i] != 0 || (!fixed.empty() && fixed[i] != 0)) ? 1 : 0;
        any_candidate = any_candidate || candidate[i] != 0;
    }
    if (!any_candidate) {
        return ground;
    }

    const double spacing = options.cell_size / 10.0;
    const detail::Grid grid = detail::Grid::over(points, shape, spacing, spacing);
    if (grid.cells() > kMaxParticles) {
        throw ValueError("ClassifyGroundPoints: cell_size is too small for the cloud extent");
    }
    const std::int64_t nx = grid.nx;
    const std::int64_t ny = grid.ny;
    const std::size_t cells = static_cast<std::size_t>(grid.cells());
    constexpr double kNoData = -std::numeric_limits<double>::infinity();

    // Inverted terrain: the highest inverted point (the lowest original one) of each cell.
    std::vector<double> terrain(cells, kNoData);
    double top = kNoData;
    double bottom = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        if (shape[i] == 0) {
            continue;
        }
        const double z = -points[i].z();
        double& t = terrain[static_cast<std::size_t>(grid.index(points[i]))];
        t = std::max(t, z);
        top = std::max(top, z);
        bottom = std::min(bottom, z);
    }
    // Cells without points take the height of the nearest cell that has some.
    {
        std::queue<std::size_t> frontier;
        for (std::size_t c = 0; c < cells; ++c) {
            if (terrain[c] != kNoData) {
                frontier.push(c);
            }
        }
        while (!frontier.empty()) {
            const std::size_t c = frontier.front();
            frontier.pop();
            const std::int64_t r = static_cast<std::int64_t>(c) / nx;
            const std::int64_t col = static_cast<std::int64_t>(c) % nx;
            constexpr std::int64_t kRowStep[4] = {0, 0, 1, -1};
            constexpr std::int64_t kColStep[4] = {1, -1, 0, 0};
            for (int s = 0; s < 4; ++s) {
                const std::int64_t rr = r + kRowStep[s];
                const std::int64_t cc = col + kColStep[s];
                if (rr < 0 || cc < 0 || rr >= ny || cc >= nx) {
                    continue;
                }
                const std::size_t k = static_cast<std::size_t>(rr * nx + cc);
                if (terrain[k] == kNoData) {
                    terrain[k] = terrain[c];
                    frontier.push(k);
                }
            }
        }
    }

    // Cloth state: height, previous height, free-to-move flag.
    std::vector<double> height(cells, top + 1.0);
    std::vector<double> previous(height);
    std::vector<std::uint8_t> movable(cells, 1);
    std::vector<double> shift(cells, 0.0);
    const double gravity = kTimeStep * kTimeStep;
    const double relief = top - bottom;
    const int max_iterations = kBaseIterations + static_cast<int>(relief / gravity);
    const int smoothing_sweeps = 4 * options.rigidness;

    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        if (progress.is_cancelled()) {
            throw CancelledError("ClassifyGroundPoints: cancelled");
        }
        if (iteration % 16 == 0) {
            progress.update("classify", 0.9 * static_cast<double>(iteration) / max_iterations);
        }
        // External force: gravity with a little damping; stop at the terrain.
        double largest = 0.0;
        for (std::size_t c = 0; c < cells; ++c) {
            if (movable[c] == 0) {
                continue;
            }
            const double h = height[c];
            double next = h + (h - previous[c]) * (1.0 - kDamping) - gravity;
            if (next <= terrain[c]) {
                next = terrain[c];
                movable[c] = 0;
            }
            largest = std::max(largest, std::abs(next - h));
            previous[c] = h;
            height[c] = next;
        }
        // Internal force: each free particle moves halfway towards the mean of its
        // neighbours (Jacobi sweeps, so the result does not depend on visiting order).
        for (int sweep = 0; sweep < smoothing_sweeps; ++sweep) {
            for (std::int64_t r = 0; r < ny; ++r) {
                for (std::int64_t c = 0; c < nx; ++c) {
                    const std::size_t k = static_cast<std::size_t>(r * nx + c);
                    if (movable[k] == 0) {
                        shift[k] = 0.0;
                        continue;
                    }
                    double sum = 0.0;
                    int count = 0;
                    if (c > 0) {
                        sum += height[k - 1];
                        ++count;
                    }
                    if (c + 1 < nx) {
                        sum += height[k + 1];
                        ++count;
                    }
                    if (r > 0) {
                        sum += height[k - static_cast<std::size_t>(nx)];
                        ++count;
                    }
                    if (r + 1 < ny) {
                        sum += height[k + static_cast<std::size_t>(nx)];
                        ++count;
                    }
                    shift[k] = count > 0 ? 0.5 * (sum / count - height[k]) : 0.0;
                }
            }
            for (std::size_t k = 0; k < cells; ++k) {
                if (movable[k] == 0) {
                    continue;
                }
                // Never push a particle through the terrain.
                const double next = std::max(height[k] + shift[k], terrain[k]);
                largest = std::max(largest, std::abs(next - height[k]));
                height[k] = next;
            }
        }
        if (largest < kStopDisplacement) {
            break;
        }
    }

    // Label the candidates close to the cloth surface (bilinear in the particle grid).
    auto cloth_at = [&](double x, double y) {
        const double fx = std::clamp((x - grid.x0) / grid.cell - 0.5, 0.0,
                                     static_cast<double>(nx - 1));
        const double fy = std::clamp((y - grid.y0) / grid.cell - 0.5, 0.0,
                                     static_cast<double>(ny - 1));
        const std::int64_t c0 = static_cast<std::int64_t>(fx);
        const std::int64_t r0 = static_cast<std::int64_t>(fy);
        const std::int64_t c1 = std::min(c0 + 1, nx - 1);
        const std::int64_t r1 = std::min(r0 + 1, ny - 1);
        const double tx = fx - static_cast<double>(c0);
        const double ty = fy - static_cast<double>(r0);
        auto at = [&](std::int64_t r, std::int64_t c) {
            return height[static_cast<std::size_t>(r * nx + c)];
        };
        return (1.0 - ty) * ((1.0 - tx) * at(r0, c0) + tx * at(r0, c1)) +
               ty * ((1.0 - tx) * at(r1, c0) + tx * at(r1, c1));
    };
    for (std::size_t i = 0; i < n; ++i) {
        if (candidate[i] == 0) {
            continue;
        }
        const double diff = cloth_at(points[i].x(), points[i].y()) - (-points[i].z());
        if (std::abs(diff) <= options.max_distance) {
            ground[i] = 1;
        }
    }
    progress.update("classify", 1.0);
    return ground;
}

}  // namespace alphashape::ground
