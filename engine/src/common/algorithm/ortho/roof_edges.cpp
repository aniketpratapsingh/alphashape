#include "common/algorithm/ortho/roof_edges.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>

#include "base/utils/portable_rng.hpp"

namespace alphashape::ortho {
namespace {

bool valid_height(float h, float nodata) {
    return h != nodata && std::isfinite(h);
}

/// Horizontal gradient magnitude at one cell, or -1 when it cannot be measured.
double gradient_at(const GeoRaster<float>& dem, float nodata, int col, int row,
                   const RoofEdgeOptions& options) {
    const int width = dem.grid.width;
    const int height = dem.grid.height;
    const float centre = dem.at(col, row);
    if (!valid_height(centre, nodata)) {
        return -1.0;
    }
    const auto axis = [&](int dc, int dr, double step_metres) {
        const bool has_minus = col - dc >= 0 && row - dr >= 0 &&
                               valid_height(dem.at(col - dc, row - dr), nodata);
        const bool has_plus = col + dc < width && row + dr < height &&
                              valid_height(dem.at(col + dc, row + dr), nodata);
        const double minus = has_minus ? static_cast<double>(dem.at(col - dc, row - dr)) : 0.0;
        const double plus = has_plus ? static_cast<double>(dem.at(col + dc, row + dr)) : 0.0;
        const double c = static_cast<double>(centre);
        if (has_minus && has_plus) {
            return (plus - minus) / (2.0 * step_metres);
        }
        if (has_plus) {
            return (plus - c) / step_metres;
        }
        if (has_minus) {
            return (c - minus) / step_metres;
        }
        return 0.0;
    };
    const double step_x =
        std::max(1e-12, std::abs(dem.grid.pixel_size_x * options.metres_per_unit_x));
    const double step_y =
        std::max(1e-12, std::abs(dem.grid.pixel_size_y * options.metres_per_unit_y));
    const double gx = axis(1, 0, step_x);
    const double gy = axis(0, 1, step_y);
    return std::sqrt(gx * gx + gy * gy);
}

/// z = a * x + b * y + c, with x and y in metres relative to the component's
/// first cell (keeps the normal equations well conditioned).
struct Plane {
    double a = 0.0;
    double b = 0.0;
    double c = 0.0;
    bool ok = false;
    double at(double x, double y) const { return a * x + b * y + c; }
};

struct Sample {
    double x;
    double y;
    double z;
};

double det3(const double m[3][3]) {
    return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
           m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
           m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}

/// Solve the 3x3 system m * u = r by Cramer's rule; false when it is singular.
bool solve3(const double m[3][3], const double r[3], double u[3]) {
    const double d = det3(m);
    if (!(std::abs(d) > 1e-12)) {
        return false;
    }
    for (int k = 0; k < 3; ++k) {
        double t[3][3];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                t[i][j] = (j == k) ? r[i] : m[i][j];
            }
        }
        u[k] = det3(t) / d;
    }
    return true;
}

Plane plane_through(const Sample& p, const Sample& q, const Sample& r) {
    const double m[3][3] = {{p.x, p.y, 1.0}, {q.x, q.y, 1.0}, {r.x, r.y, 1.0}};
    const double rhs[3] = {p.z, q.z, r.z};
    double u[3];
    Plane plane;
    if (solve3(m, rhs, u)) {
        plane.a = u[0];
        plane.b = u[1];
        plane.c = u[2];
        plane.ok = true;
    }
    return plane;
}

/// Least-squares plane over the samples flagged in `use`.
Plane fit_plane(const std::vector<Sample>& samples, const std::vector<std::uint8_t>& use) {
    double sxx = 0.0;
    double sxy = 0.0;
    double sx = 0.0;
    double syy = 0.0;
    double sy = 0.0;
    double sn = 0.0;
    double sxz = 0.0;
    double syz = 0.0;
    double sz = 0.0;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        if (use[i] == 0) {
            continue;
        }
        const Sample& s = samples[i];
        sxx += s.x * s.x;
        sxy += s.x * s.y;
        sx += s.x;
        syy += s.y * s.y;
        sy += s.y;
        sn += 1.0;
        sxz += s.x * s.z;
        syz += s.y * s.z;
        sz += s.z;
    }
    const double m[3][3] = {{sxx, sxy, sx}, {sxy, syy, sy}, {sx, sy, sn}};
    const double rhs[3] = {sxz, syz, sz};
    double u[3];
    Plane plane;
    if (solve3(m, rhs, u)) {
        plane.a = u[0];
        plane.b = u[1];
        plane.c = u[2];
        plane.ok = true;
    }
    return plane;
}

/// A robust plane over a component's samples: RANSAC for the largest inlier set,
/// then a least-squares refit on it. A plane that leaves fewer than a third of
/// the samples as inliers is rejected (the component is not planar: a tree, a
/// curved roof), so it is left unmodified.
Plane robust_plane(const std::vector<Sample>& samples, const RoofEdgeOptions& options) {
    Plane none;
    if (samples.size() < 3) {
        return none;
    }
    std::mt19937 engine(0x5EA3C0DEU);
    std::size_t best_count = 0;
    Plane best;
    for (int iteration = 0; iteration < options.ransac_iterations; ++iteration) {
        const std::size_t i = rng::index_below(engine, samples.size());
        const std::size_t j = rng::index_below(engine, samples.size());
        const std::size_t k = rng::index_below(engine, samples.size());
        if (i == j || j == k || i == k) {
            continue;
        }
        const Plane candidate = plane_through(samples[i], samples[j], samples[k]);
        if (!candidate.ok) {
            continue;
        }
        std::size_t count = 0;
        for (const Sample& s : samples) {
            if (std::abs(candidate.at(s.x, s.y) - s.z) <= options.snap_tolerance) {
                ++count;
            }
        }
        if (count > best_count) {
            best_count = count;
            best = candidate;
        }
    }
    if (!best.ok || best_count * 3 < samples.size()) {
        return none;
    }
    std::vector<std::uint8_t> inlier(samples.size(), 0);
    for (std::size_t i = 0; i < samples.size(); ++i) {
        inlier[i] =
            std::abs(best.at(samples[i].x, samples[i].y) - samples[i].z) <= options.snap_tolerance
                ? 1
                : 0;
    }
    const Plane refit = fit_plane(samples, inlier);
    return refit.ok ? refit : best;
}

}  // namespace

std::vector<std::uint8_t> roof_edge_mask(const GeoRaster<float>& dem, float nodata,
                                         const RoofEdgeOptions& options) {
    const int width = dem.grid.width;
    const int height = dem.grid.height;
    std::vector<std::uint8_t> mask(
        static_cast<std::size_t>(std::max(0, width)) * static_cast<std::size_t>(std::max(0, height)),
        0);
    if (dem.channels != 1 || dem.data.size() != mask.size()) {
        return mask;
    }
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            const double g = gradient_at(dem, nodata, col, row, options);
            if (g > options.gradient_threshold) {
                mask[static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                     static_cast<std::size_t>(col)] = 1;
            }
        }
    }
    return mask;
}

RoofEdgeReport interpolate_dem_roof_edges(GeoRaster<float>& dem, float nodata,
                                          const RoofEdgeOptions& options) {
    RoofEdgeReport report;
    const int width = dem.grid.width;
    const int height = dem.grid.height;
    const std::size_t cells = static_cast<std::size_t>(std::max(0, width)) *
                              static_cast<std::size_t>(std::max(0, height));
    if (cells == 0 || dem.channels != 1 || dem.data.size() != cells) {
        return report;
    }
    const std::vector<std::uint8_t> edge = roof_edge_mask(dem, nodata, options);
    const double step_x = std::abs(dem.grid.pixel_size_x * options.metres_per_unit_x);
    const double step_y = std::abs(dem.grid.pixel_size_y * options.metres_per_unit_y);

    // Connected components (4-neighbour) of valid, non-edge cells, each with the
    // plane fitted to it (or an empty plane) and the cell its plane is anchored at.
    std::vector<std::int32_t> component(cells, -1);
    std::vector<Plane> planes;
    std::vector<std::size_t> origins;
    std::vector<std::size_t> stack;
    std::vector<std::size_t> members;
    const int dc4[4] = {-1, 1, 0, 0};
    const int dr4[4] = {0, 0, -1, 1};
    for (std::size_t seed = 0; seed < cells; ++seed) {
        if (component[seed] >= 0 || edge[seed] != 0 || !valid_height(dem.data[seed], nodata)) {
            continue;
        }
        const std::int32_t id = static_cast<std::int32_t>(planes.size());
        members.clear();
        stack.clear();
        stack.push_back(seed);
        component[seed] = id;
        while (!stack.empty()) {
            const std::size_t cell = stack.back();
            stack.pop_back();
            members.push_back(cell);
            const int col = static_cast<int>(cell % static_cast<std::size_t>(width));
            const int row = static_cast<int>(cell / static_cast<std::size_t>(width));
            for (int n = 0; n < 4; ++n) {
                const int nc = col + dc4[n];
                const int nr = row + dr4[n];
                if (nc < 0 || nr < 0 || nc >= width || nr >= height) {
                    continue;
                }
                const std::size_t next =
                    static_cast<std::size_t>(nr) * static_cast<std::size_t>(width) +
                    static_cast<std::size_t>(nc);
                if (component[next] >= 0 || edge[next] != 0 ||
                    !valid_height(dem.data[next], nodata)) {
                    continue;
                }
                component[next] = id;
                stack.push_back(next);
            }
        }
        Plane plane;
        if (static_cast<int>(members.size()) >= options.min_component_cells) {
            // The plane is expressed in metres relative to the component's seed.
            const int col0 = static_cast<int>(seed % static_cast<std::size_t>(width));
            const int row0 = static_cast<int>(seed / static_cast<std::size_t>(width));
            const std::size_t stride = std::max<std::size_t>(
                1, members.size() / static_cast<std::size_t>(std::max(1, options.max_fit_samples)));
            std::vector<Sample> samples;
            for (std::size_t i = 0; i < members.size(); i += stride) {
                const std::size_t cell = members[i];
                const int col = static_cast<int>(cell % static_cast<std::size_t>(width));
                const int row = static_cast<int>(cell / static_cast<std::size_t>(width));
                samples.push_back({static_cast<double>(col - col0) * step_x,
                                   static_cast<double>(row - row0) * step_y,
                                   static_cast<double>(dem.data[cell])});
            }
            plane = robust_plane(samples, options);
            if (plane.ok) {
                ++report.components;
            }
        }
        planes.push_back(plane);
        origins.push_back(seed);
    }

    // Snap: an edge cell takes the height of the closest-fitting plane among the
    // components it touches (8-neighbourhood), provided it is within tolerance.
    // A cell that fits none is the wall itself and stays as measured.
    for (std::size_t cell = 0; cell < cells; ++cell) {
        if (edge[cell] == 0 || !valid_height(dem.data[cell], nodata)) {
            continue;
        }
        const int col = static_cast<int>(cell % static_cast<std::size_t>(width));
        const int row = static_cast<int>(cell / static_cast<std::size_t>(width));
        double best_error = options.snap_tolerance;
        double best_height = 0.0;
        bool found = false;
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                const int nc = col + dc;
                const int nr = row + dr;
                if ((dc == 0 && dr == 0) || nc < 0 || nr < 0 || nc >= width || nr >= height) {
                    continue;
                }
                const std::int32_t id =
                    component[static_cast<std::size_t>(nr) * static_cast<std::size_t>(width) +
                              static_cast<std::size_t>(nc)];
                if (id < 0 || !planes[static_cast<std::size_t>(id)].ok) {
                    continue;
                }
                const std::size_t origin = origins[static_cast<std::size_t>(id)];
                const int col0 = static_cast<int>(origin % static_cast<std::size_t>(width));
                const int row0 = static_cast<int>(origin / static_cast<std::size_t>(width));
                const double predicted = planes[static_cast<std::size_t>(id)].at(
                    static_cast<double>(col - col0) * step_x,
                    static_cast<double>(row - row0) * step_y);
                const double error = std::abs(predicted - static_cast<double>(dem.data[cell]));
                if (error <= best_error) {
                    best_error = error;
                    best_height = predicted;
                    found = true;
                }
            }
        }
        if (found) {
            dem.data[cell] = static_cast<float>(best_height);
            ++report.snapped;
        }
    }
    return report;
}

}  // namespace alphashape::ortho
