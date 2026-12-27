#include "common/algorithm/elevation/dem_queries.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "base/utils/error.hpp"

namespace alphashape::elevation {
namespace {

constexpr double kRadiansToDegrees = 57.295779513082320876798154814105;

bool value_valid(const Elevation& dem, float value) {
    return value != dem.nodata && !std::isnan(value);
}

/// Row/column bounding box of a polygon clipped to the grid: [c0,c1) x [r0,r1).
struct CellBox {
    int c0 = 0, c1 = 0, r0 = 0, r1 = 0;
};

CellBox polygon_cell_box(const RasterGrid& grid, const DemPolygon& polygon) {
    double min_x = std::numeric_limits<double>::infinity();
    double max_x = -min_x;
    double min_y = min_x;
    double max_y = -min_x;
    for (const Eigen::Vector2d& p : polygon) {
        min_x = std::min(min_x, p.x());
        max_x = std::max(max_x, p.x());
        min_y = std::min(min_y, p.y());
        max_y = std::max(max_y, p.y());
    }
    const Eigen::Vector2d lo = grid.to_pixel(min_x, max_y);  // top-left
    const Eigen::Vector2d hi = grid.to_pixel(max_x, min_y);  // bottom-right
    CellBox box;
    box.c0 = std::max(0, static_cast<int>(std::floor(lo.x())) - 1);
    box.r0 = std::max(0, static_cast<int>(std::floor(lo.y())) - 1);
    box.c1 = std::min(grid.width, static_cast<int>(std::ceil(hi.x())) + 1);
    box.r1 = std::min(grid.height, static_cast<int>(std::ceil(hi.y())) + 1);
    return box;
}

void check_polygon(const DemPolygon& polygon) {
    if (polygon.size() < 3) {
        throw ValueError("polygon needs at least three vertices");
    }
    for (const Eigen::Vector2d& p : polygon) {
        if (!std::isfinite(p.x()) || !std::isfinite(p.y())) {
            throw ValueError("polygon has a non-finite vertex");
        }
    }
}

}  // namespace

bool dem_cell_valid(const Elevation& dem, int col, int row) {
    const RasterGrid& grid = dem.full_raster().grid;
    if (!grid.contains_pixel(col, row) || dem.full_raster().data.empty()) {
        return false;
    }
    return value_valid(dem, dem.full_raster().at(col, row));
}

bool point_in_polygon(const DemPolygon& polygon, double x, double y) {
    bool inside = false;
    const std::size_t n = polygon.size();
    for (std::size_t i = 0, j = n - 1; i < n; j = i++) {
        const double xi = polygon[i].x();
        const double yi = polygon[i].y();
        const double xj = polygon[j].x();
        const double yj = polygon[j].y();
        if ((yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
    }
    return inside;
}

std::optional<double> altitude(const Elevation& dem, double x, double y) {
    // A point query reads the 2x2 cell window around it through the DEM's own
    // backing, in memory or store-backed. Reading a window keeps a store-backed
    // DEM on disk instead of materialising the whole grid for one sample.
    const RasterGrid& grid = dem.raster.grid;
    if (dem.empty() || !std::isfinite(x) || !std::isfinite(y)) {
        return std::nullopt;
    }
    const Eigen::Vector2d c = grid.to_pixel(x, y);
    const double cf = c.x() - 0.5;
    const double rf = c.y() - 0.5;
    if (!std::isfinite(cf) || !std::isfinite(rf) || cf <= -1.0 || rf <= -1.0 ||
        cf >= static_cast<double>(grid.width) || rf >= static_cast<double>(grid.height)) {
        return std::nullopt;
    }
    const int c0 = static_cast<int>(std::floor(cf));
    const int r0 = static_cast<int>(std::floor(rf));
    const double fx = cf - static_cast<double>(c0);
    const double fy = rf - static_cast<double>(r0);
    float window[4] = {dem.nodata, dem.nodata, dem.nodata, dem.nodata};
    dem.read_window(c0, r0, 2, 2, window);
    double sum = 0.0;
    double weight = 0.0;
    for (int dr = 0; dr <= 1; ++dr) {
        for (int dc = 0; dc <= 1; ++dc) {
            const int col = c0 + dc;
            const int row = r0 + dr;
            const float value = window[dr * 2 + dc];
            if (!grid.contains_pixel(col, row) || !value_valid(dem, value)) {
                continue;
            }
            const double w = (dc == 0 ? 1.0 - fx : fx) * (dr == 0 ? 1.0 - fy : fy);
            sum += w * static_cast<double>(value);
            weight += w;
        }
    }
    if (!(weight > 0.0)) {
        return std::nullopt;
    }
    return sum / weight;
}

std::optional<DemGradient> horn_gradient(const Elevation& dem, int col, int row) {
    if (!dem_cell_valid(dem, col, row)) {
        return std::nullopt;
    }
    const double centre = static_cast<double>(dem.full_raster().at(col, row));
    // z[dr][dc] with dr = -1 the northern row and dc = +1 the eastern column.
    double z[3][3];
    for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
            z[dr + 1][dc + 1] = dem_cell_valid(dem, col + dc, row + dr)
                                    ? static_cast<double>(dem.full_raster().at(col + dc, row + dr))
                                    : centre;
        }
    }
    const RasterGrid& grid = dem.full_raster().grid;
    DemGradient g;
    g.dzdx = ((z[0][2] + 2.0 * z[1][2] + z[2][2]) - (z[0][0] + 2.0 * z[1][0] + z[2][0])) /
             (8.0 * grid.pixel_size_x);
    g.dzdy = ((z[0][0] + 2.0 * z[0][1] + z[0][2]) - (z[2][0] + 2.0 * z[2][1] + z[2][2])) /
             (8.0 * grid.pixel_size_y);
    return g;
}

std::optional<SlopeAspect> altitude_slope_aspect(const Elevation& dem, double x, double y) {
    const RasterGrid& grid = dem.full_raster().grid;
    if (!std::isfinite(x) || !std::isfinite(y)) {
        return std::nullopt;
    }
    const Eigen::Vector2d c = grid.to_pixel(x, y);
    const int col = static_cast<int>(std::floor(c.x()));
    const int row = static_cast<int>(std::floor(c.y()));
    const std::optional<DemGradient> g = horn_gradient(dem, col, row);
    if (!g) {
        return std::nullopt;
    }
    SlopeAspect out;
    out.height = static_cast<double>(dem.full_raster().at(col, row));
    const double magnitude = std::hypot(g->dzdx, g->dzdy);
    out.slope_deg = std::atan(magnitude) * kRadiansToDegrees;
    if (magnitude > 0.0) {
        // Steepest descent is (-dzdx, -dzdy) in (east, north); the bearing
        // clockwise from north is atan2(east, north).
        double aspect = std::atan2(-g->dzdx, -g->dzdy) * kRadiansToDegrees;
        if (aspect < 0.0) {
            aspect += 360.0;
        }
        if (aspect >= 360.0) {
            aspect -= 360.0;
        }
        out.aspect_deg = aspect;
    }
    return out;
}

std::optional<PickedPoint> pick_point(const Elevation& dem, double x, double y,
                                      int max_radius_cells) {
    const RasterGrid& grid = dem.full_raster().grid;
    if (dem.full_raster().data.empty() || !std::isfinite(x) || !std::isfinite(y)) {
        return std::nullopt;
    }
    const Eigen::Vector2d c = grid.to_pixel(x, y);
    const int col0 = std::clamp(static_cast<int>(std::floor(c.x())), 0, grid.width - 1);
    const int row0 = std::clamp(static_cast<int>(std::floor(c.y())), 0, grid.height - 1);
    const int limit = max_radius_cells < 0 ? std::max(grid.width, grid.height)
                                           : std::min(max_radius_cells,
                                                      std::max(grid.width, grid.height));
    const double min_cell = std::min(grid.pixel_size_x, grid.pixel_size_y);
    std::optional<PickedPoint> best;
    const auto visit = [&](int dr, int dc) {
        const int col = col0 + dc;
        const int row = row0 + dr;
        if (!dem_cell_valid(dem, col, row)) {
            return;
        }
        const Eigen::Vector2d p = grid.pixel_center(col, row);
        const double d = std::hypot(p.x() - x, p.y() - y);
        if (!best || d < best->distance) {
            PickedPoint hit;
            hit.x = p.x();
            hit.y = p.y();
            hit.height = static_cast<double>(dem.full_raster().at(col, row));
            hit.col = col;
            hit.row = row;
            hit.distance = d;
            best = hit;
        }
    };
    for (int r = 0; r <= limit; ++r) {
        // Every cell of ring r is at least (r - 1) cells from the query's own
        // cell, so once the best hit is closer than that, no later ring can win.
        if (best && best->distance <= static_cast<double>(r - 1) * min_cell) {
            break;
        }
        if (r == 0) {
            visit(0, 0);
            continue;
        }
        for (int dc = -r; dc <= r; ++dc) {
            visit(-r, dc);
            visit(r, dc);
        }
        for (int dr = -r + 1; dr <= r - 1; ++dr) {
            visit(dr, -r);
            visit(dr, r);
        }
    }
    return best;
}

std::vector<ProfileSample> profile(const Elevation& dem,
                                   const std::vector<Eigen::Vector2d>& polyline, double step) {
    if (polyline.size() < 2) {
        throw ValueError("profile needs a polyline with at least two vertices");
    }
    if (!(step > 0.0) || !std::isfinite(step)) {
        throw ValueError("profile step must be a positive finite number");
    }
    for (const Eigen::Vector2d& p : polyline) {
        if (!std::isfinite(p.x()) || !std::isfinite(p.y())) {
            throw ValueError("profile polyline has a non-finite vertex");
        }
    }
    std::vector<ProfileSample> out;
    const auto emit = [&](double x, double y, double distance) {
        ProfileSample s;
        s.x = x;
        s.y = y;
        s.distance = distance;
        const std::optional<double> h = altitude(dem, x, y);
        s.valid = h.has_value();
        s.height = h.value_or(0.0);
        out.push_back(s);
    };
    double travelled = 0.0;    // distance at the start of the current segment
    double next_sample = 0.0;  // distance of the next sample to emit
    emit(polyline.front().x(), polyline.front().y(), 0.0);
    next_sample = step;
    for (std::size_t i = 1; i < polyline.size(); ++i) {
        const Eigen::Vector2d a = polyline[i - 1];
        const Eigen::Vector2d b = polyline[i];
        const double length = (b - a).norm();
        if (!(length > 0.0)) {
            continue;
        }
        const double end = travelled + length;
        // A small tolerance keeps a sample that lands on a vertex from being
        // dropped (and then re-emitted by the end-of-line sample) by rounding.
        while (next_sample < end - 1e-9 * std::max(1.0, end)) {
            const double t = (next_sample - travelled) / length;
            const Eigen::Vector2d p = a + t * (b - a);
            emit(p.x(), p.y(), next_sample);
            next_sample += step;
        }
        travelled = end;
    }
    if (travelled > 0.0) {
        const Eigen::Vector2d last = polyline.back();
        emit(last.x(), last.y(), travelled);
    }
    return out;
}

BaseFn base_from_plane(const BasePlane& plane) {
    return [plane](double x, double y) -> std::optional<double> {
        return plane.a * x + plane.b * y + plane.c;
    };
}

BaseFn base_from_dem(const Elevation& base) {
    const Elevation* ptr = &base;
    return [ptr](double x, double y) { return altitude(*ptr, x, y); };
}

VolumeResult volume(const Elevation& dem, const DemPolygon& polygon, const BaseFn& base) {
    check_polygon(polygon);
    if (!base) {
        throw ValueError("volume needs a base");
    }
    VolumeResult result;
    const RasterGrid& grid = dem.full_raster().grid;
    if (dem.full_raster().data.empty()) {
        return result;
    }
    const double cell_area = grid.pixel_size_x * grid.pixel_size_y;
    const CellBox box = polygon_cell_box(grid, polygon);
    for (int row = box.r0; row < box.r1; ++row) {
        for (int col = box.c0; col < box.c1; ++col) {
            const Eigen::Vector2d p = grid.pixel_center(col, row);
            if (!point_in_polygon(polygon, p.x(), p.y())) {
                continue;
            }
            const std::optional<double> base_height = base(p.x(), p.y());
            if (!dem_cell_valid(dem, col, row) || !base_height) {
                ++result.skipped_cells;
                continue;
            }
            const double dz = static_cast<double>(dem.full_raster().at(col, row)) - *base_height;
            if (dz >= 0.0) {
                result.above += dz * cell_area;
            } else {
                result.below -= dz * cell_area;
            }
            result.area += cell_area;
            ++result.cells;
        }
    }
    result.net = result.above - result.below;
    return result;
}

DemStatistics statistics(const Elevation& dem, const DemPolygon* polygon) {
    DemStatistics stats;
    const RasterGrid& grid = dem.full_raster().grid;
    if (dem.full_raster().data.empty()) {
        return stats;
    }
    CellBox box{0, grid.width, 0, grid.height};
    if (polygon != nullptr) {
        check_polygon(*polygon);
        box = polygon_cell_box(grid, *polygon);
    }
    std::vector<double> values;
    for (int row = box.r0; row < box.r1; ++row) {
        for (int col = box.c0; col < box.c1; ++col) {
            if (polygon != nullptr) {
                const Eigen::Vector2d p = grid.pixel_center(col, row);
                if (!point_in_polygon(*polygon, p.x(), p.y())) {
                    continue;
                }
            }
            if (!dem_cell_valid(dem, col, row)) {
                ++stats.nodata_cells;
                continue;
            }
            values.push_back(static_cast<double>(dem.full_raster().at(col, row)));
        }
    }
    if (values.empty()) {
        return stats;
    }
    stats.cells = values.size();
    stats.area = static_cast<double>(values.size()) * grid.pixel_size_x * grid.pixel_size_y;
    double sum = 0.0;
    stats.min = values.front();
    stats.max = values.front();
    for (const double v : values) {
        sum += v;
        stats.min = std::min(stats.min, v);
        stats.max = std::max(stats.max, v);
    }
    stats.mean = sum / static_cast<double>(values.size());
    double squares = 0.0;
    for (const double v : values) {
        squares += (v - stats.mean) * (v - stats.mean);
    }
    stats.stddev = std::sqrt(squares / static_cast<double>(values.size()));
    const std::size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid),
                     values.end());
    stats.median = values[mid];
    if (values.size() % 2 == 0) {
        const double lower =
            *std::max_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid));
        stats.median = 0.5 * (stats.median + lower);
    }
    return stats;
}

}  // namespace alphashape::elevation
