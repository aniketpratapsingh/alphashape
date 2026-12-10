#include "common/algorithm/elevation/transform_raster.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <string>

#include "base/utils/error.hpp"
#include "model/crs/coordinate_system.hpp"

namespace alphashape::elevation {
namespace {

constexpr double kEps = 1e-9;
constexpr double kMaxCells = 1.0e9;

crs::CoordinateSystem container_crs(const CRS& recorded) {
    if (!recorded.is_set()) {
        return crs::CoordinateSystem::local();
    }
    return static_cast<crs::CoordinateSystem>(recorded);
}

bool same_plane(const CRS& source, const CRS& target) {
    if (!target.is_set()) {
        return true;
    }
    if (!source.is_set()) {
        return false;
    }
    return container_crs(source).is_equivalent_to(container_crs(target));
}

void require_cells(double cols, double rows, const char* what) {
    if (!(cols >= 1.0) || !(rows >= 1.0) || !std::isfinite(cols) || !std::isfinite(rows) ||
        cols * rows > kMaxCells) {
        throw ValueError(std::string("TransformRaster: the ") + what + " would be " +
                         std::to_string(cols) + " x " + std::to_string(rows) +
                         " cells; check the resolution and region");
    }
}

/// Cell sizes the request asks for, 0 where automatic.
void requested_cell(const TransformRequest& request, double* cx, double* cy) {
    for (const double v : {request.resolution_x, request.resolution_y}) {
        if (!std::isfinite(v) || v < 0.0) {
            throw ValueError("TransformRaster: resolution must be a finite value >= 0");
        }
    }
    *cx = request.resolution_x;
    *cy = request.resolution_y;
    if (*cx > 0.0 && !(*cy > 0.0)) {
        *cy = *cx;
    } else if (*cy > 0.0 && !(*cx > 0.0)) {
        *cx = *cy;
    }
}

/// The full (unwindowed) output grid.
RasterGrid base_grid(const RasterGrid& src, const CRS& source_crs, const TransformRequest& request,
                     bool same) {
    double cx = 0.0;
    double cy = 0.0;
    requested_cell(request, &cx, &cy);
    if (same) {
        const double sx = cx > 0.0 ? cx : src.pixel_size_x;
        const double sy = cy > 0.0 ? cy : src.pixel_size_y;
        if (std::abs(sx / src.pixel_size_x - 1.0) <= kEps &&
            std::abs(sy / src.pixel_size_y - 1.0) <= kEps) {
            return src;
        }
        RasterGrid grid = src;  // anchored on the source's own corner
        const double cols = std::ceil(static_cast<double>(src.width) * src.pixel_size_x / sx - kEps);
        const double rows = std::ceil(static_cast<double>(src.height) * src.pixel_size_y / sy - kEps);
        require_cells(cols, rows, "output grid");
        grid.pixel_size_x = sx;
        grid.pixel_size_y = sy;
        grid.width = static_cast<int>(cols);
        grid.height = static_cast<int>(rows);
        return grid;
    }
    if (!source_crs.is_set()) {
        throw ValueError("TransformRaster: the raster has no recorded coordinate system, so "
                         "it cannot be reprojected");
    }
    const crs::CoordinateSystem from = container_crs(source_crs);
    const crs::CoordinateSystem to = container_crs(request.target);
    if (to.is_local()) {
        throw ValueError("TransformRaster: the target coordinate system is the local frame");
    }
    const bool square = (cx == cy);
    const RasterGrid snapped = suggest_grid(src, from, to, square ? cx : 0.0);
    const double gx = cx > 0.0 ? cx : snapped.pixel_size_x;
    const double gy = cy > 0.0 ? cy : snapped.pixel_size_y;
    if (gx == snapped.pixel_size_x && gy == snapped.pixel_size_y) {
        return snapped;
    }
    // Anisotropic (or one-sided) cell: re-snap the same extent to the new cell.
    const double min_x = snapped.origin_x;
    const double max_x = min_x + static_cast<double>(snapped.width) * snapped.pixel_size_x;
    const double max_y = snapped.origin_y;
    const double min_y = max_y - static_cast<double>(snapped.height) * snapped.pixel_size_y;
    RasterGrid grid;
    grid.pixel_size_x = gx;
    grid.pixel_size_y = gy;
    grid.origin_x = std::floor(min_x / gx) * gx;
    grid.origin_y = std::ceil(max_y / gy) * gy;
    const double cols = std::ceil((max_x - grid.origin_x) / gx - kEps);
    const double rows = std::ceil((grid.origin_y - min_y) / gy - kEps);
    require_cells(cols, rows, "output grid");
    grid.width = static_cast<int>(cols);
    grid.height = static_cast<int>(rows);
    return grid;
}

/// Restrict `base` to the window, keeping its cell lattice.
RasterGrid windowed(const RasterGrid& base, const std::array<double, 4>& region) {
    for (const double v : region) {
        if (!std::isfinite(v)) {
            throw ValueError("TransformRaster: region values must be finite");
        }
    }
    const double min_x = region[0];
    const double min_y = region[1];
    const double max_x = region[2];
    const double max_y = region[3];
    if (!(max_x > min_x) || !(max_y > min_y)) {
        throw ValueError("TransformRaster: region must be {min_x, min_y, max_x, max_y} with "
                         "max > min");
    }
    RasterGrid grid = base;
    grid.origin_x = base.origin_x +
                    std::floor((min_x - base.origin_x) / base.pixel_size_x + kEps) * base.pixel_size_x;
    grid.origin_y = base.origin_y -
                    std::floor((base.origin_y - max_y) / base.pixel_size_y + kEps) * base.pixel_size_y;
    const double cols = std::ceil((max_x - grid.origin_x) / base.pixel_size_x - kEps);
    const double rows = std::ceil((grid.origin_y - min_y) / base.pixel_size_y - kEps);
    require_cells(cols, rows, "region window");
    grid.width = static_cast<int>(cols);
    grid.height = static_cast<int>(rows);
    return grid;
}

/// Exact crop/copy for the same plane, same cell and a lattice-aligned window:
/// no interpolation, so cut-only is lossless.
template <typename T>
GeoRaster<T> copy_window(const GeoRaster<T>& src, const RasterGrid& grid, T missing) {
    GeoRaster<T> out;
    out.grid = grid;
    out.channels = src.channels;
    out.data.assign(static_cast<std::size_t>(grid.width) * static_cast<std::size_t>(grid.height) *
                        static_cast<std::size_t>(src.channels),
                    missing);
    const long dc = std::lround((grid.origin_x - src.grid.origin_x) / src.grid.pixel_size_x);
    const long dr = std::lround((src.grid.origin_y - grid.origin_y) / src.grid.pixel_size_y);
    for (int row = 0; row < grid.height; ++row) {
        const long sr = dr + row;
        if (sr < 0 || sr >= src.grid.height) {
            continue;
        }
        for (int col = 0; col < grid.width; ++col) {
            const long sc = dc + col;
            if (sc < 0 || sc >= src.grid.width) {
                continue;
            }
            for (int ch = 0; ch < src.channels; ++ch) {
                out.at(col, row, ch) = src.at(static_cast<int>(sc), static_cast<int>(sr), ch);
            }
        }
    }
    return out;
}

bool aligned_copy(const RasterGrid& src, const RasterGrid& grid) {
    if (std::abs(grid.pixel_size_x / src.pixel_size_x - 1.0) > kEps ||
        std::abs(grid.pixel_size_y / src.pixel_size_y - 1.0) > kEps) {
        return false;
    }
    const double fx = (grid.origin_x - src.origin_x) / src.pixel_size_x;
    const double fy = (src.origin_y - grid.origin_y) / src.pixel_size_y;
    return std::abs(fx - std::round(fx)) <= 1e-6 && std::abs(fy - std::round(fy)) <= 1e-6;
}

template <typename T>
void apply_cut(GeoRaster<T>& raster, const std::vector<CutRing>& rings, T missing) {
    if (rings.empty()) {
        return;
    }
    for (int row = 0; row < raster.grid.height; ++row) {
        for (int col = 0; col < raster.grid.width; ++col) {
            const Eigen::Vector2d c = raster.grid.pixel_center(col, row);
            if (inside_rings(rings, c.x(), c.y())) {
                continue;
            }
            for (int ch = 0; ch < raster.channels; ++ch) {
                raster.at(col, row, ch) = missing;
            }
        }
    }
}

void validate_rings(const std::vector<CutRing>& rings) {
    for (const CutRing& ring : rings) {
        if (ring.size() < 3) {
            throw ValueError("TransformRaster: a cut polygon needs at least 3 vertices");
        }
        for (const Eigen::Vector2d& v : ring) {
            if (!std::isfinite(v.x()) || !std::isfinite(v.y())) {
                throw ValueError("TransformRaster: cut polygon vertices must be finite");
            }
        }
    }
}

template <typename T>
GeoRaster<T> run(const GeoRaster<T>& src, const CRS& source_crs, const TransformRequest& request,
                 T missing, const ReprojectOptions& options) {
    if (src.empty() || src.grid.width <= 0 || src.grid.height <= 0) {
        throw ValueError("TransformRaster: the source raster is empty");
    }
    validate_rings(request.boundary);
    const bool same = same_plane(source_crs, request.target);
    const RasterGrid grid = plan_transform_grid(src.grid, source_crs, request);
    GeoRaster<T> out;
    if (same && aligned_copy(src.grid, grid)) {
        out = copy_window(src, grid, missing);
    } else {
        const crs::CoordinateSystem from = container_crs(source_crs);
        const crs::CoordinateSystem to = same ? from : container_crs(request.target);
        out = reproject(src, from, to, grid, options);
    }
    apply_cut(out, request.boundary, missing);
    return out;
}

}  // namespace

CRS transform_output_crs(const CRS& source, const TransformRequest& request) {
    return request.target.is_set() ? request.target : source;
}

RasterGrid plan_transform_grid(const RasterGrid& source_grid, const CRS& source_crs,
                               const TransformRequest& request) {
    if (source_grid.width <= 0 || source_grid.height <= 0 || !(source_grid.pixel_size_x > 0.0) ||
        !(source_grid.pixel_size_y > 0.0)) {
        throw ValueError("TransformRaster: the source grid is empty");
    }
    const bool same = same_plane(source_crs, request.target);
    RasterGrid grid = base_grid(source_grid, source_crs, request, same);
    if (request.region.has_value()) {
        grid = windowed(grid, *request.region);
    }
    return grid;
}

bool inside_rings(const std::vector<CutRing>& rings, double x, double y) {
    for (const CutRing& ring : rings) {
        bool inside = false;
        const std::size_t n = ring.size();
        for (std::size_t i = 0, j = n - 1; i < n; j = i++) {
            const Eigen::Vector2d& a = ring[i];
            const Eigen::Vector2d& b = ring[j];
            if ((a.y() > y) != (b.y() > y) &&
                x < (b.x() - a.x()) * (y - a.y()) / (b.y() - a.y()) + a.x()) {
                inside = !inside;
            }
        }
        if (inside) {
            return true;
        }
    }
    return false;
}

GeoRaster<float> transform_raster(const GeoRaster<float>& source, const CRS& source_crs,
                                  const TransformRequest& request) {
    ReprojectOptions options;
    options.resampling = request.method;
    options.nodata_in = request.nodata_in;
    options.nodata_out = request.nodata_out;
    GeoRaster<float> out = run(source, source_crs, request, request.nodata_out, options);
    if (request.nodata_in != request.nodata_out) {
        // Nearest and the exact crop copy source cells verbatim, so a stored
        // sentinel must be rewritten to the requested one.
        for (float& v : out.data) {
            if (v == request.nodata_in) {
                v = request.nodata_out;
            }
        }
    }
    return out;
}

GeoRaster<std::uint8_t> transform_raster(const GeoRaster<std::uint8_t>& source,
                                         const CRS& source_crs, const TransformRequest& request) {
    if (source.channels < 1 || source.channels > 4) {
        throw ValueError("TransformRaster: an orthomosaic raster has 1 to 4 channels");
    }
    ReprojectOptions options;
    options.resampling = request.method;
    options.blend_u8 = true;
    return run(source, source_crs, request, std::uint8_t{0}, options);
}

}  // namespace alphashape::elevation
