#pragma once

// DEM source selection (BuildDem): which samples feed the surface and which
// cells of the output grid are kept.
//
//   * a class filter over a classified dense cloud,
//   * a region rectangle (centre + size, in plane units),
//   * boundary polygons rasterised onto the grid with the even-odd rule at
//     cell centres.
//
// Everything here works in the plane frame and is independent of the chunk, so
// it is testable on bare vectors. With no class, region or boundary selected
// none of this code runs and BuildDem's output is unchanged.

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "model/cloud/point_attributes.hpp"
#include "model/mesh/point_cloud.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape::elevation {

/// An axis-aligned rectangle in plane units.
struct PlaneRect {
    Eigen::Vector2d min = Eigen::Vector2d::Zero();
    Eigen::Vector2d max = Eigen::Vector2d::Zero();

    bool contains(const Eigen::Vector2d& p) const {
        return p.x() >= min.x() && p.x() <= max.x() && p.y() >= min.y() && p.y() <= max.y();
    }
};

/// A closed polygon ring in plane units (the closing edge is implied).
using Ring = std::vector<Eigen::Vector2d>;

/// Resolves class names (or decimal indices, see parse_point_class) to classes,
/// dropping duplicates. Throws ValueError listing the 18 valid names for an
/// unknown entry.
std::vector<PointClass> parse_class_names(const std::vector<std::string>& names);

/// One byte per point, 1 for a point whose class is in `classes`. A cloud with
/// no class data counts every point as PointClass::Created. An empty `classes`
/// keeps every point.
std::vector<std::uint8_t> class_keep_mask(const PointCloud& cloud,
                                          const std::vector<PointClass>& classes);

/// The rectangle of a region "cx, cy, sx, sy" (centre and full size). Throws
/// ValueError for a size that is not positive or a non-finite value.
PlaneRect region_rect(double cx, double cy, double sx, double sy);

/// Parses the text form "cx,cy,sx,sy" (commas and/or spaces). Empty text yields
/// nullopt. Throws ValueError unless it holds exactly four finite numbers with
/// positive sizes.
std::optional<PlaneRect> parse_region(const std::string& text);

/// The bounding rectangle of all ring vertices. Throws ValueError when no ring
/// has at least three vertices.
PlaneRect rings_bounds(const std::vector<Ring>& rings);

/// Intersection of two rectangles, nullopt when they do not overlap.
std::optional<PlaneRect> intersect(const PlaneRect& a, const PlaneRect& b);

/// One byte per cell (row-major), 1 where the cell centre lies inside the
/// region of the rings under the even-odd rule (a hole ring inside an outer ring
/// is excluded). Rings with fewer than three vertices are ignored.
std::vector<std::uint8_t> rasterise_rings_even_odd(const RasterGrid& grid,
                                                   const std::vector<Ring>& rings);

/// One byte per cell, 1 where the cell centre lies inside `rect` (edges
/// inclusive).
std::vector<std::uint8_t> rasterise_rect(const RasterGrid& grid, const PlaneRect& rect);

}  // namespace alphashape::elevation
