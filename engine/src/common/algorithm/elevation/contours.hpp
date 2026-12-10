#pragma once

// Contour lines from a DEM (marching squares) and their export.
//
// The lattice is the grid of cell CENTRES: a contour cell is the square spanned
// by four neighbouring centres, so a contour is positioned by linear
// interpolation between measured heights and never between a height and the
// raster border. A cell with any no-data corner produces no segment.
//
// Level rule. A corner is "above" a level when its height is >= the level, so a
// height exactly on a level is treated consistently as above and no zero-length
// or doubled segment appears.
//
// Saddle rule (cells whose two diagonal corners are above and the other two
// below): the cell's centre value, the mean of its four corners, decides. A
// centre >= the level joins the two "above" corners (the contour separates the
// two "below" corners); a centre below the level joins the two "below" corners.
// The rule is fixed so the output never depends on traversal order.
//
// Segments are chained into polylines through shared cell edges; a chain that
// returns to its start is closed. Optional Douglas-Peucker simplification
// (Douglas & Peucker 1973) in the plane of the raster, with the tolerance in
// raster units.

#include <string>

#include "common/core/shapes.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape::elevation {

struct ContourOptions {
    double interval = 10.0;  ///< vertical spacing of the levels, > 0
    double base = 0.0;       ///< a level is base + k * interval
    /// Douglas-Peucker tolerance in raster units; 0 keeps every vertex.
    double simplify_tolerance = 0.0;
    float nodata = -32767.0F;
};

/// Name of the shape layer and of the attribute holding the level.
inline constexpr const char* kContourLayer = "contours";
inline constexpr const char* kContourElevationAttribute = "elevation";

/// Builds the contour lines of `dem` as polyline shapes in layer "contours". A
/// vertex is (x, y, level) in the raster's CRS; `closed` is set for a ring.
/// Shapes are ordered by level, then by first appearance in a row-major scan.
/// @throws ValueError for a non-positive interval, an inconsistent raster, a
///         negative tolerance, or an interval so small that it would produce
///         more than 100000 levels.
ShapeLayer build_contours(const GeoRaster<float>& dem, const ContourOptions& options = {});

/// Douglas-Peucker on a polyline's (x, y); the first and last vertex are kept.
/// Z of kept vertices is preserved.
std::vector<Eigen::Vector3d> simplify_polyline(const std::vector<Eigen::Vector3d>& line,
                                               double tolerance);

/// Writes `layer` as a GeoJSON FeatureCollection of LineStrings with an
/// "elevation" property. A non-zero `epsg` adds the legacy named-CRS member so a
/// reader knows the coordinates are not longitude/latitude.
void write_contours_geojson(const std::string& path, const ShapeLayer& layer, int epsg);

}  // namespace alphashape::elevation
