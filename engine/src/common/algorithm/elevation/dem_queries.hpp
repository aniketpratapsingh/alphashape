#pragma once

// Read-only queries on a finished DEM: elevation at a point, slope and aspect,
// the nearest valid cell, a profile along a polyline, the volume between the
// surface and a base inside a polygon, and summary statistics.
//
// All coordinates are the DEM's own plane coordinates (the grid's CRS). Slope
// and volume assume a planar grid in metre-like units; on a geographic grid
// (degrees) the numbers are in degree units and the caller must convert.
//
// A cell is "valid" when its value is neither the DEM's nodata sentinel nor NaN.

#include <cstddef>
#include <functional>
#include <optional>
#include <vector>

#include <Eigen/Core>

#include "common/core/chunk.hpp"

namespace alphashape::elevation {

/// A simple polygon ring (implicitly closed), vertices in plane coordinates.
using DemPolygon = std::vector<Eigen::Vector2d>;

/// Is the DEM cell (col, row) inside the grid and valid?
bool dem_cell_valid(const Elevation& dem, int col, int row);

/// Bilinear height at (x, y), nodata aware: the weights of invalid neighbours
/// are dropped and the rest renormalised. Empty when the point is off the grid
/// or none of the four surrounding cells is valid.
std::optional<double> altitude(const Elevation& dem, double x, double y);

/// Horn (1981) 3x3 gradient at a cell, in height units per plane unit: `dzdx`
/// grows toward the east, `dzdy` toward the north. A neighbour that is off the
/// grid or invalid is replaced by the centre value (so edges and holes degrade
/// gracefully). Empty when the centre cell itself is invalid.
struct DemGradient {
    double dzdx = 0.0;
    double dzdy = 0.0;
};
std::optional<DemGradient> horn_gradient(const Elevation& dem, int col, int row);

struct SlopeAspect {
    double height = 0.0;
    /// Steepness in degrees, 0 = flat, 90 = vertical.
    double slope_deg = 0.0;
    /// Direction the surface faces (steepest descent), degrees clockwise from
    /// north in [0, 360). -1 on a perfectly flat cell, where it is undefined.
    double aspect_deg = -1.0;
};

/// Height, slope and aspect of the cell containing (x, y). Empty when the
/// point is off the grid or that cell is invalid.
std::optional<SlopeAspect> altitude_slope_aspect(const Elevation& dem, double x, double y);

struct PickedPoint {
    double x = 0.0;  ///< cell centre, plane coordinates
    double y = 0.0;
    double height = 0.0;
    int col = 0;
    int row = 0;
    /// Plane distance from the query point to the cell centre.
    double distance = 0.0;
};

/// The valid cell whose centre is nearest to (x, y). `max_radius_cells` limits
/// the search (in cells from the cell containing, or nearest to, the point);
/// negative = the whole grid. Empty when no valid cell is within range.
std::optional<PickedPoint> pick_point(const Elevation& dem, double x, double y,
                                      int max_radius_cells = -1);

struct ProfileSample {
    double x = 0.0;
    double y = 0.0;
    /// Distance along the polyline from its first vertex.
    double distance = 0.0;
    /// False where the DEM has no height at (x, y); `height` is then 0.
    bool valid = false;
    double height = 0.0;
};

/// Heights sampled every `step` plane units along the polyline (starting at its
/// first vertex, ending exactly on its last). Throws ValueError for fewer than
/// two vertices, a non-finite vertex or a step that is not a positive number.
/// Zero-length segments contribute nothing; a polyline of zero total length
/// yields the single first-vertex sample.
std::vector<ProfileSample> profile(const Elevation& dem, const std::vector<Eigen::Vector2d>& polyline,
                                   double step);

/// Height of the base at a plane point, or empty where undefined (that cell is
/// then skipped by the volume).
using BaseFn = std::function<std::optional<double>(double x, double y)>;

/// The plane z = a*x + b*y + c as a base.
struct BasePlane {
    double a = 0.0;
    double b = 0.0;
    double c = 0.0;
};
BaseFn base_from_plane(const BasePlane& plane);
/// Another DEM as the base (bilinear altitude; undefined where it has no height).
BaseFn base_from_dem(const Elevation& base);

struct VolumeResult {
    /// Volume where the DEM is above the base (a fill when the base is the
    /// design level), in plane units cubed.
    double above = 0.0;
    /// Volume where the DEM is below the base (positive number).
    double below = 0.0;
    /// above - below.
    double net = 0.0;
    /// Plane area of the cells counted.
    double area = 0.0;
    std::size_t cells = 0;          ///< cells whose centre is in the polygon and counted
    std::size_t skipped_cells = 0;  ///< in the polygon but DEM-invalid or base-undefined
};

/// Integrates (height - base) over the cells whose centres lie inside `polygon`
/// (even-odd rule), cell area times the centre value (the midpoint rule, exact
/// for planar and bilinear surfaces). Throws ValueError for a polygon with
/// fewer than three vertices.
VolumeResult volume(const Elevation& dem, const DemPolygon& polygon, const BaseFn& base);

struct DemStatistics {
    std::size_t cells = 0;          ///< valid cells counted
    std::size_t nodata_cells = 0;   ///< cells in the region with no height
    double area = 0.0;              ///< plane area of the valid cells
    double min = 0.0;
    double max = 0.0;
    double mean = 0.0;
    double median = 0.0;
    double stddev = 0.0;            ///< population standard deviation
};

/// Statistics of the valid cells, restricted to the polygon when one is given
/// (cell centres, even-odd). All values are 0 when no valid cell is counted.
DemStatistics statistics(const Elevation& dem, const DemPolygon* polygon = nullptr);

/// Even-odd point-in-polygon test.
bool point_in_polygon(const DemPolygon& polygon, double x, double y);

}  // namespace alphashape::elevation
