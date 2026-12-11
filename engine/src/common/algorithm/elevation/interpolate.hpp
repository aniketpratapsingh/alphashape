#pragma once

// Elevation raster hole interpolation.
//
// Two pieces:
//   * nearest_sites() — an exact Euclidean distance transform (EDT) over a
//     validity mask, using the Felzenszwalb & Huttenlocher (2012) algorithm
//     ("Distance Transforms of Sampled Functions", Theory of Computing 8),
//     i.e. the lower envelope of parabolas evaluated separably along rows and
//     columns, extended to carry the arg-min site index.
//   * fill_holes() — nearest-neighbour, inverse-distance-weighting, or
//     natural-neighbour (discrete Sibson, Park et al. 2006, IEEE TVCG 12(2))
//     interpolation of the invalid cells of an elevation raster.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace alphashape::elevation {

/// Result of an exact Euclidean distance transform over a validity mask.
struct NearestSites {
    int width = 0;
    int height = 0;
    /// Euclidean distance in cells to the nearest valid cell. 0 at valid
    /// cells, +inf when the raster contains no valid cell at all.
    std::vector<float> distance;
    /// Linear index (y * width + x) of that nearest valid cell; -1 when there
    /// is none. Ties are broken deterministically (lowest linear index wins).
    std::vector<std::int32_t> site;
};

/// Exact EDT (Felzenszwalb-Huttenlocher), separable, O(W*H). `valid[i] != 0`
/// marks a data cell. Throws ValueError on non-positive dimensions or a mask
/// whose size does not equal width*height.
NearestSites nearest_sites(int width, int height,
                           const std::vector<std::uint8_t>& valid);

/// One byte per cell: 1 for an invalid cell that is NOT reachable from the
/// raster border by a 4-connected walk over invalid cells (an interior hole
/// cell), 0 otherwise. This is exactly the fillable set `interior_only` uses
/// when no region is given, exposed so a caller that fills in windows can
/// compute the global region once and hand each window its slice. Throws
/// ValueError on non-positive dimensions or a mask whose size does not equal
/// width*height.
std::vector<std::uint8_t> interior_hole_region(int width, int height,
                                               const std::vector<std::uint8_t>& valid);

/// Hole-filling methods.
enum class HoleFill {
    /// Nearest valid cell's value (Voronoi / piecewise-constant).
    Nearest,
    /// Inverse distance weighting over the k nearest valid cells.
    Idw,
    /// Sibson (natural neighbour) interpolation: discrete (Park et al. 2006),
    /// or exact for holes within HoleFillOptions::sibson_exact_max_sites.
    NaturalNeighbour,
};

struct HoleFillOptions {
    HoleFill method = HoleFill::NaturalNeighbour;
    /// Cells: only holes whose EDT distance to the nearest valid cell is
    /// <= max_distance are filled; farther holes are left invalid.
    double max_distance = std::numeric_limits<double>::infinity();
    /// IDW exponent.
    double idw_power = 2.0;
    /// IDW: number of nearest valid cells to blend (found by expanding rings,
    /// bounded by idw_search_radius).
    int idw_neighbours = 12;
    /// IDW: maximum radius (cells) for the nearest-neighbour search.
    double idw_search_radius = 64.0;
    /// If true, fill only holes not connected (4-connectivity) to the raster
    /// border through invalid cells. Ignored when `region` is non-empty: the
    /// region is then the authority on which cells may be filled.
    bool interior_only = false;
    /// Optional fill region, width*height cells (empty = unused). When given, a
    /// hole cell is fillable only where `region[i] != 0`; `interior_only` no
    /// longer blocks anything, so a hole that reaches the raster border is
    /// filled as long as it lies inside the region. This is what lets a caller
    /// fill the area the survey actually covers (e.g. the cameras' ground
    /// footprints) rather than only holes enclosed by data. The region must not
    /// change the VALUE of any cell, only whether a hole may be filled at all.
    std::vector<std::uint8_t> region;
    /// NaturalNeighbour only: a hole whose bordering data cells number at most
    /// this many is filled with exact Sibson interpolation on their Delaunay
    /// triangulation (see sibson.hpp) instead of the discrete approximation.
    /// 0 keeps the discrete method everywhere.
    int sibson_exact_max_sites = 0;
};

struct HoleFillReport {
    /// Number of previously-invalid cells that received a value.
    std::size_t filled = 0;
    /// Number of cells still invalid after the call.
    std::size_t remaining = 0;
};

/// Fills the invalid cells of `values` in place and sets `valid[i] = 1` for
/// every filled cell. Valid cells are never changed, and their flags stay 1.
/// Throws ValueError on bad dimensions, mismatched buffer sizes, or invalid
/// options (negative power, non-positive idw_neighbours/search radius,
/// negative max_distance).
HoleFillReport fill_holes(int width, int height, std::vector<float>& values,
                          std::vector<std::uint8_t>& valid,
                          const HoleFillOptions& options = {});

}  // namespace alphashape::elevation
