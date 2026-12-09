#pragma once

// Seamlines as vector shapes, and shapes as hard seam constraints.
//
// The orthomosaic's per-cell label field says which camera supplies each cell.
// Two conversions make that field editable by hand:
//
//   * labels -> chains: the boundaries between differently labelled regions are
//     traced along the cell-corner lattice (the contour of a piecewise constant
//     field is exactly the set of lattice edges between unequal neighbours, so
//     no interpolation is needed), cut where three or more regions meet, and
//     simplified with Douglas & Peucker (1973) to a tolerance of half a cell.
//     Every chain records the camera on its left and on its right, looking along
//     the direction of travel on a north-up map (row 0 is north); the chain is
//     walked with the camera of the smaller id on its left, so the two ends of
//     one boundary never disagree about which side is which.
//   * shapes -> constraints: a polygon forces every cell whose centre lies inside
//     it to one camera; a seam polyline forces the cells beside it to its left
//     and right cameras (a band of about one cell on each side), which pins the
//     seam's position but leaves the rest of the labelling to the optimiser.
//     When two constraints force one cell to different cameras, the later one in
//     the list wins and the conflict is counted.
//
// Coordinates are grid pixel coordinates: x grows with the column, y with the
// row, and cell (c, r) spans [c, c + 1) x [r, r + 1), so its centre is at
// (c + 0.5, r + 0.5) and lattice corners are integer points.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace alphashape::ortho {

struct SeamPoint {
    double x = 0.0;
    double y = 0.0;
};

/// One boundary between two cameras' regions.
struct SeamChain {
    std::int32_t left = -1;    ///< camera on the left of the direction of travel
    std::int32_t right = -1;   ///< camera on the right
    bool closed = false;       ///< a ring (points do not repeat the first vertex)
    std::vector<SeamPoint> points;
};

/// Douglas-Peucker simplification: the result keeps the endpoints and every
/// vertex of `points` lies within `tolerance` of the simplified line. A closed
/// ring is passed with its first vertex repeated at the end.
std::vector<SeamPoint> simplify_polyline(const std::vector<SeamPoint>& points,
                                         double tolerance);

/// The seam chains of a label field (row-major width x height, camera ids or -1).
/// Only boundaries between two labelled regions produce a chain; the edge of
/// the covered area and of the grid are not seams. Chains are ordered by the
/// raster position of their first lattice edge, so the output is deterministic.
///
/// `downscale_level` > 0 extracts on a 2^level times coarser grid (each coarse
/// cell takes the label at its centre) and scales the vertices back, the cheap
/// way to get a rough seamline over a very large mosaic. `tolerance_cells` is
/// then measured in cells of that COARSE grid.
std::vector<SeamChain> extract_seam_chains(int width, int height,
                                           const std::vector<std::int32_t>& labels,
                                           double tolerance_cells = 0.5,
                                           int downscale_level = 0);

/// One hard constraint, in grid pixel coordinates of the FULL grid.
struct SeamConstraint {
    enum class Kind {
        Polygon,  ///< the interior is forced to `camera`
        Seam,     ///< the cells beside the polyline are forced to `left` / `right`
    };
    Kind kind = Kind::Polygon;
    std::vector<SeamPoint> points;
    std::int32_t camera = -1;  ///< Polygon: the camera that must supply the interior
    std::int32_t left = -1;    ///< Seam: camera left of travel (-1 = leave free)
    std::int32_t right = -1;   ///< Seam: camera right of travel (-1 = leave free)
    std::int32_t source_id = -1;  ///< id of the shape it came from (for messages)
};

struct ConstraintStats {
    std::size_t forced = 0;     ///< cells forced to a camera
    std::size_t conflicts = 0;  ///< cells forced to a different camera than before
};

/// Rasterise `constraints` onto a window of the grid: the window's cell (c, r)
/// is the full grid's cell (c + col_offset, r + row_offset). `labels` and
/// `pinned` are width*height; a size mismatch resets them to "nothing forced".
/// Existing pins are kept, and a constraint forcing a pinned cell to another
/// camera overrides it and is counted as a conflict. Constraints are applied in
/// list order, so a later one wins.
ConstraintStats rasterize_seam_constraints(const std::vector<SeamConstraint>& constraints,
                                           int width, int height, int col_offset,
                                           int row_offset, std::vector<std::int32_t>& labels,
                                           std::vector<std::uint8_t>& pinned);

/// Seam constraints for each of `chains` (the inverse of extract_seam_chains).
std::vector<SeamConstraint> constraints_from_chains(const std::vector<SeamChain>& chains);

/// The label field the chains describe: the cells beside every chain take its
/// left and right cameras, and every other cell takes the camera of the nearest
/// forced cell (4-neighbour flood, ties by raster order). Cells that nothing
/// reaches stay -1.
std::vector<std::int32_t> labels_from_seam_chains(int width, int height,
                                                  const std::vector<SeamChain>& chains);

}  // namespace alphashape::ortho
