#pragma once

// Height-field meshing for BuildModel (surface_type "height_field").
//
// The sources (depth maps, the dense cloud or the tie points) are rasterised
// top-down into a regular grid by the DEM builder's per-cell rasteriser (one
// height per cell, the median of the samples that fell in it). A cell whose
// samples span more than `max_height_spread` is a vertical discontinuity or an
// overhang: it takes the MAXIMUM height (the top surface, as in a DSM) and is
// counted as flagged. The mesh is then the 2.5D triangulation of the cell
// centres with a fixed diagonal pattern (two triangles per grid square, both
// wound counter-clockwise seen from above), so it is single-valued over the
// plane by construction. Cells without samples are holes: a triangle is emitted
// only when all three of its corners are valid.
//
// The grid lives in the plane frame BuildDem uses (the chunk's own CRS plane for
// a georeferenced chunk, the chunk-local frame otherwise); vertices are mapped
// back into chunk-local coordinates, so the result is directly comparable with
// the other BuildModel outputs.

#include <cstddef>
#include <string>

#include "common/core/chunk.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape::meshing {

struct HeightFieldOptions {
    /// "depth_maps", "point_cloud" or "tie_points".
    std::string source = "depth_maps";
    /// Cell size in plane units; <= 0 derives it from the source spacing.
    double resolution = 0.0;
    /// Largest height range one cell may hold before it takes its maximum.
    double max_height_spread = 0.5;
};

struct HeightFieldResult {
    Mesh mesh;
    std::size_t grid_width = 0;
    std::size_t grid_height = 0;
    std::size_t valid_cells = 0;
    /// Cells whose samples spanned more than max_height_spread.
    std::size_t flagged_cells = 0;
};

/// Build the height-field mesh. Throws ValueError for an unknown source, an
/// empty source, a source that yields no triangle, or one that is mostly
/// vertical / overhanging (more than half of the occupied cells flagged), which
/// a single-valued surface cannot represent. Fewer flagged cells only log a
/// warning.
HeightFieldResult build_height_field(const Chunk& chunk, const HeightFieldOptions& options);

}  // namespace alphashape::meshing
