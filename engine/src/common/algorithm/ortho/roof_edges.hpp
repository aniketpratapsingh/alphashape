#pragma once

// Roof-edge handling for the orthomosaic stage.
//
// A DEM built from images blurs a building: the wall that should be a vertical
// step is a ramp a few cells wide, and the roof's border is rounded. Two things
// suffer from that in a true orthophoto. The occlusion test sees a slanted wall
// instead of a step, so the roof edge is rectified with a visible smear, and
// the seam optimiser has nothing sharp to snap to.
//
// This file offers two opt-in tools that work on a DEM raster:
//
//   * roof_edge_mask(): the cells whose horizontal gradient exceeds a threshold
//     (walls, roof borders, steep banks). The seam optimiser can be told to
//     prefer a seam along those cells (SeamOptions::roof_edges), because a seam
//     that follows a building outline hides the parallax a building shows.
//   * interpolate_dem_roof_edges(): straightens building tops in a WORKING COPY
//     of the DEM. The cells with a gentle gradient are grouped into connected
//     "flat" components (a roof face, the ground); each component of a useful
//     size gets a plane, fitted robustly (RANSAC, then a least-squares refit on
//     its inliers). The steep cells that touch a component and stand within a
//     tolerance of its plane are moved onto the plane, so the roof reaches all
//     the way to its border; a steep cell that is far from every plane (the
//     wall itself) is left alone -- the wall is cut, not smoothed. Flat cells
//     are never modified, so a roof keeps its measured relief.
//
// The plane fit is deterministic: the sampler is seeded from a fixed constant
// and uses the portable integer draws, so the same DEM gives the same result
// everywhere.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "model/raster/geo_raster.hpp"

namespace alphashape::ortho {

struct RoofEdgeOptions {
    /// A cell is an edge when its gradient magnitude (rise per horizontal metre)
    /// exceeds this. A 4-degree roof has a gradient of 0.07; a wall is orders of
    /// magnitude above it.
    double gradient_threshold = 0.5;
    /// Ground metres per raster unit along x and y (1, 1 for a metric DEM).
    double metres_per_unit_x = 1.0;
    double metres_per_unit_y = 1.0;
    /// Flat components smaller than this many cells get no plane.
    int min_component_cells = 16;
    /// RANSAC hypotheses per component.
    int ransac_iterations = 96;
    /// A cell is a plane inlier, and an edge cell is snapped onto it, when it is
    /// within this many metres of the plane.
    double snap_tolerance = 0.3;
    /// At most this many flat cells of a component are used for the fit (a
    /// strided subsample), which bounds the cost on a huge ground component.
    int max_fit_samples = 4096;
};

struct RoofEdgeReport {
    int components = 0;        ///< flat components that received a plane
    std::size_t snapped = 0;   ///< edge cells moved onto a plane
};

/// 1 where the DEM gradient exceeds `options.gradient_threshold`, 0 elsewhere
/// (including every nodata cell and every cell with no valid neighbour). One byte
/// per cell, row-major, the raster's own grid. The gradient uses central
/// differences across valid neighbours and falls back to one-sided differences
/// at a border or beside nodata.
std::vector<std::uint8_t> roof_edge_mask(const GeoRaster<float>& dem, float nodata,
                                         const RoofEdgeOptions& options);

/// Straighten building tops in `dem` (a working copy; see the file comment).
/// `dem` must be a single-channel raster. Cells equal to `nodata` or NaN are
/// never read as heights and never written.
RoofEdgeReport interpolate_dem_roof_edges(GeoRaster<float>& dem, float nodata,
                                          const RoofEdgeOptions& options);

}  // namespace alphashape::ortho
