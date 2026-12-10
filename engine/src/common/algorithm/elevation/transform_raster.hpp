#pragma once

// TransformRaster: reproject, resample and cut an elevation or orthomosaic
// raster into a NEW raster.
//
// This layer is the pure raster algorithm; the task adapter lives in
// transform_raster_task.{hpp,cpp}. It composes the engine's own reprojection
// (model/raster/reproject.hpp: inverse mapping through the CRS engine, a coarse
// lattice of exact transforms) and adds
//   * a target-grid plan from a target CRS, an (optionally anisotropic) cell
//     size and a target-CRS window,
//   * the resampling kernel choice (nearest / bilinear / Catmull-Rom cubic),
//   * a polygon cut that masks every cell whose centre lies outside.
//
// Semantics.
//   * An unset target CRS keeps the raster's own CRS: the operation is a
//     resample and/or cut inside one plane. With the source cell size and a
//     window aligned to the source lattice it is an exact crop (cells are
//     copied, never interpolated).
//   * A DEM is nodata-aware: nodata taps carry no weight, a cell with too little
//     valid weight is nodata, and cubic falls back to bilinear next to nodata
//     (the cubic result is clamped to the neighbourhood's value range, so a step
//     edge never overshoots).
//   * An orthomosaic (u8, 4 channels = RGBA) blends on premultiplied alpha, so a
//     transparent cell never bleeds colour into an opaque neighbour.
//   * Cells not covered by the source, or outside the cut polygon, are nodata
//     (float) or all-zero (u8: alpha 0).

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include <Eigen/Core>

#include "common/core/types.hpp"
#include "model/raster/geo_raster.hpp"
#include "model/raster/reproject.hpp"

namespace alphashape::elevation {

/// A closed ring of (x, y) vertices in the OUTPUT CRS.
using CutRing = std::vector<Eigen::Vector2d>;

struct TransformRequest {
    /// Target CRS; unset keeps the raster's own.
    CRS target;
    /// Output cell size in target CRS units. 0 = automatic (the source cell
    /// measured at the raster centre, or the source cell itself when the CRS is
    /// unchanged). Setting only one of the two uses it for both axes.
    double resolution_x = 0.0;
    double resolution_y = 0.0;
    /// Output window {min_x, min_y, max_x, max_y} in the target CRS. The grid is
    /// aligned to the cell lattice the unwindowed output would have had.
    std::optional<std::array<double, 4>> region;
    Resampling method = Resampling::Bilinear;
    /// The raster's stored sentinel and the one written (float rasters).
    float nodata_in = -32767.0F;
    float nodata_out = -32767.0F;
    /// Cut polygon rings in the target CRS; a cell is kept when its centre is
    /// inside ANY ring. Empty = no cut.
    std::vector<CutRing> boundary;
};

/// The CRS of the result: the request's, else `source`.
CRS transform_output_crs(const CRS& source, const TransformRequest& request);

/// The output grid for `source_grid` under `request` (before any cut).
/// @throws ValueError for a negative / non-finite resolution, an empty or
///         inverted region, a reprojection with no source CRS, or a grid with
///         fewer than one cell.
RasterGrid plan_transform_grid(const RasterGrid& source_grid, const CRS& source_crs,
                               const TransformRequest& request);

/// True when (x, y) is inside any of the rings (even-odd rule per ring).
bool inside_rings(const std::vector<CutRing>& rings, double x, double y);

GeoRaster<float> transform_raster(const GeoRaster<float>& source, const CRS& source_crs,
                                  const TransformRequest& request);

GeoRaster<std::uint8_t> transform_raster(const GeoRaster<std::uint8_t>& source,
                                         const CRS& source_crs,
                                         const TransformRequest& request);

}  // namespace alphashape::elevation
