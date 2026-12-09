#pragma once

// The chunk's "seamlines" shape layer: seam chains written out as polylines, and
// hand-drawn shapes read back as hard seam constraints.
//
// Written by BuildSeamlines (one polyline per boundary between two cameras'
// regions, attributes `left_camera` and `right_camera`, plus the marker
// `generated=BuildSeamlines`). Read by BuildOrthomosaic when it is asked to
// honour the layer. A shape carrying the marker describes a RESULT, not an
// instruction, so it is never read back as a constraint; delete the marker
// attribute from a polyline to turn an exported seam into one.
//
// Constraint shapes, in layer (id) order, the last one winning where two disagree:
//   * Polygon (or a closed polyline) with attribute `camera`: every cell whose
//     centre is inside is assigned to that camera.
//   * Polyline with `left_camera` and/or `right_camera`: the seam runs along the
//     polyline, with the named camera on the given side of the direction of
//     travel (vertex order defines left and right on a north-up map).
// Camera attributes are camera ids (Camera::id).

#include <cstddef>
#include <string>
#include <vector>

#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/algorithm/ortho/seam_shapes.hpp"
#include "common/core/chunk.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape::ortho {

inline constexpr const char* kSeamlinesLayer = "seamlines";
inline constexpr const char* kGeneratedMarker = "generated";
inline constexpr const char* kGeneratedBy = "BuildSeamlines";

/// True when `layer` holds at least one shape that is a constraint (a hand-drawn
/// polygon or polyline, not a generated seam and not a point).
bool has_seam_constraints(const Chunk& chunk, const std::string& layer);

/// The constraints the layer holds, in grid pixel coordinates of `grid`.
/// Throws ValueError for a constraint shape with a malformed or unknown camera
/// attribute, or a polygon without a `camera`. A point shape is ignored.
std::vector<SeamConstraint> collect_seam_constraints(const Chunk& chunk,
                                                     const elevation::SurfaceFrame& frame,
                                                     const RasterGrid& grid,
                                                     const std::string& layer);

/// Replace the previously generated shapes of `layer` with one polyline per
/// chain (hand-drawn shapes are kept). Returns the number of polylines written.
std::size_t write_seam_chains(Chunk& chunk, const elevation::SurfaceFrame& frame,
                              const RasterGrid& grid, const std::vector<SeamChain>& chains,
                              const std::string& layer);

}  // namespace alphashape::ortho
