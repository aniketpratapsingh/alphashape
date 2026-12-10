#pragma once

// Mesh visibility for the orthorectifier.
//
// A DEM is a height FIELD: it holds one height per ground cell, so a wall, an
// overhang or a thin screen that the surface raster does not contain can never
// hide a ground point from a camera. When the chunk carries a mesh, this module
// answers the visibility question against the mesh itself: the triangles are
// rasterised into a per-camera depth buffer (a z-buffer in the photograph's own
// image space, perspective-correct), and a surface point is hidden when the
// buffer holds a triangle clearly nearer to the camera along the same pixel.
//
// The buffer lives in the camera's frame, the frame the pose acts in (the
// chunk-local frame, the same one the mesh vertices are stored in), so no plane
// mapping is involved. It is built at a reduced resolution (at most
// `max_side` buffer pixels on the long side) because it only needs to resolve
// occluders, not texture.
//
// A triangle with a vertex behind the camera or outside the projection's
// domain is skipped (it cannot be seen through the lens model, and clipping
// against a distorted image plane is not worth its cost); such a triangle can
// only fail to hide something, never hide something wrongly.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "common/algorithm/ortho/orthorectify.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape::ortho {

/// The nearest mesh depth per pixel, seen from one camera.
struct MeshDepthMap {
    int width = 0;           ///< buffer size in buffer pixels
    int height = 0;
    double scale = 1.0;      ///< full-resolution sensor pixels per buffer pixel
    /// Camera-space z (metres along the optical axis) of the nearest triangle
    /// per buffer pixel; +infinity where no triangle covers it.
    std::vector<float> depth;

    bool empty() const { return width <= 0 || height <= 0; }

    /// True when a surface point at camera depth `z`, landing on the sensor
    /// pixel (u, v) (full-resolution sensor coordinates, 0.5 = first pixel
    /// centre), is hidden behind the mesh: the buffer holds a triangle nearer
    /// than `z` by more than `tolerance` metres plus a relative slack of 1% of
    /// `z`. The slack absorbs the depth change of a sloping surface across one
    /// buffer pixel and keeps the surface from occluding itself.
    bool occludes(double u, double v, double z, double tolerance) const;
};

/// Rasterise `mesh` (chunk-local positions) as seen by `camera` (the pose in
/// the same frame; the calibration supplies the lens model and sensor size).
/// `max_side` bounds the buffer's long side. Returns an empty map when the
/// camera has no sensor size or the mesh is empty.
MeshDepthMap render_mesh_depth(const Mesh& mesh, const OrthoCamera& camera, int max_side);

}  // namespace alphashape::ortho
