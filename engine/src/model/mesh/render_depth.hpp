#pragma once

/// @file render_depth.hpp
/// @brief A perspective z-buffer: depth image and silhouette of a triangle mesh
/// seen from a calibrated camera (WP-15.4; the renderer later milestones reuse).
///
/// Conventions
///   * `R`, `t` are the camera's extrinsics, world -> camera (p_cam = R p + t),
///     the same convention as `Camera::pose`; mesh vertices are in the frame
///     that `R`, `t` map from.
///   * Pixels follow Calibration: the centre of the top-left pixel is (0.5, 0.5).
///     `calibration.width/height` is the image size the intrinsics were
///     estimated at; a different output `width`/`height` scales the projection
///     proportionally (the whole field of view is rendered at the new size).
///   * The sample is the pixel centre, one sample per pixel, nearest triangle
///     wins; there is no edge anti-aliasing.
///   * Depth is the camera-frame Z of the surface point. A pixel the mesh does
///     not cover holds 0.
///   * Faces whose normal points away from the camera are skipped (a closed,
///     outward-wound mesh hides them anyway), and faces are clipped against a
///     near plane so geometry behind or straddling the camera is safe.
///   * Triangle edges are straight in pixel space: lens distortion bends only the
///     vertices' positions, not the edges between them, which is exact for the
///     undistorted model and a fine approximation for small triangles.
///
/// Work is binned per square screen tile so the tiles rasterise independently
/// (OpenMP) and a face only touches the tiles its bounding box overlaps.

#include <cstdint>

#include <Eigen/Core>

#include "model/camera/calibration.hpp"
#include "model/mesh/mesh.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape {

/// Depth image, `width` x `height`, grid pixel size 1 and origin (0, 0).
/// Throws ValueError for a non-positive size or an invalid calibration.
GeoRaster<float> render_depth(const Mesh& mesh, const Calibration& calibration,
                              const Eigen::Matrix3d& R, const Eigen::Vector3d& t, int width,
                              int height);

/// Silhouette: 255 where `render_depth` finds geometry, 0 elsewhere.
GeoRaster<std::uint8_t> render_mask(const Mesh& mesh, const Calibration& calibration,
                                    const Eigen::Matrix3d& R, const Eigen::Vector3d& t, int width,
                                    int height);

}  // namespace alphashape
