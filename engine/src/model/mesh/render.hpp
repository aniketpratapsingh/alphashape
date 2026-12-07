#pragma once

/// @file render.hpp
/// @brief Colour rendering of a triangle mesh seen from a calibrated camera.
///
/// This builds on the z-buffer of rasterize.hpp (`render_depth`, which returns
/// the nearest face of every pixel) and turns each pixel into a colour:
///
///   * with `RenderOptions::texture` set and a textured mesh (texture
///     coordinates plus a texture page), the colour is the texture page sampled
///     bilinearly at the pixel's texture coordinate, so a render of a textured
///     model shows the texture;
///   * otherwise, with per-vertex colours on the mesh and `texture` set, the
///     interpolated vertex colour;
///   * otherwise a neutral grey shaded by the angle between the surface normal
///     and the viewing ray (facing the camera is brightest), which shows the
///     geometry alone.
///
/// The texture coordinate of a pixel comes from the exact 3-D point the pixel
/// sees (its depth along the unit bearing), expressed in barycentric
/// coordinates of the face, so it is perspective-correct and follows the lens
/// distortion of the calibration. Pixels no face covers get `background` and a
/// zero coverage byte.
///
/// Conventions are those of render_depth: `R`, `t` are world -> camera, the
/// centre of the top-left pixel is (0.5, 0.5), one sample per pixel centre, no
/// anti-aliasing. The output size is the calibration's width x height; use
/// scale_calibration() for a render at another resolution.

#include <array>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "image/image.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape {

struct RenderOptions {
    /// Colour from the texture (or vertex colours) instead of plain shading.
    bool texture = true;
    /// Colour of the pixels no face covers.
    std::array<std::uint8_t, 3> background{0, 0, 0};
};

/// A rendered view: a 3-channel image and one coverage byte per pixel
/// (255 where a face was hit, 0 elsewhere), both calibration.width x height.
struct MeshRender {
    Image image;
    std::vector<std::uint8_t> coverage;
};

/// Render `mesh` seen through `calibration` from the pose `R`, `t`.
/// `textures` are the model's texture pages; only page 0 is read. Throws
/// ValueError for an invalid calibration.
MeshRender render_mesh_image(const Mesh& mesh, const std::vector<Image>& textures,
                             const Calibration& calibration, const Eigen::Matrix3d& R,
                             const Eigen::Vector3d& t, const RenderOptions& options = {});

/// Silhouette of `mesh`: one byte per pixel, 1 where a face covers it, else 0.
std::vector<std::uint8_t> render_mesh_mask(const Mesh& mesh, const Calibration& calibration,
                                           const Eigen::Matrix3d& R, const Eigen::Vector3d& t);

/// Camera-frame face normals encoded as (n + 1) / 2 * 255 per channel, flipped to
/// face the camera. Uncovered pixels get `background` and a zero coverage byte.
MeshRender render_mesh_normal_map(const Mesh& mesh, const Calibration& calibration,
                                  const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                                  const RenderOptions& options = {});

/// render_mesh_image at a size whose longer side is `max_size`, keeping the aspect
/// ratio (never larger than the calibration's size). Throws ValueError for
/// max_size < 1.
MeshRender render_mesh_preview(const Mesh& mesh, const std::vector<Image>& textures,
                               const Calibration& calibration, const Eigen::Matrix3d& R,
                               const Eigen::Vector3d& t, int max_size,
                               const RenderOptions& options = {});

/// The calibration of the same camera rendered at `scale` times its size: width
/// and height are rounded (at least 1) and the focal length, principal point and
/// affinity scale with the image; the dimensionless distortion terms are kept.
/// The covariance is dropped. Throws ValueError for a non-positive or
/// non-finite scale.
Calibration scale_calibration(const Calibration& calibration, double scale);

}  // namespace alphashape
