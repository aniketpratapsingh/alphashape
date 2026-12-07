#pragma once

/// @file render.hpp
/// @brief Z-buffer renderers for a point cloud seen from a calibrated camera.
///
/// Conventions are those of the mesh renderer (model/mesh/rasterize.hpp): `R`, `t`
/// map world -> camera, the centre of the top-left pixel is (0.5, 0.5), the output
/// has the calibration's width x height, and a depth is the distance from the
/// camera centre along the pixel's unit bearing. Each point is splatted into a
/// square of pixels around its projection and the nearest point wins every pixel
/// (ties go to the lower point index). Points behind the camera, or that the
/// camera model cannot project, are skipped. The point index of the winner is
/// kept in DepthBuffer::face (-1 = empty).

#include <array>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "image/image.hpp"
#include "model/camera/calibration.hpp"
#include "model/cloud/point_attributes.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/point_cloud.hpp"
#include "model/mesh/rasterize.hpp"
#include "model/mesh/render.hpp"

namespace alphashape::cloud {

struct RenderOptions {
    /// Half-width of the splat in pixels. A negative value derives it per point from
    /// the projected point spacing: ceil(0.5 * f * spacing / depth), capped at
    /// `max_splat_radius`. Zero writes exactly one pixel per point.
    int splat_radius = -1;
    int max_splat_radius = 16;
    /// Typical distance between neighbouring points, in world units. Zero estimates it
    /// from the cloud (median nearest-neighbour distance of a subsample).
    double point_spacing = 0.0;
    /// Colour the points by their stored colours; false (or no colours) shades by depth.
    bool use_colours = true;
    /// Colour of the pixels no point covers.
    std::array<std::uint8_t, 3> background{0, 0, 0};
};

/// Median nearest-neighbour distance of (a deterministic subsample of) the cloud;
/// 0 for fewer than two points.
double estimate_point_spacing(const PointCloud& cloud);

/// Nearest-point depth and winning point index per pixel.
DepthBuffer render_depth(const PointCloud& cloud, const Calibration& calibration,
                         const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                         const RenderOptions& options = {});

/// Colour render (image plus coverage byte, 255 where a point landed).
MeshRender render_image(const PointCloud& cloud, const Calibration& calibration,
                        const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                        const RenderOptions& options = {});

/// Silhouette: one byte per pixel, 1 where a point landed and 0 elsewhere.
std::vector<std::uint8_t> render_mask(const PointCloud& cloud, const Calibration& calibration,
                                      const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                                      const RenderOptions& options = {});

/// Camera-frame normals encoded as (n + 1) / 2 * 255, flipped to face the camera;
/// uncovered pixels get the background. Throws ValueError when the cloud has no normals.
MeshRender render_normal_map(const PointCloud& cloud, const Calibration& calibration,
                             const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                             const RenderOptions& options = {});

/// render_image at a size whose longer side is `max_size`, keeping the aspect ratio
/// (never larger than the calibration's size). Throws ValueError for max_size < 1.
MeshRender render_preview(const PointCloud& cloud, const Calibration& calibration,
                          const Eigen::Matrix3d& R, const Eigen::Vector3d& t, int max_size,
                          const RenderOptions& options = {});

}  // namespace alphashape::cloud
