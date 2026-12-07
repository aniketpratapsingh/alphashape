#pragma once

/// @file colorize.hpp
/// @brief Per-vertex colouring of a triangle mesh from photographs, a coloured
/// point cloud or an orthomosaic.
///
/// Every function returns one colour per vertex plus a flag saying whether the
/// source reached that vertex; the caller decides what an unreached vertex
/// becomes (see ColorizeModel).
///
/// Images. For every camera the mesh is rendered into a z-buffer (render_depth,
/// at most kDepthMaxSide pixels on the longer side). A vertex sees a camera when
///   * it projects inside the image onto a pixel the camera's mask uses,
///   * its normal faces the camera (cosine above kMinFacing), and
///   * no surface in the z-buffer neighbourhood of its pixel is clearly closer
///     to the camera than the vertex itself.
/// A visible (vertex, camera) pair scores cos(incidence) * f / depth, the number
/// of pixels the surface spans per metre scaled by the foreshortening. The
/// colour of a vertex is the score-weighted mean of the image colours of its
/// `max_views` best-scoring cameras.
///
/// Point cloud. Each vertex takes the inverse-distance weighted colour of its
/// nearest points within kCloudRadiusEdges mean mesh edge lengths.
///
/// Orthomosaic. Each vertex is moved into the orthomosaic's CRS through the
/// surface frame (chunk-local -> chunk transform -> orthomosaic CRS), looked up in
/// the raster bilinearly (nodata cells excluded), and only vertices that face
/// the sky (normal against the CRS's up direction) are coloured.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include <Eigen/Core>

#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/core/chunk.hpp"
#include "common/core/mask.hpp"
#include "image/image.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/point_cloud.hpp"

namespace alphashape::colorize {

/// Longer side, in pixels, of the z-buffer rendered per camera.
inline constexpr int kDepthMaxSide = 1024;
/// A vertex needs cos(angle between its normal and the direction to the camera)
/// above this to see the camera.
inline constexpr double kMinFacing = 0.15;
/// Point-cloud search radius, in mean mesh edge lengths.
inline constexpr double kCloudRadiusEdges = 2.0;
/// Nearest points averaged per vertex.
inline constexpr int kCloudNeighbours = 4;
/// Cameras blended per vertex by default.
inline constexpr int kDefaultViews = 3;

/// One camera as colourize_from_images reads it.
struct ImageSource {
    std::int32_t camera_id = -1;
    /// The photograph; not owned. Any size: pixel positions scale from the
    /// calibration's size, and 1 channel is read as grey. Leave null and set
    /// `load` to decode it only while this camera is processed (one image in
    /// memory at a time).
    const Image* image = nullptr;
    std::function<Image()> load;
    /// Intrinsics at the pipeline image size.
    Calibration calibration;
    /// World -> camera, the same convention as Camera::pose.
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    /// Optional mask (not owned): a vertex that projects onto a pixel it excludes
    /// does not use this camera.
    const Mask* mask = nullptr;
};

/// One RGB triple per vertex (`colours`, 3 * vertex count bytes) and one flag per
/// vertex (`reached`, 1 where the source coloured it).
struct VertexColours {
    std::vector<std::uint8_t> colours;
    std::vector<std::uint8_t> reached;
    std::size_t reached_count = 0;
};

/// Throws ValueError for `max_views` < 1, a source with neither an image nor a loader, or an
/// invalid calibration.
VertexColours colorize_from_images(const Mesh& mesh, const std::vector<ImageSource>& sources,
                                   int max_views = kDefaultViews);

/// Throws ValueError when the cloud has no colours (3 bytes per point).
VertexColours colorize_from_point_cloud(const Mesh& mesh, const PointCloud& cloud);

/// Throws ValueError for an empty orthomosaic. `frame` maps chunk-local points
/// into the orthomosaic's CRS (build it with elevation::for_options on the
/// orthomosaic's `crs`).
VertexColours colorize_from_orthomosaic(const Mesh& mesh, const Orthomosaic& ortho,
                                        const elevation::SurfaceFrame& frame);

/// Write `result` into `mesh.colours`: reached vertices take the new colour; the
/// others keep their existing colour when `keep_colors` is set and the mesh
/// already has one per vertex, else become neutral grey.
void apply_vertex_colours(Mesh& mesh, const VertexColours& result, bool keep_colors);

}  // namespace alphashape::colorize
