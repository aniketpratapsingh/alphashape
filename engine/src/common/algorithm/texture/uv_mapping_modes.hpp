#pragma once

// Alternative BuildUV mappings: orthophoto, adaptive orthophoto, spherical and
// camera. All of them are plain geometry on a Mesh (no images are read).
//
//   orthophoto   every vertex is projected onto the horizontal plane; u runs
//                east and v runs south (v = -north), so the texture reads as a
//                top-down map and the texel density follows the projection.
//   adaptive     faces looking up (nz >= a threshold)
//                share one orthophoto chart; the remaining faces (walls) are
//                flattened by the ordinary chart builder. The result is a chart
//                list for the regular atlas packer.
//   spherical    equirectangular coordinates of each vertex's direction from the
//                model centre. Faces that straddle the u = 0/1 seam get their
//                minority corners pool entries at the opposite edge.
//   camera       the vertices are projected through one camera. Faces the camera
//                cannot use (behind it, outside the frame, facing away) are
//                tried against the other cameras in the order given and mapped
//                into that camera's own tile of a square grid.
//
// UV convention as Mesh: u right, v down, texel (i, j) centred at
// ((i + 0.5) / W, (j + 0.5) / H).

#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "model/camera/calibration.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/uv_charts.hpp"

namespace alphashape::texturing {

/// Faces whose unit normal has z at or above this are mapped by the orthophoto
/// chart in the adaptive mode; downward faces use the generic charts so a
/// closed mesh's underside never overlaps its top.
constexpr double kAdaptiveVerticalThreshold = 0.7;

/// Orthophoto mapping onto ONE page: scale = the largest extent of the mesh
/// bounding box (x, y) so the whole mesh fits [0,1]^2 with `padding_px` texels
/// of margin on a `texture_size` page, with equal scale on both axes. Writes
/// mesh.uvs (one per vertex), mesh.uv_faces (= mesh.faces) and clears uv_page.
/// Throws ValueError on a mesh without faces.
void map_orthophoto(Mesh& mesh, int texture_size, int padding_px);

/// The chart list of the adaptive mode: one chart holding every face with
/// nz >= kAdaptiveVerticalThreshold (and every degenerate face), laid out as
/// (x, -y) in world units, plus the generic charts of the other faces.
/// The ortho chart comes first when non-empty. `stats` is as for build_charts().
std::vector<Chart> build_adaptive_charts(const Mesh& mesh, const ChartOptions& options,
                                         ChartStats* stats = nullptr);

/// Spherical mapping: u = atan2(x, z) / 2pi + 0.5, v = acos(y / r) / pi, with
/// (x, y, z) the vertex relative to the bounding-box centre. Writes mesh.uvs,
/// mesh.uv_faces and clears uv_page. The pool never exceeds 3 entries per
/// vertex. Returns the number of faces that straddled the seam.
std::size_t map_spherical(Mesh& mesh);

/// One camera as seen by the camera mapping: the full calibration and the
/// world-to-camera pose (p_cam = R * p + t).
struct MappingCamera {
    std::int32_t id = -1;
    Calibration calibration;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
};

struct CameraMappingStats {
    std::size_t faces_primary = 0;    ///< faces mapped through cameras[0]
    std::size_t faces_fallback = 0;   ///< faces mapped through a later camera
    std::size_t faces_unmapped = 0;   ///< faces no camera could use (collapsed)
};

/// Camera mapping. `cameras` is the preference order, cameras[0] being the one
/// the caller asked for. A camera k uses tile (k % g, k / g) of a g x g grid,
/// g = ceil(sqrt(cameras.size())); with one camera g = 1 and
/// (u, v) = (px / width, py / height) of the projected vertex. A face is usable
/// by a camera when all three corners are in front of it and project inside
/// the frame and the face looks towards the camera. Unusable faces collapse to
/// the origin of tile 0. Writes mesh.uvs, mesh.uv_faces and clears uv_page.
/// Throws ValueError without cameras.
CameraMappingStats map_camera(Mesh& mesh, const std::vector<MappingCamera>& cameras);

}  // namespace alphashape::texturing
