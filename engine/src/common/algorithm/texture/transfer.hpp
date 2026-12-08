#pragma once

// Texture transfer between two models of the same surface, and the per-face
// image assignments that BuildTexture can honour.
//
// Transfer. The destination model carries a UV layout; the source model carries
// a UV layout plus one or more texture pages. Every destination texel is carried
// to a point on the destination surface (barycentric position inside its UV
// triangle), that point is projected to the closest point of the SOURCE surface,
// and the source page is read there. The two meshes need not share topology: a
// decimated or refined copy of the source transfers just as well. A texel is the
// mean of a 2x2 box of such samples (quarter-texel offsets, bilinear reads), and
// the finished page gets a gutter grown outward from the covered texels.
//
// When both meshes are the very same triangle list and a single page is
// involved, the exact barycentric re-bake of common/algorithm/mesh/transfer.hpp
// is used instead, so the existing ImportModel behaviour is one special case.
//
// Assigned images. The chunk meta may hold overrides "AssignImage/<faces>" with
// <faces> either one face index "12" or an inclusive range "10-40", and a value
// naming a camera, by id ("7") or by label. With use_assigned_images the named
// camera becomes the only candidate for those faces.

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "common/algorithm/texture/face_views.hpp"
#include "common/core/types.hpp"
#include "image/image.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape::texturing {

/// True when both meshes have the same vertices and the same face index lists.
bool has_same_topology(const Mesh& a, const Mesh& b);

/// Copy the UV layout (pool, per-face indices and page table) of `source` onto
/// `destination`. Throws ValueError, naming both face counts, when the face
/// counts differ or the faces do not index the vertices identically, and when
/// the source has no UV layout.
void transfer_uv(Mesh& destination, const Mesh& source);

/// Transfer one page: every destination face on `destination_page` (all faces
/// when the destination has no page table and the page is 0) is baked into a
/// `width` x `height` image from `source` and its pages. `gutter_px` is the
/// number of passes the gutter grows outward. Throws ValueError for empty
/// inputs, a missing UV layout on either mesh, pages of differing channel
/// counts or a face addressing a page the source does not have.
Image transfer_texture_surface(const Mesh& destination, int destination_page, const Mesh& source,
                               const std::vector<Image>& source_pages, int width, int height,
                               int gutter_px = 4);

/// Transfer every page of the destination layout (mesh_page_count(destination)
/// pages, each `size` x `size`).
std::vector<Image> transfer_texture_pages(const Mesh& destination, const Mesh& source,
                                          const std::vector<Image>& source_pages, int size,
                                          int gutter_px = 4);

/// One override: faces first..last (inclusive) take their colour from `camera_id`.
struct FaceAssignment {
    std::int64_t first = 0;
    std::int64_t last = 0;
    std::int32_t camera_id = -1;
};

/// Meta key prefix of an assignment.
inline constexpr const char* kAssignImagePrefix = "AssignImage/";

/// Read every "AssignImage/<faces>" entry of `meta`, in key order. `cameras`
/// lists (id, label) of the chunk's cameras. Throws ValueError for a malformed
/// face range, a range outside [0, face_count), an unknown camera, or an
/// inverted range.
std::vector<FaceAssignment> parse_assigned_images(
    const Meta& meta, std::size_t face_count,
    const std::vector<std::pair<std::int32_t, std::string>>& cameras);

/// Restrict the candidate views of the assigned faces to the assigned camera.
/// A later entry wins over an earlier one on overlapping ranges. Throws
/// ValueError when an assigned camera has no entry in `views` (disabled or not
/// aligned) or `face_views` does not cover the faces.
void apply_assigned_images(FaceViews& face_views, const std::vector<FaceAssignment>& assignments,
                           const std::vector<TexView>& views);

}  // namespace alphashape::texturing
