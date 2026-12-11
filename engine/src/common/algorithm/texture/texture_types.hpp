#pragma once

// Non-colour texture maps baked against a model's UV layout: tangent-space
// normals, ambient occlusion and displacement. None of them looks at the
// photographs; each is computed from the mesh geometry alone, texel by texel,
// page by page (a face belongs to the page named by Mesh::uv_page).
//
//   normal        the smooth (vertex-interpolated) surface normal expressed in
//                 each face's tangent frame, encoded n * 0.5 + 0.5. The frame is
//                 built from the UV layout: x along increasing u, y toward the
//                 top of the image (decreasing v), z the geometric normal. A
//                 face that follows its smooth normal exactly reads (0.5, 0.5, 1).
//   occlusion     the fraction of cosine-weighted hemisphere rays that leave the
//                 surface without touching the mesh within a radius; white =
//                 open, dark = enclosed. Texels outside every chart are white.
//   displacement  height above a plane fitted per chart (area-weighted mean
//                 normal through the area-weighted centroid), stored 8-bit as
//                 (h - lo) / (hi - lo) * 255 with one (lo, hi) for the whole
//                 model so pages are comparable.
//
// Texels that no face covers but that lie within `dilation_px` of a chart take
// the nearest covered value, so filtering at a chart edge stays clean.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "base/algorithm/bvh.hpp"
#include "image/image.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape::texturing {

enum class TextureType { Diffuse, Normal, Occlusion, Displacement, Multispectral };

/// Parse "diffuse", "normal", "occlusion", "displacement" or "multispectral";
/// throws ValueError on anything else.
TextureType parse_texture_type(const std::string& text);
/// The lower-case name of `type`, the inverse of parse_texture_type.
std::string to_string(TextureType type);

/// Map a unit normal to its stored colour n * 0.5 + 0.5 (components in [0, 1]).
Eigen::Vector3d encode_normal(const Eigen::Vector3d& n);
/// The inverse: colour in [0, 1]^3 back to a unit normal.
Eigen::Vector3d decode_normal(const Eigen::Vector3d& colour);
/// 8-bit quantisation of an encoded normal.
std::array<std::uint8_t, 3> quantise_normal(const Eigen::Vector3d& n);
/// Normal from 8-bit channels.
Eigen::Vector3d dequantise_normal(const std::uint8_t* rgb);

struct MapOptions {
    int size = 1024;          ///< page side in texels
    int dilation_px = 4;      ///< gutter width
    int occlusion_rays = 32;  ///< hemisphere rays per texel
    /// Ray length; 0 = 0.05 times the bounding-box diagonal.
    double occlusion_radius = 0.0;
};

/// Number of pages the maps need: the mesh's page count.
int map_page_count(const Mesh& mesh);

/// 0.05 * bounding-box diagonal of the mesh, the default occlusion radius.
double default_occlusion_radius(const Mesh& mesh);

/// Tangent-space normal map of one page (3 channels).
Image bake_normal_page(const Mesh& mesh, int page, const MapOptions& options);

/// Ambient-occlusion map of one page (1 channel). `bvh` is built over the whole
/// mesh, so a page sees occluders on every other page.
Image bake_occlusion_page(const Mesh& mesh, const TriangleBvh& bvh, int page,
                          const MapOptions& options);

/// Per face corner height above the chart plane, and the model-wide range.
struct DisplacementField {
    std::vector<std::array<double, 3>> corner_height;
    double lo = 0.0;
    double hi = 0.0;
};
DisplacementField displacement_field(const Mesh& mesh);

/// Displacement map of one page (1 channel, 8-bit over [field.lo, field.hi]).
Image bake_displacement_page(const Mesh& mesh, const DisplacementField& field, int page,
                             const MapOptions& options);

/// Height stored in an 8-bit displacement value.
double decode_displacement(std::uint8_t value, double lo, double hi);

}  // namespace alphashape::texturing
