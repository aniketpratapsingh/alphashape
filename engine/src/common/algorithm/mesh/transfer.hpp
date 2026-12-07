#pragma once

// Texture transfer: re-bake a source texture onto another UV layout of the same
// surface.
//
// The two layouts are two parametrisations of ONE triangle list: face f of the
// destination layout and face f of the source layout are the same triangle, so a
// destination texel inside face f's UV triangle has barycentric coordinates that
// carry over to the source face's UV triangle. Each destination texel is
// evaluated at its centre with a 2x2 box filter: the mean of four samples taken a
// quarter texel off the centre along both axes, each a bilinear read of the
// source image (edge-clamped). Texels no face covers are filled by repeating the
// nearest covered texels outward for a few passes (a gutter that keeps bilinear
// reads at island borders clean); the rest stay black.
//
// Only 1- and 3-channel images are accepted (the engine's Image contract).

#include "image/image.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape {

/// Re-bake `source` (addressed by `source_layout`'s uvs/uv_faces) onto the UV
/// layout of `destination_layout`, producing a `width` x `height` image with
/// the source's channel count. Both meshes need uv_faces with one entry per
/// face and the same face count. Throws ValueError otherwise, or when the size
/// or source image is empty.
Image transfer_texture(const Mesh& destination_layout, const Mesh& source_layout,
                       const Image& source, int width, int height);

}  // namespace alphashape
