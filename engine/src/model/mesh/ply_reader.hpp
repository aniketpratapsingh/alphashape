#pragma once

// PLY import: read a triangle/polygon mesh from an ASCII or binary
// little-endian PLY file. The counterpart of write_ply(Mesh) in ply.hpp.
//
// Understood: the `vertex` element's x/y/z (any numeric type), optional
// red/green/blue (kept only when all three are present; 8-bit, or floats in
// [0,1]) and `confidence`; the `face` element's `vertex_indices` (or
// `vertex_index`) list, with polygons fan-triangulated. Every other element and
// property is skipped by size, so files from other tools load as long as they
// are not big-endian.
//
// The file is consumed through a fixed-size buffer; it is never held in memory
// as a whole.
//
// Errors: ProjectIOError for an unreadable or truncated file; ValueError for a
// malformed header, a big-endian or unknown format, a file with no face element
// (a point cloud), or an out-of-range vertex index.

#include <string>

#include "model/mesh/mesh.hpp"

namespace alphashape {

/// Read `path` as a PLY mesh.
Mesh read_ply_mesh(const std::string& path);

}  // namespace alphashape
