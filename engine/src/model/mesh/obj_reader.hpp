#pragma once

// OBJ import: read a Wavefront .obj (plus the texture its material library
// names) into a Mesh. The counterpart of write_obj in obj.hpp, so a mesh written
// there reads back with identical vertices and faces.
//
// The file is parsed line by line from a stream (it is never held in memory as
// one string), so a million-face file costs only the mesh it produces.
//
// SUPPORTED SUBSET
//
//   v  x y z [r g b]      positions; the optional colours are in [0,1]. Colours
//                         are kept only when EVERY vertex carries them.
//   vt u [v [w]]          texture coordinates (v is flipped into the Mesh's
//                         top-left convention; a missing v reads as 0)
//   vn x y z              accepted and ignored (normals are recomputed)
//   f  a b c ...          faces as `v`, `v/vt`, `v//vn` or `v/vt/vn` corners;
//                         indices are 1-based, or negative (relative to the
//                         elements defined so far). Polygons with more than three
//                         corners are fan-triangulated. Either every face carries
//                         texture indices or none does.
//   mtllib / usemtl       the first `map_Kd` of the referenced libraries names
//                         the texture; one texture per file is supported
//   o g s l p mg # and blank lines are ignored.
//
// REJECTED, with a ValueError naming the construct: free-form geometry (`curv`,
// `curv2`, `surf`, `cstype`, `deg`, `bmat`, `step`, `parm`, `trim`, `hole`,
// `scrv`, `sp`, `end`, `con`), faces mixing textured and untextured corners,
// out-of-range or zero indices, faces with fewer than three corners, malformed
// numbers, and a file that uses two different texture images.
//
// A file that cannot be opened raises ProjectIOError.

#include <string>

#include "model/mesh/mesh.hpp"

namespace alphashape {

/// What read_obj recovered.
struct ObjContents {
    Mesh mesh;
    /// Path of the diffuse texture the material library names, resolved against
    /// the OBJ's directory; empty when there is none or no library could be read.
    std::string texture_path;
};

/// Parse `path`. Throws ProjectIOError when the file cannot be read and
/// ValueError for content outside the supported subset (see above).
ObjContents read_obj(const std::string& path);

}  // namespace alphashape
