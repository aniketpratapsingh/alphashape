#pragma once

// Marching cubes on a block-sparse view of a scalar field.
//
// The field is only ever read through a sampler, in blocks of cubes. A block
// whose corner samples all fall on one side of the iso level is dropped after
// one pass over its (block + 1)^3 corners, so only blocks that actually cross
// the surface allocate any geometry, and the working set is one block of
// samples plus the shared-vertex table of the surface itself.
//
// A cube is `2^level` voxels wide: level 0 is the finest grid, each further
// level halves the resolution per axis. Every cube of a run has the same size,
// so the extraction is crack-free by construction: a vertex is created once per
// grid edge (an edge hash keyed by the edge's lower corner and axis) and shared
// by every cube, in every block, that touches that edge.
//
// The case table follows Lorensen & Cline (1987): the 256 sign configurations
// of a cube's corners, each cut into loops of edge crossings. It is derived at
// start-up instead of tabulated. Ambiguous faces (two diagonal positive
// corners) are resolved by a rule that depends on the four corners of that face
// alone, so the two cubes sharing a face always agree and the surface cannot
// tear. Loops of three or four crossings become triangles; longer loops are
// closed with a centre vertex, which never places a chord on a cube face.
//
// Sign convention as marching_tetrahedra.hpp: a corner is "outside" when its
// value is >= iso, and faces are wound so their normals point toward increasing
// field value.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "base/algorithm/voxel_grid.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape::meshing {

/// Field value at voxel (x, y, z) of the finest grid.
using FieldSampler = std::function<float(int, int, int)>;
/// Whether voxel (x, y, z) counts as supported; a cube is polygonised only when
/// all eight of its corners are. An empty function means "everything".
using MaskSampler = std::function<bool(int, int, int)>;

struct AdaptiveCubesOptions {
    float iso = 0.0F;
    /// 0 = finest; a cube spans 2^level voxels. Must be in [0, 12].
    int level = 0;
    /// Cubes per block edge (ooc_block_voxels, 64 by default).
    int block_cubes = 64;
};

struct AdaptiveCubesStats {
    std::size_t blocks_total = 0;
    std::size_t blocks_visited = 0;  ///< blocks that held at least one crossing cube
    std::size_t cubes_visited = 0;
    /// Largest sample buffer held at once, in bytes (the block working set).
    std::size_t peak_block_bytes = 0;
};

/// Extract the iso surface of the field sampled over `grid`. Throws ValueError
/// for a bad level / block size or a grid with fewer than 2 voxels on an axis
/// after coarsening.
Mesh adaptive_cubes_extract(const GridSpec& grid, const FieldSampler& field,
                            const MaskSampler& mask, const AdaptiveCubesOptions& options,
                            AdaptiveCubesStats* stats = nullptr);

/// Convenience overload over a dense grid and an optional per-voxel mask.
Mesh adaptive_cubes_extract(const VoxelGrid<float>& field,
                            const std::vector<std::uint8_t>* mask,
                            const AdaptiveCubesOptions& options,
                            AdaptiveCubesStats* stats = nullptr);

}  // namespace alphashape::meshing
