#pragma once

// Block models: a surface cut into a regular grid of independent meshes.
//
// A block model is what a large reconstruction is stored as when one mesh would
// be unwieldy. The grid lies in the chunk-local XY plane. Triangles that cross a
// grid line are cut on it, so the vertices of two neighbouring blocks that lie
// on their shared line are the same points bit for bit: the union of the blocks
// is a watertight partition of the source surface, with no cracks to heal.
//
// Storage. Each block is an ordinary model asset (so it renders, exports and
// persists like any other model) tagged with its grid index and the chunk's CRS
// in its metadata; the blocks of one build are collected in a model group and the
// grid layout is recorded as a manifest in the chunk metadata.

#include <cstdint>
#include <string>
#include <vector>

#include "model/mesh/mesh.hpp"

namespace alphashape {

class Chunk;

namespace meshing {

struct BlockGridOptions {
    /// Number of blocks along X / Y. 0 derives the count from `block_size`.
    int blocks_width = 0;
    int blocks_height = 0;
    /// Target block edge in chunk units, used for an axis whose count is 0.
    double block_size = 100.0;
    /// Each block also keeps geometry this far beyond its own cell. 0 = exact
    /// partition (neighbours meet on the grid line); positive values duplicate
    /// the band, so the blocks overlap and no longer pair edge for edge.
    double overlap = 0.0;
};

/// One non-empty cell of the grid.
struct MeshBlock {
    int grid_i = 0;  ///< column (X), from 0
    int grid_j = 0;  ///< row (Y), from 0
    double x0 = 0.0, y0 = 0.0, x1 = 0.0, y1 = 0.0;  ///< the cell's own extent
    Mesh mesh;
};

struct BlockSplit {
    int columns = 1;
    int rows = 1;
    /// Non-empty blocks in row-major order (row j, then column i).
    std::vector<MeshBlock> blocks;
};

/// Cut `mesh` into blocks. Throws ValueError on a negative count, a
/// non-positive block size/negative overlap, or a grid of more than 4096 cells
/// along an axis. An empty mesh yields no blocks. A 1x1 grid without overlap
/// returns the mesh itself as the only block.
BlockSplit split_mesh_into_blocks(const Mesh& mesh, const BlockGridOptions& options);

/// Relax the open (trim) boundary of `mesh`: each boundary vertex with two
/// boundary neighbours moves `softness` of the way toward their midpoint, for a
/// few sweeps, which smooths the stair-step edge a hard trim leaves. 0 leaves
/// the mesh bit-identical.
void soften_trim_boundary(Mesh& mesh, double softness);

/// Install a split as model assets of `chunk`: one asset per block plus a group
/// holding them, with the grid index, cell extent and CRS in each block's
/// metadata and a manifest in the chunk metadata. The first block becomes the
/// active model. Returns the new asset ids in block order.
std::vector<std::int32_t> install_block_model(Chunk& chunk, BlockSplit&& split,
                                              const std::string& label);

}  // namespace meshing
}  // namespace alphashape
