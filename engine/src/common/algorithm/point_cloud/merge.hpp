#pragma once

/// @file merge.hpp
/// @brief Merging and splitting point clouds and meshes (pure geometry, no document).
///
/// Merging. `merge_clouds` combines several clouds by voxel occupancy:
///   * Union      keeps every point of every input (concatenation). With a voxel size
///                above 0 the result is then thinned to one point per voxel.
///   * Intersect  keeps the points of every input that fall in a voxel occupied by all
///                of the inputs.
///   * Difference keeps the points of the first input whose voxel holds no point of any
///                other input.
/// Voxels are cubic cells of edge `voxel_size`, aligned to the origin (cell =
/// floor(p / size) per axis). For Intersect and Difference a voxel size of 0 means "the
/// coarser spacing": the largest per-cloud spacing estimate (sampling.hpp), so two clouds
/// of different density are compared at the scale of the sparser one.
///
/// Attributes. Per-point attributes follow the points. Normals, colours and confidence
/// are kept only when every non-empty input carries them (a partly missing attribute
/// would be invented data); classes (missing = Unclassified), selection flags (missing =
/// not selected) and source cameras (missing = -1) are kept when any input carries them.
/// Source camera ids are rewritten through each input's optional camera map; an id the
/// map does not contain becomes -1.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/core/types.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/point_cloud.hpp"

namespace alphashape::cloud {

enum class MergeMode { Union, Intersect, Difference };

/// Parse "union" / "intersect" / "difference" (case-insensitive); nullopt otherwise.
std::optional<MergeMode> parse_merge_mode(const std::string& text);

/// Old camera id -> new camera id.
using CameraMap = std::unordered_map<std::int32_t, std::int32_t>;

struct MergeInput {
    const PointCloud* cloud = nullptr;
    /// Rewrite of this input's `source_camera` ids; null keeps them unchanged.
    const CameraMap* camera_map = nullptr;
};

/// The coarser spacing of the inputs: the largest spacing estimate over the inputs that
/// have one. 0 when no input has at least two points.
double coarser_spacing(const std::vector<MergeInput>& inputs);

/// Merge `inputs` (at least one, none null). Throws ValueError for a negative or
/// non-finite voxel size, an Intersect/Difference with fewer than two inputs, a voxel
/// size of 0 that cannot be estimated, or coordinates too large for the voxel grid.
PointCloud merge_clouds(const std::vector<MergeInput>& inputs, MergeMode mode,
                        double voxel_size);

/// Concatenate meshes (vertices and faces re-indexed). Vertex colours and confidence
/// are kept when every non-empty input has them; texture coordinates are dropped (the
/// pages belong to the inputs, not to the merge). Empty meshes are skipped.
Mesh merge_meshes(const std::vector<const Mesh*>& meshes);

/// One cell of a block split.
struct CloudBlock {
    int ix = 0;
    int iy = 0;
    PointCloud cloud;
};

/// Split by a `blocks_x` x `blocks_y` grid over the xy bounding box of the points. Every
/// point lands in exactly one block; empty blocks are omitted. Blocks come in row-major
/// order (iy outer). Throws ValueError for an empty cloud or a non-positive block count.
std::vector<CloudBlock> split_blocks(const PointCloud& cloud, int blocks_x, int blocks_y);

struct RegionSplit {
    PointCloud inside;
    PointCloud outside;
};

/// Split by an oriented box: a point is inside when its offset from the region centre,
/// expressed in the region's axes, is within half the size on every axis (boundary
/// inclusive).
RegionSplit split_by_region(const PointCloud& cloud, const Region& region);

}  // namespace alphashape::cloud
