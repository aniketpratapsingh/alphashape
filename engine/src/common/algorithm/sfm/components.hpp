#pragma once

// components.hpp -- recording camera components on a chunk.
//
// A hierarchical alignment (structure_builder.hpp, build_hierarchical) can end
// with several camera sets it solved but could not tie together. They are kept
// as `Component` records on the chunk (common/core/groups.hpp) instead of being
// discarded.

#include <cstdint>
#include <vector>

#include "common/core/chunk.hpp"

namespace alphashape::sfm {

/// Replace `chunk.components()` with one record per camera set. Set 0 is the
/// component whose poses were written to the chunk (`placed`); the rest are not
/// placed. Ids are drawn from the chunk's id counter; labels are "Component N"
/// (1-based). Every camera id list must be ascending.
void store_components(Chunk& chunk, const std::vector<std::vector<std::int32_t>>& camera_sets);

}  // namespace alphashape::sfm
