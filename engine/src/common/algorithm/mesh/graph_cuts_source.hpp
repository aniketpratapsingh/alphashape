#pragma once

// Feeds graph-cuts meshing from a chunk: pairs an oriented point cloud with the
// cameras that can have seen each point.

#include "common/algorithm/mesh/graph_cuts.hpp"
#include "common/core/chunk.hpp"
#include "model/mesh/point_cloud.hpp"

namespace alphashape::meshing {

/// Builds the graph-cuts input for `cloud`. The normals are copied through (the
/// reconstruction rejects a cloud without them).
///
/// A camera is listed for a point when it is enabled, the point projects inside
/// its image in front of the lens, and the point's normal faces the camera
/// centre. Cameras that are disabled or have no usable sensor are ignored.
GraphCutsInput graph_cuts_input_from_cloud(const Chunk& chunk, const PointCloud& cloud);

}  // namespace alphashape::meshing
