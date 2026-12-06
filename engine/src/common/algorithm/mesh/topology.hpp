#pragma once

/// @file topology.hpp
/// @brief Mesh repair helpers: topology fixing, component removal and face quality.

#include <cstddef>
#include <vector>

#include "model/mesh/mesh.hpp"

namespace alphashape {

/// Options for fix_topology.
struct FixTopologyOptions {
    /// Vertices closer than this are welded. Negative means 1e-6 of the
    /// bounding-box diagonal.
    double weld_tolerance = -1.0;
    /// After splitting non-manifold edges, close the cracks the split opened
    /// (loops made only of split vertices, up to `fill_max_hole_size` edges).
    bool fix_and_fill = true;
    std::size_t fill_max_hole_size = 100;
};

/// What fix_topology changed.
struct FixTopologyReport {
    std::size_t welded_vertices = 0;
    std::size_t removed_faces = 0;       ///< degenerate and duplicate faces
    std::size_t split_vertices = 0;      ///< vertices cloned to separate sheets
    std::size_t flipped_faces = 0;
    std::size_t filled_holes = 0;
    std::size_t filled_faces = 0;        ///< faces added by the fill
};

/// Weld vertices, drop degenerate and duplicate faces, split non-manifold
/// edges into manifold sheets (vertices shared by sheets are cloned), orient
/// every sheet consistently (closed sheets point outward by signed volume) and
/// optionally fill the cracks the split opened (new faces get approximate texture
/// coordinates, see close_holes). Removed faces take their uv_faces entries
/// with them.
FixTopologyReport fix_topology(Mesh& mesh, const FixTopologyOptions& options);

/// Keep only the faces with `keep[f] != 0`, then drop unreferenced vertices.
/// uv_faces stays in lockstep. Returns the number of faces removed.
std::size_t keep_faces(Mesh& mesh, const std::vector<char>& keep);

/// Remove connected components (shared-edge adjacency) with fewer than
/// `min_faces` faces. Returns the number of components removed.
std::size_t remove_components_below(Mesh& mesh, std::size_t min_faces);

/// Triangle quality in [0, 1]: 4 * area / (sqrt(3) * mean squared edge length).
/// 1 for an equilateral triangle, 0 for a degenerate one.
double face_quality(const Mesh& mesh, std::size_t face);

}  // namespace alphashape
