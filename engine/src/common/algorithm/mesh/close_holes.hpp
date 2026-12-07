#pragma once

/// @file close_holes.hpp
/// @brief Fill the boundary loops of a triangle mesh with new triangles.
///
/// Boundary loops are found by walking edges used by exactly one face. A loop
/// of at most `max_hole_size` edges is triangulated by dynamic programming over
/// the polygon (the minimum total area triangulation, in the spirit of Liepa,
/// "Filling Holes in Meshes", SGP 2003); chords that would duplicate an
/// existing mesh edge are forbidden so the result stays manifold. A loop too
/// long for the exact search (more than kCloseHolesExactLimit edges) or one for
/// which no valid triangulation exists is capped with a fan around a new
/// centroid vertex instead.
///
/// New faces are wound opposite to the boundary edges they attach to, so the
/// patch is consistently oriented with the surrounding surface. Loops that
/// touch the same vertex twice (pinched) are left open. On a textured mesh each
/// new face corner takes the texture coordinate its vertex has in the adjacent
/// original boundary face (a centroid vertex gets the mean of its boundary
/// corners, appended to `uvs`), so the texture is roughly continued across the
/// patch; original uv_faces entries are untouched.

#include <cstddef>
#include <vector>

#include "model/mesh/mesh.hpp"

namespace alphashape {

/// Longest loop (in edges) that gets the exact minimum-area triangulation.
constexpr std::size_t kCloseHolesExactLimit = 200;

/// One boundary loop as vertex indices in the walking direction of the
/// boundary half-edges (the direction the surrounding faces traverse them).
using HoleLoop = std::vector<int>;

/// All boundary loops of `mesh`, in a deterministic order. Loops that touch a
/// vertex twice are omitted.
std::vector<HoleLoop> find_hole_loops(const Mesh& mesh);

/// Close every loop with at most `max_hole_size` edges (loops of fewer than 3
/// edges and the three-edge rim of a lone triangle are skipped). When
/// `vertex_filter` is given (one flag per vertex), only loops whose vertices
/// are all flagged are considered. Returns the number of loops closed;
/// `faces_added`, when given, receives the number of new faces.
std::size_t close_holes(Mesh& mesh, std::size_t max_hole_size,
                        const std::vector<char>* vertex_filter = nullptr,
                        std::size_t* faces_added = nullptr);

}  // namespace alphashape
