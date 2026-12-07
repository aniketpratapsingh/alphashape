#pragma once

// Incremental 3-D Delaunay tetrahedralisation (Bowyer-Watson).
//
// Approach. The points are inserted one at a time in Morton (Z-curve) order, so
// consecutive points are close and the point-location walk starts next to its
// target. Each insertion
//   1. locates a tetrahedron containing the point with a visibility walk (a
//      linear scan is the fallback if the walk ever cycles),
//   2. grows the cavity -- the connected set of tetrahedra whose circumsphere
//      strictly contains the point -- by flood fill over face neighbours,
//   3. checks that the cavity is star-shaped from the point (every boundary
//      face must see the point strictly on the cavity side) and absorbs the
//      neighbour behind any face that fails, which handles points that are
//      cospherical or coplanar with cavity faces, and
//   4. replaces the cavity by the cone of its boundary faces over the point.
// Every orientation and in-sphere decision uses the exact predicates of
// predicates.hpp, so the combinatorics never depend on rounding. A point that
// coincides with an existing vertex, or whose cavity cannot be made star-shaped
// (which the exact predicates make practically unreachable), is skipped and
// reported in `inserted`.
//
// There is no "infinite vertex": the input is enclosed in a large super
// tetrahedron (vertices appended after the input points). Cells touching a
// super vertex are kept in the output so every location of interest (camera
// centres, which the caller includes in `bounds`) lies in some cell; they mark
// the unbounded outside. As a consequence the convex-hull region is only
// approximately Delaunay, which the surface reconstruction does not mind.
//
// References: A. Bowyer, "Computing Dirichlet tessellations", Comput. J. 24(2),
// 1981; D. F. Watson, same issue; J. R. Shewchuk, "Delaunay refinement
// algorithms for triangular mesh generation" (2002) for the walk and cavity
// checks.

#include <cstddef>
#include <vector>

#include <Eigen/Core>

namespace alphashape {

struct Delaunay3d {
    struct Tet {
        /// Vertex indices; orient3d(v0, v1, v2, v3) > 0 for every tet.
        int v[4];
        /// n[i] is the tet across the face opposite v[i]; -1 on the super
        /// tetrahedron's boundary.
        int n[4];
    };

    /// The input points (indices 0 .. count-1) followed by the 4 super vertices.
    std::vector<Eigen::Vector3d> vertices;
    std::size_t point_count = 0;
    std::vector<Tet> tets;
    /// One flag per input point: 1 when it became a vertex of the triangulation.
    std::vector<char> inserted;

    bool is_super(int vertex) const { return static_cast<std::size_t>(vertex) >= point_count; }

    /// Index of a tetrahedron containing `p` (on a face or edge counts), or -1
    /// when `p` lies outside the super tetrahedron. `hint` is a tet index to
    /// start the walk from (any value, including -1, is accepted).
    int locate(const Eigen::Vector3d& p, int hint) const;
};

/// Triangulates `points`. `bounds_min` / `bounds_max` must enclose every point
/// and every location later passed to locate() (the caller adds its camera
/// centres); the super tetrahedron is sized from them. Deterministic.
Delaunay3d delaunay3d(const std::vector<Eigen::Vector3d>& points,
                      const Eigen::Vector3d& bounds_min, const Eigen::Vector3d& bounds_max);

/// The vertices (x, y, z) of face `k` of `tet` (the face opposite v[k]),
/// ordered so that (x, y, z, v[k]) is positively oriented: the face's normal
/// (y - x) x (z - x) points away from v[k].
void delaunay3d_face(const Delaunay3d::Tet& tet, int k, int out[3]);

}  // namespace alphashape
