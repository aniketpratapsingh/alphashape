#pragma once

/// @file metrics.hpp
/// @brief Size and shape figures of a triangle mesh: surface area, enclosed
/// volume and a statistics summary.
///
/// Faces are wound counter-clockwise seen from outside (see mesh.hpp), so the
/// divergence-theorem volume of a closed, outward-wound mesh is positive and a
/// mesh wound inward reports a negative one. A face that names a vertex index
/// outside the mesh is ignored by every function here.

#include <cstddef>

#include "model/mesh/mesh.hpp"

namespace alphashape {

/// Sum of the triangle areas.
double mesh_surface_area(const Mesh& mesh);

/// Signed enclosed volume by the divergence theorem: the sum over faces of the
/// signed volume of the tetrahedron the face spans with a reference point. For a
/// closed mesh the reference point cancels and the result is exact. For an open
/// mesh the volume is not defined; the reference point is then the mean vertex
/// position (a fixed, translation-invariant choice) so the value is still stable
/// and keeps its sign convention. Accumulated in double precision around that
/// reference to avoid cancellation on meshes far from the origin.
double mesh_signed_volume(const Mesh& mesh);

/// `mesh_signed_volume`, or its absolute value when `open_surface` is true (for
/// a mesh whose winding is unknown or that is not closed).
double mesh_volume(const Mesh& mesh, bool open_surface = false);

struct MeshStatistics {
    std::size_t vertex_count = 0;
    std::size_t face_count = 0;
    /// Distinct edges (each unordered vertex pair used by a face, once).
    std::size_t edge_count = 0;
    double area = 0.0;
    /// Signed volume; see mesh_signed_volume. Meaningful when `is_closed`.
    double volume = 0.0;
    /// No boundary edge and no edge shared by more than two faces.
    bool is_closed = false;
    std::size_t boundary_edges = 0;
    std::size_t nonmanifold_edges = 0;
    /// V - E + F over the vertices some face references.
    long euler_characteristic = 0;
    /// Connected components under shared-edge face adjacency.
    std::size_t components = 0;
    /// Edge length extremes and mean over the distinct edges; 0 for no edges.
    double min_edge_length = 0.0;
    double max_edge_length = 0.0;
    double mean_edge_length = 0.0;
};

/// All the figures above in one call. An empty mesh yields all zeros with
/// `is_closed` false.
MeshStatistics compute_mesh_statistics(const Mesh& mesh);

}  // namespace alphashape
