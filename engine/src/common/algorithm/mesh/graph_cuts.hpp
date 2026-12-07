#pragma once

// Graph-cuts surface reconstruction from oriented, camera-annotated points.
//
// The points are tetrahedralised (3-D Delaunay, base/algorithm/delaunay3d.hpp)
// and every tetrahedron is labelled inside or outside by a minimum s-t cut. The
// energy follows
//   P. Labatut, J.-P. Pons, R. Keriven, "Efficient multi-view reconstruction of
//   large-scale scenes using interest points, Delaunay triangulation and graph
//   cuts", ICCV 2007,
// with the weak-support idea of
//   M. Jancosek, T. Pajdla, "Multi-view reconstruction preserving weakly-supported
//   surfaces", CVPR 2011.
//
// Visibility term. Each point carries the cameras that saw it. The ray from a
// camera to the point passes through free space, so the facets it crosses
// cannot be part of the surface: crossing a facet adds a penalty to the edge
// between the two tetrahedra, weighted by 1 - exp(-d^2 / 2 sigma^2) with d the
// distance from the crossing to the point (the facets right around the point
// are almost free, which pins the surface to the samples). The tetrahedron that
// holds the camera is outside (a link to the sink) and the first tetrahedron
// behind the point along the ray is inside (a link to the source).
//
// Weak support. Tetrahedra that no ray ever traversed carry no free-space
// evidence; a small inside prior keeps surfaces that are supported by few rays
// from being carved away by the regularisation.
//
// Smoothness. Every facet costs a constant, which penalises the surface area.
//
// Cells touching the enclosing super tetrahedron are outside. The result is the
// set of facets between inside and outside cells, wound counter-clockwise seen
// from outside.

#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "model/mesh/mesh.hpp"

namespace alphashape::meshing {

struct GraphCutsInput {
    /// Sample positions (chunk-local).
    std::vector<Eigen::Vector3d> points;
    /// One outward unit normal per point. Required: a point may only be seen by
    /// cameras on the side its normal faces, so an unoriented cloud is an error.
    std::vector<Eigen::Vector3f> normals;
    /// Camera centres.
    std::vector<Eigen::Vector3d> camera_centres;
    /// CSR list of the cameras that observed each point: the cameras of point i
    /// are camera_indices[camera_offsets[i] .. camera_offsets[i + 1]), indices
    /// into camera_centres. camera_offsets has points.size() + 1 entries.
    std::vector<std::size_t> camera_offsets;
    std::vector<std::int32_t> camera_indices;
};

struct GraphCutsOptions {
    /// More points than this are subsampled uniformly (every k-th point).
    std::size_t max_points = 2000000;
    /// Weight of one free-space ray.
    double visibility_weight = 1.0;
    /// Constant cost of every facet, in units of one ray.
    double smoothness = 0.05;
    /// Inside prior of never-traversed cells, in units of one ray.
    double weak_support = 0.05;
    /// Free-space decay length in units of the mean point spacing.
    double sigma_factor = 1.0;
    /// Rays traced per point; further cameras are skipped evenly.
    int max_rays_per_point = 8;
};

struct GraphCutsResult {
    Mesh mesh;
    /// Points actually triangulated (after subsampling and duplicate removal).
    std::size_t points_used = 0;
    /// Input points per used point when subsampled (1 when not).
    double subsample_factor = 1.0;
    std::size_t cell_count = 0;
    std::size_t inside_cells = 0;
    std::size_t rays_traced = 0;
};

/// Reconstructs the surface. Throws ValueError for fewer than 4 points,
/// missing normals / cameras or inconsistent array sizes, and when the energy
/// leaves no inside cell.
GraphCutsResult graph_cuts_mesh(const GraphCutsInput& input, const GraphCutsOptions& options);

}  // namespace alphashape::meshing
