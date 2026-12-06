#pragma once

// Point normals: a plane fit on each point's nearest neighbours, then an
// orientation pass so the normals point out of the surface rather than at random
// sides of it.
//
// The fit takes the eigenvector of the smallest eigenvalue of the neighbourhood
// covariance. The orientation follows Hoppe et al. 1992 ("Surface reconstruction
// from unorganized points"): neighbouring normals are made consistent by walking
// a minimum spanning tree over the k-nearest-neighbour graph, each tree edge
// weighted by 1 - |n_i . n_j| so flat, well-agreed regions are crossed first. A
// camera that saw a point is a stronger hint than the walk, so where a camera
// centre is known for a point's source camera the normal is flipped towards it.

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>

#include "model/mesh/point_cloud.hpp"

namespace alphashape::cloud {

struct NormalOptions {
    /// Neighbours (the point itself included) in each plane fit; at least 3.
    int neighbours = 12;
    /// Orient the normals; false leaves the sign of each fit arbitrary but deterministic.
    bool orient = true;
    /// Neighbours per point in the graph the orientation walk crosses.
    int orientation_neighbours = 24;
    /// Camera centres by camera id, in the cloud's frame. A point whose
    /// `source_camera` names a camera listed here is oriented towards that centre.
    std::unordered_map<std::int32_t, Eigen::Vector3d> camera_centres;
    /// When non-null, receives lambda0 / (lambda0 + lambda1 + lambda2) per point
    /// (0 = flat); 0 for degenerate neighbourhoods.
    std::vector<float>* curvature = nullptr;
};

/// Computes `cloud.normals` (replacing any existing ones). Points whose
/// neighbourhood is degenerate get +Z. Throws ValueError when `neighbours` < 3 or
/// `orientation_neighbours` < 1. Deterministic.
void calculate_normals(PointCloud& cloud, const NormalOptions& options);

/// Flips every normal whose dot product with (centre - point) is negative, so that
/// all of them face `centre`. Needs normals (else ValueError); returns the number flipped.
std::size_t align_normals_to(PointCloud& cloud, const Eigen::Vector3d& centre);

/// Negates every normal.
void invert_normals(PointCloud& cloud);

}  // namespace alphashape::cloud
