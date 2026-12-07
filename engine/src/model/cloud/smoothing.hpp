#pragma once

// Point-cloud smoothing: a bilateral move of every point along its own surface
// normal toward the weighted mean offset of its neighbours.
//
// Each point p gets a local plane normal n (smallest-eigenvalue direction of its
// k-neighbourhood covariance) and then moves by
//
//     strength * sum_i w_i (n . (q_i - p)) n / sum_i w_i
//
// over p itself and its neighbours q_i, with the weight w_i = w_spatial * w_range:
//   - w_spatial = exp(-d^2 / (2 s^2)), s the distance to the k-th neighbour;
//   - w_range   = exp(-h^2 / (2 r^2)), h = n . (q_i - p) the offset off the plane.
// The range term is what keeps creases and steps: a neighbour lying well off the
// local plane (relative to the cloud's own noise, estimated robustly as the median
// plane-fit residual) contributes next to nothing. Moving along the normal only
// keeps smoothing from sliding points around within the surface. All moves are
// computed from the input positions (Jacobi style), so the result does not depend
// on the point order or on the thread count.

#include <cstddef>

#include "model/mesh/point_cloud.hpp"

namespace alphashape::cloud {

struct SmoothOptions {
    /// Fraction of the way to the weighted neighbour mean each point moves, 0..1.
    double strength = 0.5;
    /// Neighbours per point (the point itself is added), at least 3.
    int neighbours = 8;
};

/// Smooths `cloud.points` in place; other attributes are untouched. Returns the
/// number of points that moved. Throws ValueError for a strength outside 0..1 or
/// fewer than 3 neighbours. A cloud of fewer than 4 points is returned unchanged.
std::size_t smooth_points(PointCloud& cloud, const SmoothOptions& options);

}  // namespace alphashape::cloud
