#pragma once

// The per-ray sampling shared by every depth-histogram integrator.
//
// A depth sample places the voxels along its viewing ray, from a free-space
// band in front of the measured surface to one truncation distance behind it,
// into the bins of a per-voxel histogram of clamped signed distance. The
// in-memory TV-L1 fusion and the brick-based out-of-core accumulation both
// call this one routine, so the two produce the same bin for the same ray.

#include <vector>

#include <Eigen/Core>

#include "base/algorithm/voxel_grid.hpp"

namespace alphashape::meshing::detail {

/// Bin centre k of `bins` uniformly covering [-1, 1].
double histogram_bin_centre(int k, int bins);

/// The bin a clamped signed distance f in [-1, 1] falls into.
int histogram_bin_of(double f, int bins);

/// One voxel visited by a ray.
struct HistogramRaySample {
    int x = 0;
    int y = 0;
    int z = 0;
    int bin = 0;
    /// +1 when the unclamped signed distance lies beyond +1 truncation (free
    /// space in front of the surface), -1 when below -1 (behind it), else 0.
    int side = 0;
};

/// Walk the ray `camera_centre + t * direction` for t in [depth - band,
/// depth + truncation] at spacing `step`, and replace `out` with one sample per
/// distinct consecutive voxel inside `grid`. `direction` is the unit bearing the
/// depth is measured along; `truncation` is eta in world units and `bins` the histogram size.
void histogram_ray_samples(const GridSpec& grid, const Eigen::Vector3d& camera_centre,
                           const Eigen::Vector3d& direction, double depth, double band,
                           double truncation, double step, int bins,
                           std::vector<HistogramRaySample>& out);

}  // namespace alphashape::meshing::detail
