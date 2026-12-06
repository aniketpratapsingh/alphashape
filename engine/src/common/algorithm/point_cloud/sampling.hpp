#pragma once

/// @file sampling.hpp
/// @brief Point spacing estimate and voxel-hash thinning of a point cloud.
///
/// The thinning keeps exactly one point per cubic cell of edge `spacing` (cells
/// are aligned to the origin: cell = floor(p / spacing) per axis). The survivor
/// of a cell is the point closest to the cell centre; ties go to the higher
/// confidence, then to the lower index, so the result never depends on hash
/// order. The survivor's confidence is raised to the largest confidence of its
/// cell. Kept points retain their original relative order.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "model/mesh/point_cloud.hpp"

namespace alphashape::cloud {

/// Median distance from a point to its 6th nearest neighbour: a robust estimate
/// of the typical point spacing. Fewer than 7 points use the farthest neighbour
/// available. Returns 0 for fewer than 2 points.
double estimate_spacing(const PointCloud& cloud);

/// Controls which points a thinning pass touches.
struct SampleSelection {
    /// When non-empty (one flag per point), only points with a nonzero flag are
    /// thinned; the rest are always kept unchanged.
    std::vector<std::uint8_t> thin;
    /// When non-empty (one flag per point), a point with a nonzero flag always
    /// beats an unflagged point of the same cell as the survivor.
    std::vector<std::uint8_t> prefer;
};

/// Indices (ascending) of the points that survive thinning at `spacing`, and the
/// per-survivor confidence (cell maximum; empty when the cloud has none).
/// Throws ValueError for a non-positive or non-finite spacing, a mismatched
/// selection, or coordinates too large for the cell grid.
struct SampleResult {
    std::vector<std::size_t> kept;
    std::vector<float> confidence;
};
SampleResult sample_indices(const PointCloud& cloud, double spacing,
                            const SampleSelection& selection = {});

/// A new cloud holding the points `indices` (ascending or not) with every
/// per-point attribute sliced alongside.
PointCloud subset(const PointCloud& cloud, const std::vector<std::size_t>& indices);

/// Thin `cloud` in place to one point per cell; returns the number kept.
std::size_t uniform_sample(PointCloud& cloud, double spacing,
                           const SampleSelection& selection = {});

}  // namespace alphashape::cloud
