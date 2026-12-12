#pragma once

// Depth-histogram accumulation into an OutOfCoreVolume.
//
// The same per-voxel histogram the in-memory TV-L1 fusion builds (same ray
// march, same binning, see histogram_ray.hpp), scattered into bricks instead of
// a whole-lattice array. Per voxel the volume holds eight bin counts, then the
// number of samples whose unclamped signed distance exceeded +1 truncation
// (free space in front of the surface) and the number below -1 (behind it).
//
// Activity. A first pass over the depth maps marks every brick that receives a
// sample and counts them. A brick is kept only when another brick within its
// 3x3x3 neighbourhood also received samples (an isolated brick is a stray
// measurement), unless the lattice is a single brick. The active set is that
// kept set dilated by one brick in every direction. The second pass scatters
// samples into active bricks only; samples that fall in an inactive brick are
// dropped.
//
// Memory. One camera's map is held at a time (read through the reader), rays
// are processed in row bands whose samples are sorted by brick before being
// applied, so the brick cache is touched brick by brick, never per sample.
// Counts are integers, so the result does not depend on thread scheduling.

#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "common/algorithm/mesh/out_of_core_volume.hpp"
#include "common/algorithm/stereo/depth_map_reader.hpp"
#include "common/tasks/task.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::meshing {

/// One camera whose depth map is integrated.
struct BrickCamera {
    std::int32_t camera_id = -1;
    /// Intrinsics at the depth-map resolution.
    Calibration calibration;
    /// world -> camera rotation and translation.
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
};

struct BrickHistogramOptions {
    /// The truncation distance eta, in voxels.
    double truncation_voxels = 3.0;
    /// Free-space band in front of the surface, in units of eta.
    double front_band = 3.0;
    /// Subsampling stride over each depth map's pixels.
    int pixel_step = 1;
    /// Upper bound on the samples buffered before they are applied to bricks.
    std::size_t band_samples = std::size_t{4} * 1024U * 1024U;
};

struct BrickHistogramResult {
    std::size_t occupied_bricks = 0;  ///< bricks that received a sample in the first pass
    std::size_t active_bricks = 0;    ///< bricks kept after the neighbourhood rule and dilation
    std::uint64_t samples = 0;        ///< samples applied to active bricks
};

/// Accumulate the histograms of every camera into level 0 of `volume`, which
/// must be a Histogram volume without active bricks. Cameras are processed in
/// camera-id order. Throws ValueError for a wrong layout, a map that does not
/// match its calibration, or an unknown camera; CancelledError when `progress`
/// requests a stop.
BrickHistogramResult accumulate_brick_histograms(OutOfCoreVolume& volume,
                                                 const DepthMapReader& reader,
                                                 const std::vector<BrickCamera>& cameras,
                                                 const BrickHistogramOptions& options,
                                                 const Progress& progress = {});

}  // namespace alphashape::meshing
