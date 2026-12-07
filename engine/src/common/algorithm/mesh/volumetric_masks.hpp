#pragma once

// Volumetric masks for BuildModel (source_data "depth_maps").
//
// A pixel a camera's mask excludes carries no depth, which leaves a hole where
// a masked object stood rather than empty space. This stage turns the masks
// into free-space evidence instead: every voxel on a masked pixel's viewing ray
// is a candidate for carving, and a candidate becomes free space when
//   - at least `min_votes` views see it through a masked pixel, and
//   - no view that sees it through an unmasked pixel measured a surface at or
//     in front of it (so a wall that is merely hidden behind the masked object
//     in some views, but measured in others, survives).
// Carved voxels are set to a positive field value (free space) and marked as
// observed, so the extracted surface closes against the carved region.

#include <cstddef>
#include <functional>
#include <vector>

#include <Eigen/Core>

#include "common/algorithm/mesh/volume.hpp"
#include "common/core/chunk.hpp"
#include "common/core/mask.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::meshing {

/// One camera's contribution: its depth map (for the support test), the
/// calibration scaled to the depth-map resolution, its world-to-camera pose and
/// its mask (nullptr or an empty mask = nothing masked in this view).
struct MaskedView {
    const DepthMap* map = nullptr;
    Calibration calibration;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    const Mask* mask = nullptr;
};

struct VolumetricMaskOptions {
    /// Growth of every mask, in depth-map pixels (square structuring element).
    int dilation = 0;
    /// Masked rays that must pass through a voxel before it is carved.
    int min_votes = 2;
    /// A voxel whose distance is at least (measured depth - this many voxels)
    /// is on or behind the measured surface and is never carved.
    double support_voxels = 1.5;
};

struct VolumetricMaskResult {
    std::size_t carved = 0;           ///< voxels turned into free space
    std::size_t kept_by_support = 0;  ///< enough votes, but a measured surface kept the voxel
};

/// Carve `volume` in place. `progress` (optional) receives fractions in [0, 1],
/// ending with 1. ValueError for a non-positive `min_votes` or negative
/// `dilation`.
VolumetricMaskResult carve_masked_volume(VolumeResult& volume,
                                         const std::vector<MaskedView>& views,
                                         const VolumetricMaskOptions& options,
                                         const std::function<void(double)>& progress = {});

}  // namespace alphashape::meshing
