#pragma once

/// @file depth_mask.hpp
/// @brief Mask helpers for the dense stages (WP-15.3, M15 §4.4).
///
/// `exclusion_flags` turns a camera mask into the per-pixel exclusion flags the
/// PatchMatch search reads at its working resolution; `content_hash` identifies
/// a mask's bytes for the depth-map reuse fingerprint; `depth_mask_removal` is
/// the meshing hook: it drops, from a camera's per-voxel depth samples, the ones
/// whose voxel centre projects onto a masked pixel of that camera.

#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "base/algorithm/voxel_grid.hpp"
#include "common/core/mask.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::mask {

/// The mask as exclusion flags at a `width` x `height` working resolution:
/// width * height bytes, 1 = excluded (the pixel is not used, honouring
/// `Mask::invert`), 0 = used. A working pixel covers a box of mask pixels
/// (the mask need not be an exact multiple of the working size) and is
/// excluded when at least half of the covered mask pixels are. An empty or
/// invalid mask returns all zeros. ValueError for a non-positive size.
std::vector<std::uint8_t> exclusion_flags(const Mask& mask, int width, int height);

/// True when any flag is set.
bool any_excluded(const std::vector<std::uint8_t>& flags);

/// A 64-bit FNV-1a hash of the mask's bytes, size and polarity; 0 for an empty
/// mask. Never returns 0 for a non-empty one.
std::uint64_t content_hash(const Mask& mask);

/// The meshing hook (MASK-13). `samples` holds one depth-sample weight per voxel
/// of `spec` (spec.size() entries, x fastest) contributed by ONE camera; a voxel
/// whose centre projects, through `calibration` and the world-to-camera pose
/// (R, t), onto a pixel the mask excludes has its weight zeroed. A voxel that
/// is behind the camera or projects outside the image is left alone (an
/// out-of-bitmap point is never masked, as `Mask::uses_pixel`). The mask is
/// addressed at the calibration's resolution: its pixels are scaled when the
/// mask has another size. Returns how many samples were zeroed. ValueError when
/// `samples` has the wrong size.
std::size_t depth_mask_removal(const GridSpec& spec, const Calibration& calibration,
                               const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                               const Mask& mask, std::vector<float>& samples);

}  // namespace alphashape::mask
