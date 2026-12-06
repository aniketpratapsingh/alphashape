#pragma once

// GPU M-LDB descriptor extraction.
//
// Runs compute_mldb's work on the gpu:: layer: one 32-lane workgroup per
// keypoint samples the rotated patch from the keypoint's Gaussian level and
// emits the 63 descriptor bytes. It reads a ScaleSpace, so it works with a
// scale space built on the host or on the device. See mldb_gpu.cpp for the
// scheme and the bit-exactness argument.

#include <vector>

#include "common/algorithm/feature/dog_detector.hpp"
#include "common/algorithm/feature/mldb_descriptor.hpp"

namespace alphashape {

/// True when the device path can describe these detections: the layer is
/// available and enabled, params.samples is the 24 the kernel is built for,
/// there is at least one detection (and at most 1 000 000), every detection
/// names an existing, non-empty level of at most 16384 pixels per side and 24
/// megapixels, and the patch radius is finite.
bool mldb_gpu_supported(const ScaleSpace& space, const std::vector<Detection>& detections,
                        const MldbParams& params = {});

/// Describes every detection on the device. Throws gpu::Error on a device
/// failure; compute_mldb wraps this in gpu::with_fallback when
/// MldbParams::use_gpu is set. The caller checks mldb_gpu_supported().
std::vector<Descriptor> describe_device(const ScaleSpace& space,
                                        const std::vector<Detection>& detections,
                                        const MldbParams& params = {});

/// Forces the device path to fail once, at the next call. Test hook: the failure
/// is absorbed by the fallback and counted by gpu::failure_count().
void mldb_gpu_force_failure(bool value);

std::vector<std::uint32_t> mldb_gpu_debug_words();

}  // namespace alphashape
