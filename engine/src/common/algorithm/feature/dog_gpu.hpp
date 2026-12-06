#pragma once

// GPU Gaussian pyramid and difference-of-Gaussians levels.
//
// Same inputs and outputs as the host scale-space build in dog_detector.cpp,
// executed on the gpu:: layer. Only the blur and the level differences move to
// the device; extremum search, subpixel refinement and orientation stay on the
// host (cheap and branchy). See dog_gpu.cpp for the scheme.

#include <mutex>

#include "common/algorithm/feature/dog_detector.hpp"
#include "image/image.hpp"

namespace alphashape {

/// True when the device path can build this image's scale space: the layer is
/// available and enabled, the image is non-empty and at most 24 megapixels
/// (each side at most 16384), the octave count is at most 8 and the level
/// count (scales_per_octave + 3) is at most 6.
bool dog_gpu_supported(int width, int height, const DogParams& params);

/// Builds the scale space on the device. Throws gpu::Error on a device failure;
/// DogDetector::build_scale_space wraps this in gpu::with_fallback, so call that
/// unless the failure itself is wanted. The caller checks dog_gpu_supported().
ScaleSpace build_scale_space_device(const FloatImage& luminance, const DogParams& params);

/// Forces the device path to fail once, at the next build. Test hook: the
/// failure is absorbed by the fallback and counted by gpu::failure_count().
void dog_gpu_force_failure(bool value);

/// The lock every device submission of the feature pipeline (scale space and
/// descriptors) holds: one device job at a time across detection threads.
std::mutex& feature_device_mutex();

}  // namespace alphashape
