#pragma once

// GPU texture bake (Vulkan compute): the per-texel colour pass, the in-chart
// hole fill and the gutter dilation of bake_texture() on the device.
//
// The device path is opt-in. It stays off unless bake_gpu_set_enabled(true) was
// called or the process started with ALPHASHAPE_BAKE_GPU=1, because it samples
// in single precision and so does not reproduce the CPU page bit for bit (it
// agrees to within a couple of grey levels; see test_bake.cpp, BakeGpu.*). The
// CPU bake remains the reference and the fallback: any unsupported input or
// device failure returns false and the caller runs the CPU path.
//
// Division of labour. The serial, cheap steps stay on the CPU and are shared
// with the CPU bake: texel -> face rasterisation, the colour-gain solve and
// view selection. The device receives the resulting per-texel face and
// barycentrics plus the photographs and cameras, and returns the finished page.
// Photographs travel as flat buffers (one uint per pixel), so no image or
// sampler binding is needed and a tiled or multi-page caller can reuse the
// kernel by passing it one page's texel map at a time.

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/algorithm/texture/bake.hpp"
#include "common/algorithm/texture/face_views.hpp"
#include "image/image.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape::texturing {

/// Most views one call accepts.
inline constexpr std::size_t kBakeGpuMaxViews = 16;
/// Largest page edge, in texels, the device path accepts.
inline constexpr int kBakeGpuMaxPage = 8192;
/// Cap on the photograph bytes held on the device (4 bytes per pixel, all views).
inline constexpr std::uint64_t kBakeGpuMaxImageBytes = 384ULL << 20;
/// Cap on the hole-fill sweeps; a page that still has fillable holes after this
/// many sweeps is handed back to the CPU.
inline constexpr int kBakeGpuMaxFillSweeps = 256;

/// Opt-in switch. Defaults to off unless ALPHASHAPE_BAKE_GPU=1. Returns the
/// previous value.
bool bake_gpu_set_enabled(bool enabled);
bool bake_gpu_enabled();

/// True when the device path can serve this bake: the switch is on, the GPU
/// layer is available and enabled, the page is at most kBakeGpuMaxPage, there
/// are 1..kBakeGpuMaxViews views whose images are 1- or 3-channel and fit
/// kBakeGpuMaxImageBytes together.
bool bake_gpu_supported(const std::vector<TexView>& views, int page_size);

/// Colours the page on the device. `texel_face` holds, per texel (row-major,
/// page_size^2 entries), the covering face or -1; `texel_bary` holds three
/// barycentric weights per texel; `gains` one RGB gain per view (all 1 when
/// colour correction is off). Writes the finished page into `out` and returns
/// true. Returns false -- leaving `out` unspecified -- when the device path was
/// not used (unsupported input, switch off, layer unavailable) or failed (the
/// failure is counted by gpu::failure_count()); the caller then bakes on the CPU.
bool bake_texture_device(const Mesh& mesh, const std::vector<TexView>& views,
                         const FaceViews& face_views, const std::vector<std::int32_t>& texel_face,
                         const std::vector<float>& texel_bary,
                         const std::vector<std::array<double, 3>>& gains, int page_size,
                         const BakeOptions& options, Image& out);

/// Test hook: the next device bake fails once, is absorbed by the fallback and
/// counted by gpu::failure_count().
void bake_gpu_force_failure(bool value);

/// Device bakes completed since process start (test hook).
std::uint64_t bake_gpu_run_count();

}  // namespace alphashape::texturing
