#pragma once

// GPU accumulation of the mosaic blend's per-tile pyramids.
//
// The mosaic blend (blend.cpp) fuses, for every tile that labels a cell, that
// tile's Laplacian pyramid weighted by the pyramid of its label mask. The
// pyramid construction and the weighted accumulation are the arithmetic that
// scales with tiles x cells, so they run on the gpu:: layer here; the colour
// extension, the coverage normalisation and the final collapse stay on the host
// (cheap, branchy, and the part that must agree with the host path exactly).
//
// Opt-in: blend() only reaches this code when its caller passes use_gpu.

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

#include "common/algorithm/ortho/blend.hpp"

namespace alphashape::ortho {

/// True when the device path can blend a `width` x `height` grid in `mode`: the
/// GPU layer is available and enabled, the mode is Mosaic (Average and Disabled
/// are cheap and stay on the host) and each side is in [1, 8192].
bool blend_gpu_supported(int width, int height, Blending mode);

/// Forces the device path to fail once, at the next accumulator construction.
/// Test hook: blend() absorbs the failure, counts it in gpu::failure_count()
/// and finishes on the host.
void blend_gpu_force_failure(bool value);

/// Accumulates the fused Laplacian levels of every added tile on the device.
/// Levels are padded-grid pyramid planes, `levels` + 1 of them, finest first.
class GpuMosaicAccumulator {
public:
    /// `pad_w` x `pad_h` is the padded finest plane; `levels` is the pyramid
    /// depth (0 to 8). Throws gpu::Error when the device or the sizes refuse.
    GpuMosaicAccumulator(int pad_w, int pad_h, int levels);
    ~GpuMosaicAccumulator();
    GpuMosaicAccumulator(const GpuMosaicAccumulator&) = delete;
    GpuMosaicAccumulator& operator=(const GpuMosaicAccumulator&) = delete;

    /// Adds one tile. `colour` are the three (already colour-extended) real
    /// planes and `mask` the tile's binary label mask, all `w` x `h`
    /// row-major; the real region is edge-replicated out to the padded size.
    void add_tile(const std::array<const float*, 3>& colour, const float* mask, int w, int h);

    /// Reads the accumulated levels back: result[k][c] is channel c of level k,
    /// row-major, of size ceil(pad_w / 2^k) x ceil(pad_h / 2^k).
    std::vector<std::array<std::vector<float>, 3>> download() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace alphashape::ortho
