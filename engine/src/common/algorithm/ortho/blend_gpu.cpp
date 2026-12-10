#include "common/algorithm/ortho/blend_gpu.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "gpu/gpu.hpp"

// Per tile, one submission builds on the device:
//   level 0   the upload, then a blur of the weight component only, which is
//             the host's weight_pyramid() softening of the binary mask;
//   level k+1 blur (two passes) of level k, then decimate by two;
//   every k   acc_k.rgb += (G_k - expand(G_{k+1})) * weight_k.
// Colour (xyz) and weight (w) travel together as one vec4, so a single set of
// kernels builds both pyramids. The blur is the host's fixed five taps in the
// host's order with clamped edges, so the device agrees with the host to float
// rounding. The accumulation order over tiles is the call order, fixed by the
// caller, and every cell is written by one invocation, so a run is repeatable.

namespace alphashape::ortho {
namespace {

namespace g = alphashape::gpu;

constexpr int kMaxSide = 8192;
constexpr int kMaxLevels = 8;
constexpr std::uint32_t kGroup = 8;  // local size of every kernel, both axes

std::atomic<bool> g_force_failure{false};

struct BlurParams {
    std::uint32_t w;
    std::uint32_t h;
    std::uint32_t vertical;
    std::uint32_t channels;
};
static_assert(sizeof(BlurParams) == 16, "BlurParams must match blur_sep.comp");

struct DownParams {
    std::uint32_t sw;
    std::uint32_t sh;
    std::uint32_t dw;
    std::uint32_t dh;
};
static_assert(sizeof(DownParams) == 16, "DownParams must match downsample2.comp");

struct AccParams {
    std::uint32_t w;
    std::uint32_t h;
    std::uint32_t cw;
    std::uint32_t ch;
    std::uint32_t has_coarse;
};
static_assert(sizeof(AccParams) == 20, "AccParams must match blend_acc.comp");

std::array<std::uint32_t, 3> groups_for(int w, int h) {
    return {(static_cast<std::uint32_t>(w) + kGroup - 1) / kGroup,
            (static_cast<std::uint32_t>(h) + kGroup - 1) / kGroup, 1};
}

void require_size(int w, int h, const char* what) {
    if (w <= 0 || h <= 0 || w > kMaxSide || h > kMaxSide) {
        throw g::Error(std::string("mosaic blend: ") + what + " size " + std::to_string(w) + "x" +
                       std::to_string(h) + " outside the device limits");
    }
}

}  // namespace

struct GpuMosaicAccumulator::Impl {
    std::shared_ptr<g::Context> context;
    int pad_w = 0;
    int pad_h = 0;
    int levels = 0;
    std::vector<int> lw;
    std::vector<int> lh;
    std::unique_ptr<g::Buffer> upload;              // padded level-0 input
    std::vector<std::unique_ptr<g::Buffer>> gauss;  // G_k (colour + weight)
    std::vector<std::unique_ptr<g::Buffer>> acc;    // fused levels
    std::unique_ptr<g::Buffer> tmp_a;               // level-0 sized scratch
    std::unique_ptr<g::Buffer> tmp_b;
    std::vector<float> staging;  // host scratch for the upload

    g::Dispatch blur(const g::Buffer& src, const g::Buffer& dst, int w, int h, bool vertical,
                     std::uint32_t channels) const {
        const BlurParams params{static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h),
                                vertical ? 1U : 0U, channels};
        g::Dispatch dispatch;
        dispatch.kernel = "blur_sep";
        dispatch.buffers = {&src, &dst};
        dispatch.push_constants = g::push(params);
        dispatch.groups = groups_for(w, h);
        return dispatch;
    }

    g::Dispatch decimate(const g::Buffer& src, const g::Buffer& dst, std::size_t level) const {
        const DownParams params{
            static_cast<std::uint32_t>(lw[level]), static_cast<std::uint32_t>(lh[level]),
            static_cast<std::uint32_t>(lw[level + 1]), static_cast<std::uint32_t>(lh[level + 1])};
        g::Dispatch dispatch;
        dispatch.kernel = "downsample2";
        dispatch.buffers = {&src, &dst};
        dispatch.push_constants = g::push(params);
        dispatch.groups = groups_for(lw[level + 1], lh[level + 1]);
        return dispatch;
    }

    g::Dispatch accumulate(std::size_t level) const {
        const bool has_coarse = level < static_cast<std::size_t>(levels);
        const std::size_t coarse = has_coarse ? level + 1 : level;
        const AccParams params{
            static_cast<std::uint32_t>(lw[level]), static_cast<std::uint32_t>(lh[level]),
            static_cast<std::uint32_t>(lw[coarse]), static_cast<std::uint32_t>(lh[coarse]),
            has_coarse ? 1U : 0U};
        g::Dispatch dispatch;
        dispatch.kernel = "blend_acc";
        dispatch.buffers = {gauss[level].get(), gauss[coarse].get(), acc[level].get()};
        dispatch.push_constants = g::push(params);
        dispatch.groups = groups_for(lw[level], lh[level]);
        return dispatch;
    }
};

bool blend_gpu_supported(int width, int height, Blending mode) {
    if (mode != Blending::Mosaic) {
        return false;
    }
    if (!g::available() || !g::enabled()) {
        return false;
    }
    return width > 0 && height > 0 && width <= kMaxSide && height <= kMaxSide;
}

void blend_gpu_force_failure(bool value) { g_force_failure.store(value); }

GpuMosaicAccumulator::GpuMosaicAccumulator(int pad_w, int pad_h, int levels)
    : impl_(std::make_unique<Impl>()) {
    if (g_force_failure.exchange(false)) {
        throw g::Error("mosaic blend: forced device failure (test hook)");
    }
    require_size(pad_w, pad_h, "padded grid");
    if (levels < 0 || levels > kMaxLevels) {
        throw g::Error("mosaic blend: pyramid depth " + std::to_string(levels) +
                       " outside the device limits");
    }
    Impl& s = *impl_;
    s.context = g::default_context();
    if (s.context == nullptr) {
        throw g::Error("mosaic blend: no GPU context");
    }
    s.pad_w = pad_w;
    s.pad_h = pad_h;
    s.levels = levels;
    int w = pad_w;
    int h = pad_h;
    for (int k = 0; k <= levels; ++k) {
        // Every level size is a push constant to the shaders, so it must be a
        // positive value the device can index: the padded grid is already in
        // [1, kMaxSide] and each level only shrinks, but check it here so a
        // future change to the decimation cannot silently dispatch a bad size.
        require_size(w, h, "pyramid level");
        s.lw.push_back(w);
        s.lh.push_back(h);
        w = std::max(1, (w + 1) / 2);
        h = std::max(1, (h + 1) / 2);
    }
    const auto bytes_of = [&s](std::size_t level) {
        return static_cast<std::size_t>(s.lw[level]) * static_cast<std::size_t>(s.lh[level]) * 4 *
               sizeof(float);
    };
    s.upload = std::make_unique<g::Buffer>(
        g::make_buffer(*s.context, bytes_of(0), g::MemoryKind::DeviceLocal));
    s.tmp_a = std::make_unique<g::Buffer>(
        g::make_buffer(*s.context, bytes_of(0), g::MemoryKind::DeviceLocal));
    s.tmp_b = std::make_unique<g::Buffer>(
        g::make_buffer(*s.context, bytes_of(0), g::MemoryKind::DeviceLocal));
    for (std::size_t k = 0; k < s.lw.size(); ++k) {
        s.gauss.push_back(std::make_unique<g::Buffer>(
            g::make_buffer(*s.context, bytes_of(k), g::MemoryKind::DeviceLocal)));
        const std::vector<float> zeros(bytes_of(k) / sizeof(float), 0.0F);
        s.acc.push_back(std::make_unique<g::Buffer>(
            g::Buffer::of(*s.context, zeros, g::MemoryKind::DeviceLocal)));
    }
}

GpuMosaicAccumulator::~GpuMosaicAccumulator() = default;

void GpuMosaicAccumulator::add_tile(const std::array<const float*, 3>& colour, const float* mask,
                                    int w, int h) {
    Impl& s = *impl_;
    if (w <= 0 || h <= 0 || w > s.pad_w || h > s.pad_h) {
        throw g::Error("mosaic blend: tile plane does not fit the padded grid");
    }
    // Interleave colour + weight, edge-replicated to the padded size (the host's
    // pad_plane): right columns copy the last real column, lower rows the last
    // real row.
    const std::size_t pw = static_cast<std::size_t>(s.pad_w);
    s.staging.assign(pw * static_cast<std::size_t>(s.pad_h) * 4, 0.0F);
    for (int row = 0; row < s.pad_h; ++row) {
        const std::size_t src_row = static_cast<std::size_t>(std::min(row, h - 1)) *
                                    static_cast<std::size_t>(w);
        float* out = s.staging.data() + static_cast<std::size_t>(row) * pw * 4;
        for (int col = 0; col < s.pad_w; ++col) {
            const std::size_t i = src_row + static_cast<std::size_t>(std::min(col, w - 1));
            float* texel = out + static_cast<std::size_t>(col) * 4;
            texel[0] = colour[0][i];
            texel[1] = colour[1][i];
            texel[2] = colour[2][i];
            texel[3] = mask[i];
        }
    }
    s.upload->upload(s.staging.data(), s.staging.size() * sizeof(float));

    std::vector<g::Dispatch> dispatches;
    // Level 0: soften the weight component only (bit 3); colour passes through.
    dispatches.push_back(s.blur(*s.upload, *s.tmp_a, s.pad_w, s.pad_h, false, 0x8U));
    dispatches.push_back(s.blur(*s.tmp_a, *s.gauss[0], s.pad_w, s.pad_h, true, 0x8U));
    for (int k = 0; k < s.levels; ++k) {
        const std::size_t level = static_cast<std::size_t>(k);
        dispatches.push_back(
            s.blur(*s.gauss[level], *s.tmp_a, s.lw[level], s.lh[level], false, 0xFU));
        dispatches.push_back(s.blur(*s.tmp_a, *s.tmp_b, s.lw[level], s.lh[level], true, 0xFU));
        dispatches.push_back(s.decimate(*s.tmp_b, *s.gauss[level + 1], level));
    }
    for (int k = 0; k <= s.levels; ++k) {
        dispatches.push_back(s.accumulate(static_cast<std::size_t>(k)));
    }
    g::run(*s.context, dispatches);
}

std::vector<std::array<std::vector<float>, 3>> GpuMosaicAccumulator::download() const {
    const Impl& s = *impl_;
    std::vector<std::array<std::vector<float>, 3>> result(s.acc.size());
    for (std::size_t k = 0; k < s.acc.size(); ++k) {
        const std::size_t cells =
            static_cast<std::size_t>(s.lw[k]) * static_cast<std::size_t>(s.lh[k]);
        const std::vector<float> raw = s.acc[k]->read<float>(cells * 4);
        for (std::size_t c = 0; c < 3; ++c) {
            result[k][c].resize(cells);
            for (std::size_t i = 0; i < cells; ++i) {
                result[k][c][i] = raw[i * 4 + c];
            }
        }
    }
    return result;
}

}  // namespace alphashape::ortho
