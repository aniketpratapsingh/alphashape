#include "common/algorithm/feature/mldb_gpu.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "common/algorithm/feature/dog_gpu.hpp"
#include "gpu/gpu.hpp"

// GPU M-LDB descriptors. The kernel (mldb_patch.comp) repeats compute_mldb's
// arithmetic operation for operation; this file feeds it.
//
// Inputs. The descriptor reads one Gaussian level per keypoint, so keypoints are
// grouped by (octave, layer) and each used level is uploaded once, in turn, into
// a buffer sized for the largest of them (one level resident at a time). All
// per-keypoint data goes in one small buffer, in group order: position, the
// host's own cos and sin of the orientation, the patch radius (the same float
// product the host forms) and the slot the 16 output words go to. The patch
// offsets, ((i + 0.5) / 24 * 2 - 1), and the reciprocals the kernel's exact
// division needs are computed here with the host's own expressions, so the
// device never evaluates an inexact division or transcendental.
//
// Safety. One workgroup of exactly 32 lanes per keypoint; at most
// kGroupsPerDispatch workgroups per dispatch (well under the 65535 limit);
// group counts come from the keypoint counts, not from device data; the kernel
// bounds-checks the keypoint index, the output slot and every pixel index, and
// the output write is lane-guarded.

namespace alphashape {
namespace {

namespace g = alphashape::gpu;

constexpr int kSamples = 24;  // patch side the kernel is built for
constexpr std::size_t kTableWords = 28;
constexpr std::size_t kKeypointWords = 6;
constexpr std::size_t kWordsPerDescriptor = 16;  // 63 bytes + one zero byte
constexpr std::size_t kMaxDetections = 1000000;
constexpr int kMaxSide = 16384;
constexpr long long kMaxPixels = 24LL * 1024 * 1024;
constexpr std::uint32_t kGroupsPerDispatch = 16384;

std::atomic<bool> g_force_failure{false};
std::vector<std::uint32_t> g_debug_words;

/// Byte-for-byte the Params block of mldb_patch.comp.
struct PatchParams {
    std::uint32_t w;
    std::uint32_t h;
    std::uint32_t first;
    std::uint32_t count;
    std::uint32_t kp_total;
    std::uint32_t out_slots;
};
static_assert(sizeof(PatchParams) == 24, "PatchParams must match the GLSL push-constant size");

std::uint32_t bits_of(float value) {
    std::uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

const FloatImage* level_of(const ScaleSpace& space, const Detection& det) {
    if (det.octave < 0 || det.layer < 0 ||
        static_cast<std::size_t>(det.octave) >= space.gaussians.size()) {
        return nullptr;
    }
    const std::vector<FloatImage>& octave = space.gaussians[static_cast<std::size_t>(det.octave)];
    if (static_cast<std::size_t>(det.layer) >= octave.size()) {
        return nullptr;
    }
    return &octave[static_cast<std::size_t>(det.layer)];
}

/// The 28 table words: 24 patch offsets, then 1/144, 1/64, 1/36 and 1/576.
std::vector<std::uint32_t> table_words() {
    std::vector<std::uint32_t> table;
    table.reserve(kTableWords);
    for (int i = 0; i < kSamples; ++i) {
        // Same expression, same float evaluation, as compute_mldb.
        const float t = (static_cast<float>(i) + 0.5F) / static_cast<float>(kSamples) * 2.0F - 1.0F;
        table.push_back(bits_of(t));
    }
    for (const float area : {144.0F, 64.0F, 36.0F, 576.0F}) {
        table.push_back(bits_of(1.0F / area));
    }
    return table;
}

}  // namespace

bool mldb_gpu_supported(const ScaleSpace& space, const std::vector<Detection>& detections,
                        const MldbParams& params) {
    if (!g::available() || !g::enabled()) {
        return false;
    }
    if (params.samples != kSamples || !std::isfinite(params.patch_radius)) {
        return false;
    }
    if (detections.empty() || detections.size() > kMaxDetections) {
        return false;
    }
    for (const Detection& det : detections) {
        const FloatImage* level = level_of(space, det);
        if (level == nullptr || level->empty() || level->width() > kMaxSide ||
            level->height() > kMaxSide ||
            static_cast<long long>(level->width()) * level->height() > kMaxPixels) {
            return false;
        }
    }
    return true;
}

void mldb_gpu_force_failure(bool value) { g_force_failure.store(value); }

std::vector<std::uint32_t> mldb_gpu_debug_words() { return g_debug_words; }

std::vector<Descriptor> describe_device(const ScaleSpace& space,
                                        const std::vector<Detection>& detections,
                                        const MldbParams& params) {
    if (g_force_failure.exchange(false)) {
        throw g::Error("M-LDB descriptors: forced device failure (test hook)");
    }
    if (params.samples != kSamples || detections.empty() || detections.size() > kMaxDetections) {
        throw g::Error("M-LDB descriptors: input outside the device limits");
    }

    // Group the detections by the level they read; std::map keeps the order
    // deterministic.
    std::map<std::pair<int, int>, std::vector<std::size_t>> groups;
    for (std::size_t i = 0; i < detections.size(); ++i) {
        const Detection& det = detections[i];
        const FloatImage* level = level_of(space, det);
        if (level == nullptr || level->empty() || level->width() > kMaxSide ||
            level->height() > kMaxSide ||
            static_cast<long long>(level->width()) * level->height() > kMaxPixels) {
            throw g::Error("M-LDB descriptors: detection names a level outside the device limits");
        }
        groups[{det.octave, det.layer}].push_back(i);
    }

    // Aux buffer: table, then the keypoints in group order.
    std::vector<std::uint32_t> aux = table_words();
    aux.reserve(kTableWords + detections.size() * kKeypointWords);
    struct Span {
        const FloatImage* level;
        std::uint32_t first;
        std::uint32_t count;
    };
    std::vector<Span> spans;
    std::size_t max_pixels = 0;
    std::uint32_t kp_total = 0;
    for (const auto& [key, members] : groups) {
        const FloatImage* level = level_of(space, detections[members.front()]);
        spans.push_back({level, kp_total, static_cast<std::uint32_t>(members.size())});
        max_pixels = std::max(max_pixels, level->pixels().size());
        for (const std::size_t index : members) {
            const Detection& det = detections[index];
            const float radius = params.patch_radius * det.octave_sigma;
            const float c = std::cos(det.keypoint.orientation);
            const float s = std::sin(det.keypoint.orientation);
            aux.push_back(bits_of(det.octave_x));
            aux.push_back(bits_of(det.octave_y));
            aux.push_back(bits_of(c));
            aux.push_back(bits_of(s));
            aux.push_back(bits_of(radius));
            aux.push_back(static_cast<std::uint32_t>(index));
        }
        kp_total += static_cast<std::uint32_t>(members.size());
    }

    const std::lock_guard<std::mutex> device_lock(feature_device_mutex());
    const std::shared_ptr<g::Context> context = g::default_context();
    if (context == nullptr) {
        throw g::Error("M-LDB descriptors: no GPU context");
    }
    g::Buffer aux_buffer = g::Buffer::of(*context, aux, g::MemoryKind::DeviceLocal);
    const std::size_t out_words = detections.size() * kWordsPerDescriptor + 256;
    g::Buffer out_buffer =
        g::make_buffer(*context, out_words * sizeof(std::uint32_t), g::MemoryKind::DeviceLocal);
    g::Buffer level_buffer =
        g::make_buffer(*context, max_pixels * sizeof(float), g::MemoryKind::DeviceLocal);

    for (const Span& span : spans) {
        level_buffer.upload(span.level->pixels().data(), span.level->pixels().size() * sizeof(float));
        std::vector<g::Dispatch> dispatches;
        for (std::uint32_t done = 0; done < span.count; done += kGroupsPerDispatch) {
            const std::uint32_t chunk = std::min(kGroupsPerDispatch, span.count - done);
            PatchParams push{};
            push.w = static_cast<std::uint32_t>(span.level->width());
            push.h = static_cast<std::uint32_t>(span.level->height());
            push.first = span.first + done;
            push.count = chunk;
            push.kp_total = kp_total;
            push.out_slots = static_cast<std::uint32_t>(detections.size());
            g::Dispatch dispatch;
            dispatch.kernel = "mldb_patch";
            dispatch.buffers = {&level_buffer, &aux_buffer, &out_buffer};
            dispatch.push_constants = g::push(push);
            dispatch.groups = {chunk, 1, 1};  // one 32-lane workgroup per keypoint
            dispatches.push_back(std::move(dispatch));
        }
        g::run(*context, dispatches);
    }

    const std::vector<std::uint32_t> words = out_buffer.read<std::uint32_t>(out_words);
    g_debug_words.assign(words.end() - 256, words.end());
    std::vector<Descriptor> result(detections.size());
    for (std::size_t i = 0; i < detections.size(); ++i) {
        std::memcpy(result[i].bytes.data(), &words[i * kWordsPerDescriptor], Descriptor::kBytes);
    }
    return result;
}

}  // namespace alphashape
