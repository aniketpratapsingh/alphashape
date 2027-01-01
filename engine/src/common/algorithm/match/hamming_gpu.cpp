#include "common/algorithm/match/hamming_gpu.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <utility>

#include "gpu/gpu.hpp"

namespace alphashape::match {
namespace {

namespace g = ::alphashape::gpu;

constexpr std::size_t kWordsPerDescriptor = 16;  // 63 bytes + 1 zero byte = 64 bytes
constexpr std::size_t kResultWordsPerQuery = 4;  // index, best, second, unused
constexpr std::uint32_t kLanesPerGroup = 128;    // matches hamming_tile.comp
// Queries per dispatch: a "step" for run_batched, small enough that one step is
// a fraction of a millisecond on a GPU even against 400 000 candidates.
constexpr std::uint32_t kQueriesPerDispatch = 32 * kLanesPerGroup;

struct Params {
    std::uint32_t query_offset;
    std::uint32_t query_total;
    std::uint32_t key_total;
};

std::atomic<bool> g_force_failure{false};
std::atomic<std::uint64_t> g_run_count{0};
constexpr std::uint64_t kDefaultMinPairs = 2048ULL * 2048ULL;
std::atomic<std::uint64_t> g_min_pairs{kDefaultMinPairs};

/// 16 little-endian words per descriptor; the 64th byte is zero. Zero padding on
/// both sides keeps the pad byte out of every distance.
std::vector<std::uint32_t> pack_words(const std::vector<Descriptor>& descriptors) {
    std::vector<std::uint32_t> words(descriptors.size() * kWordsPerDescriptor, 0U);
    for (std::size_t i = 0; i < descriptors.size(); ++i) {
        std::memcpy(&words[i * kWordsPerDescriptor], descriptors[i].bytes.data(),
                    Descriptor::kBytes);
    }
    return words;
}

void append_dispatches(std::vector<g::Dispatch>& dispatches, g::Buffer& queries, g::Buffer& keys,
                       g::Buffer& result, std::size_t query_count, std::size_t key_count) {
    for (std::size_t offset = 0; offset < query_count; offset += kQueriesPerDispatch) {
        const std::size_t chunk = std::min<std::size_t>(kQueriesPerDispatch, query_count - offset);
        g::Dispatch dispatch;
        dispatch.kernel = "hamming_tile";
        dispatch.buffers = {&queries, &keys, &result};
        dispatch.push_constants =
            g::push(Params{static_cast<std::uint32_t>(offset),
                           static_cast<std::uint32_t>(query_count),
                           static_cast<std::uint32_t>(key_count)});
        // ceil_div(chunk, 128) workgroups; lanes past query_total do nothing.
        dispatch.groups = {static_cast<std::uint32_t>((chunk + kLanesPerGroup - 1) / kLanesPerGroup),
                           1, 1};
        dispatches.push_back(std::move(dispatch));
    }
}

std::vector<TwoNearest> read_result(const g::Buffer& result, std::size_t query_count) {
    const std::vector<std::uint32_t> raw =
        result.read<std::uint32_t>(query_count * kResultWordsPerQuery);
    std::vector<TwoNearest> out(query_count);
    for (std::size_t i = 0; i < query_count; ++i) {
        out[i].index = raw[i * kResultWordsPerQuery];
        out[i].best = static_cast<std::int32_t>(raw[i * kResultWordsPerQuery + 1]);
        out[i].second = static_cast<std::int32_t>(raw[i * kResultWordsPerQuery + 2]);
    }
    return out;
}

bool run_device(const std::vector<Descriptor>& a, const std::vector<Descriptor>& b, bool both,
                std::vector<TwoNearest>& forward, std::vector<TwoNearest>& reverse) {
    const std::shared_ptr<g::Context> context = g::default_context();
    if (!context) {
        throw g::Error("no GPU context");
    }
    if (g_force_failure.exchange(false)) {
        throw g::Error("forced failure (test hook)");
    }

    // Each side is packed and uploaded once and serves both directions.
    g::Buffer words_a = g::Buffer::of(*context, pack_words(a), g::MemoryKind::DeviceLocal);
    g::Buffer words_b = g::Buffer::of(*context, pack_words(b), g::MemoryKind::DeviceLocal);
    g::Buffer result_forward = g::make_buffer(
        *context, a.size() * kResultWordsPerQuery * sizeof(std::uint32_t),
        g::MemoryKind::HostVisible);
    g::Buffer result_reverse;
    std::vector<g::Dispatch> dispatches;
    append_dispatches(dispatches, words_a, words_b, result_forward, a.size(), b.size());
    if (both) {
        result_reverse = g::make_buffer(
            *context, b.size() * kResultWordsPerQuery * sizeof(std::uint32_t),
            g::MemoryKind::HostVisible);
        append_dispatches(dispatches, words_b, words_a, result_reverse, b.size(), a.size());
    }

    // The search is split into bounded submissions sized by wall clock, so a slow
    // device (or a GPU shared with the display) is never handed one long job.
    // Splitting only changes scheduling: every query's scan is independent.
    g::BatchLimiter limiter(/*dispatches_per_step=*/1, /*initial_steps=*/1, /*max_steps=*/4096);
    g::run_batched(*context, dispatches, limiter);

    forward = read_result(result_forward, a.size());
    if (both) {
        reverse = read_result(result_reverse, b.size());
    }
    g_run_count.fetch_add(1);
    return true;
}

}  // namespace

bool hamming_gpu_supported(std::size_t queries, std::size_t keys) {
    if (queries < 2 || keys < 2 || queries > kHammingGpuMaxDescriptors ||
        keys > kHammingGpuMaxDescriptors) {
        return false;
    }
    return g::available() && g::enabled();
}

bool hamming_gpu_worthwhile(std::size_t queries, std::size_t keys) {
    if (static_cast<std::uint64_t>(queries) * static_cast<std::uint64_t>(keys) <
        g_min_pairs.load()) {
        return false;
    }
    if (!hamming_gpu_supported(queries, keys)) {
        return false;
    }
    // A software Vulkan driver (llvmpipe) runs the kernel on the same CPU cores
    // the scan below uses, only slower, and a hosted runner's instance of it has
    // been seen to stop signalling fences. Left to the threshold alone it is never
    // worthwhile; a caller that moved the threshold (a test that wants the device
    // path exercised) still gets it.
    if (g_min_pairs.load() == kDefaultMinPairs) {
        const std::shared_ptr<g::Context> context = g::default_context();
        if (context && g::is_software_device(context->info())) {
            return false;
        }
    }
    return true;
}

std::uint64_t hamming_gpu_set_min_pairs(std::uint64_t pairs) {
    return g_min_pairs.exchange(pairs);
}

std::uint64_t hamming_gpu_min_pairs() { return g_min_pairs.load(); }

void hamming_gpu_force_failure(bool value) { g_force_failure.store(value); }

std::uint64_t hamming_gpu_run_count() { return g_run_count.load(); }

bool hamming_two_nearest_device(const std::vector<Descriptor>& a, const std::vector<Descriptor>& b,
                                bool both, std::vector<TwoNearest>& forward,
                                std::vector<TwoNearest>& reverse) {
    if (!hamming_gpu_supported(a.size(), b.size())) {
        return false;
    }
    return g::with_fallback<bool>(
        "Hamming matcher", [&] { return run_device(a, b, both, forward, reverse); },
        [] { return false; });
}

}  // namespace alphashape::match
