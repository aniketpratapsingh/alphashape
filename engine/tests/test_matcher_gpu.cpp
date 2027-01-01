// GPU brute-force Hamming matcher tests. The device path must return exactly the
// KeypointMatch vector the CPU scan returns, so every case compares against the
// CPU run on the same input (the layer switched off). Device tests skip with a
// reason when no Vulkan device is available.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "common/algorithm/match/hamming_gpu.hpp"
#include "common/algorithm/match/hamming_matcher.hpp"
#include "gpu/gpu.hpp"
#include "perf_gate.hpp"

namespace alphashape::match {
namespace {

#define REQUIRE_GPU_MATCHER()                          \
    do {                                               \
        if (!gpu::available()) {                       \
            GTEST_SKIP() << gpu::unavailable_reason(); \
        }                                              \
    } while (false)

using DescriptorSets = std::pair<std::vector<Descriptor>, std::vector<Descriptor>>;

/// Lets every device search through, however small, for the scope's lifetime.
class AlwaysUseDevice {
public:
    AlwaysUseDevice() : previous_(hamming_gpu_set_min_pairs(0)) {}
    ~AlwaysUseDevice() { hamming_gpu_set_min_pairs(previous_); }
    AlwaysUseDevice(const AlwaysUseDevice&) = delete;
    AlwaysUseDevice& operator=(const AlwaysUseDevice&) = delete;

private:
    std::uint64_t previous_;
};

Descriptor random_descriptor(std::mt19937& rng) {
    Descriptor descriptor;
    for (std::uint8_t& byte : descriptor.bytes) {
        byte = static_cast<std::uint8_t>(rng() & 0xFFU);
    }
    return descriptor;
}

/// `source` with `bits` distinct bits flipped.
Descriptor flip_bits(const Descriptor& source, int bits, std::mt19937& rng) {
    Descriptor result = source;
    std::set<int> flipped;
    while (static_cast<int>(flipped.size()) < bits) {
        const int bit = static_cast<int>(rng() % (Descriptor::kBytes * 8));
        if (!flipped.insert(bit).second) continue;
        const std::size_t byte = static_cast<std::size_t>(bit) / 8;
        result.bytes[byte] = static_cast<std::uint8_t>(result.bytes[byte] ^ (1U << (bit % 8)));
    }
    return result;
}

/// `a` random descriptors; `b` holds noisy copies of a random subset of them
/// plus random fillers, so the pair has a realistic mix of strong and weak matches.
DescriptorSets related_sets(std::size_t na, std::size_t nb, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<Descriptor> a;
    a.reserve(na);
    for (std::size_t i = 0; i < na; ++i) a.push_back(random_descriptor(rng));
    std::vector<Descriptor> b;
    b.reserve(nb);
    for (std::size_t j = 0; j < nb; ++j) {
        if (j % 3 != 2) {
            const std::size_t source = rng() % na;
            const int noise = static_cast<int>(rng() % 70U);
            b.push_back(flip_bits(a[source], noise, rng));
        } else {
            b.push_back(random_descriptor(rng));
        }
    }
    return {std::move(a), std::move(b)};
}

/// Few prototypes with at most two flipped bits: nearly every query sees many
/// candidates at the same distance, which exercises the tie rule.
DescriptorSets tie_heavy_sets(std::size_t na, std::size_t nb, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<Descriptor> prototypes;
    for (int i = 0; i < 24; ++i) prototypes.push_back(random_descriptor(rng));
    auto make = [&](std::size_t count) {
        std::vector<Descriptor> set;
        set.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t proto = rng() % prototypes.size();
            const int bits = static_cast<int>(rng() % 3U);
            set.push_back(flip_bits(prototypes[proto], bits, rng));
        }
        return set;
    };
    std::vector<Descriptor> a = make(na);
    std::vector<Descriptor> b = make(nb);
    return {std::move(a), std::move(b)};
}

std::vector<KeypointMatch> cpu_matches(const std::vector<Descriptor>& a,
                                       const std::vector<Descriptor>& b,
                                       const MatchOptions& options) {
    const bool was_enabled = gpu::enabled();
    gpu::set_enabled(false);
    std::vector<KeypointMatch> result = match_descriptors(a, b, options);
    gpu::set_enabled(was_enabled);
    return result;
}

/// Runs the matcher with the device on and checks that the device really ran.
std::vector<KeypointMatch> device_matches(const std::vector<Descriptor>& a,
                                          const std::vector<Descriptor>& b,
                                          const MatchOptions& options) {
    const std::uint64_t runs_before = hamming_gpu_run_count();
    std::vector<KeypointMatch> result = match_descriptors(a, b, options);
    EXPECT_EQ(hamming_gpu_run_count(), runs_before + 1) << "the device path did not run";
    return result;
}

void expect_same_matches(const std::vector<KeypointMatch>& expected,
                         const std::vector<KeypointMatch>& actual) {
    ASSERT_EQ(expected.size(), actual.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        ASSERT_TRUE(expected[i] == actual[i])
            << "match " << i << ": cpu (" << expected[i].index_a << "," << expected[i].index_b
            << ") gpu (" << actual[i].index_a << "," << actual[i].index_b << ")";
    }
}

/// The 2-NN the CPU scan defines, computed with the public hamming().
TwoNearest reference_two_nearest(const Descriptor& query, const std::vector<Descriptor>& keys) {
    TwoNearest out;
    out.best = 0x7fffffff;
    out.second = 0x7fffffff;
    for (std::size_t j = 0; j < keys.size(); ++j) {
        const int d = hamming(query, keys[j]);
        if (d < out.best) {
            out.second = out.best;
            out.best = d;
            out.index = static_cast<std::uint32_t>(j);
        } else if (d < out.second) {
            out.second = d;
        }
    }
    return out;
}

void expect_two_nearest(const std::vector<TwoNearest>& got, const std::vector<Descriptor>& queries,
                        const std::vector<Descriptor>& keys) {
    ASSERT_EQ(got.size(), queries.size());
    for (std::size_t i = 0; i < queries.size(); ++i) {
        const TwoNearest want = reference_two_nearest(queries[i], keys);
        ASSERT_EQ(got[i].index, want.index) << "query " << i;
        ASSERT_EQ(got[i].best, want.best) << "query " << i;
        ASSERT_EQ(got[i].second, want.second) << "query " << i;
    }
}

TEST(MatcherGpu, MatchesCpuPairsExactly) {
    REQUIRE_GPU_MATCHER();
    const AlwaysUseDevice device;
    const std::vector<DescriptorSets> pairs = {
        related_sets(1500, 1800, 11U),
        related_sets(300, 4100, 12U),
        related_sets(5200, 700, 13U),
        tie_heavy_sets(1700, 2300, 14U),
    };
    for (std::size_t p = 0; p < pairs.size(); ++p) {
        for (const bool cross_check : {true, false}) {
            for (const int max_distance : {0, 40}) {
                SCOPED_TRACE("pair " + std::to_string(p) + " cross_check " +
                             std::to_string(static_cast<int>(cross_check)) + " max_distance " +
                             std::to_string(max_distance));
                MatchOptions options;
                options.cross_check = cross_check;
                options.max_distance = max_distance;
                const std::vector<KeypointMatch> expected =
                    cpu_matches(pairs[p].first, pairs[p].second, options);
                const std::vector<KeypointMatch> actual =
                    device_matches(pairs[p].first, pairs[p].second, options);
                expect_same_matches(expected, actual);
                if (p != 3 && max_distance == 0 && cross_check) {
                    EXPECT_GT(expected.size(), 100U) << "fixture should produce real matches";
                }
            }
        }
    }
}

TEST(MatcherGpu, TwoNearestMatchesSequentialScan) {
    REQUIRE_GPU_MATCHER();
    const std::vector<DescriptorSets> all = {related_sets(400, 900, 21U),
                                             tie_heavy_sets(400, 900, 22U)};
    for (const DescriptorSets& sets : all) {
        std::vector<TwoNearest> forward;
        std::vector<TwoNearest> reverse;
        ASSERT_TRUE(hamming_two_nearest_device(sets.first, sets.second, true, forward, reverse));
        expect_two_nearest(forward, sets.first, sets.second);
        expect_two_nearest(reverse, sets.second, sets.first);
    }
}

TEST(MatcherGpu, RatioBoundaryMatchesCpu) {
    REQUIRE_GPU_MATCHER();
    const AlwaysUseDevice device;
    std::mt19937 rng(31U);
    std::vector<Descriptor> a;
    std::vector<Descriptor> b;
    // Query i has one key at distance `best` and one at distance `second`; the
    // distances straddle 0.8 * second, with exact boundaries for every multiple
    // of five. All other keys sit near 252 bits away.
    for (int second = 5; second <= 60; ++second) {
        for (int delta = -1; delta <= 1; ++delta) {
            const int best = (second * 4) / 5 + delta;
            if (best < 0 || best > second) continue;
            const Descriptor query = random_descriptor(rng);
            a.push_back(query);
            b.push_back(flip_bits(query, best, rng));
            b.push_back(flip_bits(query, second, rng));
        }
    }
    ASSERT_GT(a.size(), 100U);
    const std::vector<float> ratios = {0.8F, 0.5F, 1.0F};
    for (std::size_t r = 0; r < ratios.size(); ++r) {
        const float ratio = ratios[r];
        for (const bool cross_check : {false, true}) {
            SCOPED_TRACE("ratio index " + std::to_string(r) + " cross_check " +
                         std::to_string(static_cast<int>(cross_check)));
            MatchOptions options;
            options.ratio = ratio;
            options.cross_check = cross_check;
            const std::vector<KeypointMatch> expected = cpu_matches(a, b, options);
            const std::vector<KeypointMatch> actual = device_matches(a, b, options);
            expect_same_matches(expected, actual);
            if (!cross_check && r == 0) {
                EXPECT_GT(expected.size(), 20U);
                EXPECT_LT(expected.size(), a.size());
            }
        }
    }
}

TEST(MatcherGpu, HandlesUnequalSizes) {
    REQUIRE_GPU_MATCHER();
    const AlwaysUseDevice device;
    // Sizes around the 128-query workgroup and 64-candidate tile edges, and
    // degenerate sets with fewer than two descriptors (CPU path).
    const std::vector<std::pair<std::size_t, std::size_t>> shapes = {
        {2, 2},     {2, 700},   {700, 2}, {127, 63},  {128, 64}, {129, 65},
        {255, 191}, {257, 129}, {1, 50},  {50, 1},    {3, 4097}, {4097, 3}};
    for (const auto& shape : shapes) {
        SCOPED_TRACE(std::to_string(shape.first) + " x " + std::to_string(shape.second));
        const DescriptorSets sets =
            related_sets(std::max<std::size_t>(shape.first, 1), shape.second,
                         static_cast<std::uint32_t>(41U + shape.first));
        const std::vector<Descriptor> a(
            sets.first.begin(), sets.first.begin() + static_cast<std::ptrdiff_t>(shape.first));
        const std::vector<Descriptor>& b = sets.second;
        const bool on_device = hamming_gpu_supported(a.size(), b.size());
        for (const bool cross_check : {false, true}) {
            MatchOptions options;
            options.cross_check = cross_check;
            const std::vector<KeypointMatch> expected = cpu_matches(a, b, options);
            if (on_device) {
                expect_same_matches(expected, device_matches(a, b, options));
            } else {
                expect_same_matches(expected, match_descriptors(a, b, options));
            }
        }
        if (on_device) {
            std::vector<TwoNearest> forward;
            std::vector<TwoNearest> reverse;
            ASSERT_TRUE(hamming_two_nearest_device(a, b, true, forward, reverse));
            expect_two_nearest(forward, a, b);
            expect_two_nearest(reverse, b, a);
        }
    }
}

TEST(MatcherGpu, SupportLimitsAndSwitch) {
    EXPECT_FALSE(hamming_gpu_supported(1, 100));
    EXPECT_FALSE(hamming_gpu_supported(100, 1));
    EXPECT_FALSE(hamming_gpu_supported(kHammingGpuMaxDescriptors + 1, 100));
    EXPECT_FALSE(hamming_gpu_supported(100, kHammingGpuMaxDescriptors + 1));
    EXPECT_FALSE(hamming_gpu_worthwhile(10, 10)) << "tiny searches stay on the CPU";
    REQUIRE_GPU_MATCHER();
    EXPECT_TRUE(hamming_gpu_supported(100, 100));
    EXPECT_TRUE(hamming_gpu_supported(kHammingGpuMaxDescriptors, kHammingGpuMaxDescriptors));
    // A software driver runs on the CPU the scan uses: never worthwhile by default.
    EXPECT_EQ(hamming_gpu_worthwhile(4096, 4096),
              !gpu::is_software_device(gpu::default_context()->info()));
    gpu::set_enabled(false);
    EXPECT_FALSE(hamming_gpu_supported(100, 100));
    gpu::set_enabled(true);
}

TEST(MatcherGpu, ForcedFailureFallsBackAndCounts) {
    REQUIRE_GPU_MATCHER();
    const AlwaysUseDevice device;
    const DescriptorSets sets = related_sets(600, 800, 51U);
    const MatchOptions options;
    const std::vector<KeypointMatch> expected = cpu_matches(sets.first, sets.second, options);

    const std::uint64_t failures_before = gpu::failure_count();
    const std::uint64_t runs_before = hamming_gpu_run_count();
    hamming_gpu_force_failure(true);
    const std::vector<KeypointMatch> fallback =
        match_descriptors(sets.first, sets.second, options);
    expect_same_matches(expected, fallback);
    EXPECT_EQ(gpu::failure_count(), failures_before + 1);
    EXPECT_EQ(hamming_gpu_run_count(), runs_before) << "the failed run must not count as a run";

    // The hook is one-shot: the next call runs on the device again.
    expect_same_matches(expected, device_matches(sets.first, sets.second, options));
    EXPECT_EQ(gpu::failure_count(), failures_before + 1);
}

// The device stops responding while a batch is still running (the fence-timeout
// hook stands in for a hang). The matcher must fall back to the CPU and return
// exactly the CPU answer, and nothing on the way out may free memory the still
// running queue reads: on a software driver that is a segfault in its worker
// threads. The sets are large enough that the first submission outlasts the
// bounded drains of the fallback unwind.
TEST(MatcherGpu, DeviceLossMidBatchFallsBackToTheCpuResult) {
    REQUIRE_GPU_MATCHER();
    const AlwaysUseDevice device;
    const DescriptorSets sets = related_sets(9000, 9000, 83U);
    MatchOptions options;
    options.cross_check = true;
    const std::vector<KeypointMatch> expected = cpu_matches(sets.first, sets.second, options);

    const std::uint64_t failures_before = gpu::failure_count();
    const std::uint64_t runs_before = hamming_gpu_run_count();
    gpu::detail::force_fence_timeout_once();
    const std::vector<KeypointMatch> fallback =
        match_descriptors(sets.first, sets.second, options);
    expect_same_matches(expected, fallback);
    EXPECT_TRUE(gpu::detail::device_lost());
    EXPECT_EQ(gpu::failure_count(), failures_before + 1);
    EXPECT_EQ(hamming_gpu_run_count(), runs_before) << "the lost run must not count as a run";

    // The GPU stays off for the process: the next call takes the CPU branch
    // straight away and agrees with the CPU answer too.
    expect_same_matches(expected, match_descriptors(sets.first, sets.second, options));
    EXPECT_EQ(hamming_gpu_run_count(), runs_before);

    // Give the queue the time the abandoned submission needs, then bring the
    // device back for the rest of the binary and check it still works.
    gpu::detail::reset_device_lost();
    ASSERT_TRUE(gpu::available());
    const DescriptorSets small = related_sets(600, 800, 84U);
    expect_same_matches(cpu_matches(small.first, small.second, options),
                        device_matches(small.first, small.second, options));
}

TEST(MatcherGpu, DeterministicRunToRun) {
    REQUIRE_GPU_MATCHER();
    const AlwaysUseDevice device;
    const DescriptorSets sets = tie_heavy_sets(1200, 1500, 61U);
    const MatchOptions options;
    const std::vector<KeypointMatch> first = device_matches(sets.first, sets.second, options);
    for (int run = 0; run < 3; ++run) {
        expect_same_matches(first, device_matches(sets.first, sets.second, options));
    }
    std::vector<TwoNearest> f1;
    std::vector<TwoNearest> r1;
    std::vector<TwoNearest> f2;
    std::vector<TwoNearest> r2;
    ASSERT_TRUE(hamming_two_nearest_device(sets.first, sets.second, true, f1, r1));
    ASSERT_TRUE(hamming_two_nearest_device(sets.first, sets.second, true, f2, r2));
    ASSERT_EQ(f1.size(), f2.size());
    for (std::size_t i = 0; i < f1.size(); ++i) {
        ASSERT_EQ(f1[i].index, f2[i].index);
        ASSERT_EQ(f1[i].best, f2[i].best);
        ASSERT_EQ(f1[i].second, f2[i].second);
    }
}

TEST(MatcherGpu, TimingAgainstCpu) {
    REQUIRE_GPU_MATCHER();
    const gpu::DeviceInfo info = gpu::default_context()->info();
    if (gpu::is_software_device(info)) {
        GTEST_SKIP() << "software device (" << info.name
                     << "): the speed-up bound applies to hardware GPUs only";
    }
    const DescriptorSets sets = related_sets(12000, 12000, 71U);
    MatchOptions options;
    options.cross_check = false;

    using Clock = std::chrono::steady_clock;
    const auto cpu_start = Clock::now();
    const std::vector<KeypointMatch> expected = cpu_matches(sets.first, sets.second, options);
    const double cpu_seconds = std::chrono::duration<double>(Clock::now() - cpu_start).count();

    // One warm-up so pipeline creation is not billed to the device.
    (void)match_descriptors(sets.first, sets.second, options);
    const auto gpu_start = Clock::now();
    const std::vector<KeypointMatch> actual = device_matches(sets.first, sets.second, options);
    const double gpu_seconds = std::chrono::duration<double>(Clock::now() - gpu_start).count();

    expect_same_matches(expected, actual);
    const double speedup = cpu_seconds / gpu_seconds;
    std::printf("[matcher gpu timing] 12000x12000: cpu %.3f s, gpu %.3f s, %.2fx\n", cpu_seconds,
                gpu_seconds, speedup);
    if (test::perf_asserts_enabled()) {
        EXPECT_GE(speedup, 1.2) << "the device search must beat the CPU scan";
    }
}

}  // namespace
}  // namespace alphashape::match
