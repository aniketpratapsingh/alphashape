#pragma once

// GPU brute-force 2-nearest-neighbour search in Hamming space (Vulkan compute).
//
// The device computes, for every query, the best and second-best candidate
// distance and the best index, with exactly the tie rule of the CPU scan in
// hamming_matcher.cpp (ascending candidate order, the best is replaced only on a
// strictly smaller distance, so the lowest index wins a tie and an equal
// distance becomes the second best). The ratio test, the absolute cap, the
// cross-check and the ordering of the result stay on the CPU, so the matches are
// identical to the CPU brute-force matcher's. This path serves only the exact
// brute-force engine; the tree indices never use it.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/core/types.hpp"

namespace alphashape::match {

/// Most descriptors on either side the device path accepts; larger sets run on
/// the CPU.
inline constexpr std::size_t kHammingGpuMaxDescriptors = 400000;

/// Nearest and second-nearest candidate of one query. `index` is the lowest
/// index among candidates at the best distance; `second` equals `best` when two
/// candidates tie for it.
struct TwoNearest {
    std::uint32_t index = 0;
    std::int32_t best = 0;
    std::int32_t second = 0;
};

/// True when the device path can serve a search of `queries` descriptors against
/// `keys` descriptors: the GPU layer is available and enabled, both sides hold at
/// least two descriptors (a smaller set has no second neighbour) and neither
/// exceeds kHammingGpuMaxDescriptors.
bool hamming_gpu_supported(std::size_t queries, std::size_t keys);

/// hamming_gpu_supported() and the search is large enough (queries * keys at
/// least hamming_gpu_min_pairs()) for the device to beat the CPU scan once
/// pipeline start-up and transfers are paid. A software Vulkan driver (a CPU
/// implementation) is never worthwhile while the threshold is at its default.
bool hamming_gpu_worthwhile(std::size_t queries, std::size_t keys);

/// Smallest queries * keys product the matcher sends to the device. Defaults to
/// 2048 * 2048. Returns the previous value; tests lower it to exercise small sets.
std::uint64_t hamming_gpu_set_min_pairs(std::uint64_t pairs);
std::uint64_t hamming_gpu_min_pairs();

/// Runs the search of `a` against `b` (into `forward`) and, when `both` is set,
/// of `b` against `a` (into `reverse`) on the device, packing each side once.
/// Returns false -- leaving the outputs unspecified -- when the device path did
/// not produce a result (unsupported size, layer unavailable or disabled, or a
/// device failure, which gpu::failure_count() counts); the caller then runs the
/// CPU scan.
bool hamming_two_nearest_device(const std::vector<Descriptor>& a, const std::vector<Descriptor>& b,
                                bool both, std::vector<TwoNearest>& forward,
                                std::vector<TwoNearest>& reverse);

/// Test hook: the next device search fails once, is absorbed by the fallback and
/// counted by gpu::failure_count().
void hamming_gpu_force_failure(bool value);

/// Number of device searches completed since process start (test hook).
std::uint64_t hamming_gpu_run_count();

}  // namespace alphashape::match
