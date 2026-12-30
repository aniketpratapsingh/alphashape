#pragma once

// Hamming-distance row kernels for the brute-force matcher, with runtime CPU
// dispatch. Every kernel returns exactly the same integers (popcount of the
// XOR of two 512-bit packed descriptors), so which one runs never changes a
// match list. The build baseline is not raised: the wider kernels are compiled
// with per-function target attributes and chosen after probing the CPU.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace alphashape::match {

/// Instruction-set tiers, ordered from the portable fallback upwards.
enum class HammingIsa {
    Scalar,  ///< std::popcount, whatever the compiler baseline lowers it to
    Popcnt,  ///< x86-64 hardware popcnt
    Avx2,    ///< x86-64 AVX2 byte-LUT popcount
    Neon,    ///< arm64 vcnt
};

const char* hamming_isa_name(HammingIsa isa);

/// Tiers this CPU can run, always starting with Scalar.
std::vector<HammingIsa> hamming_available_isas();

/// The tier currently in use: the best available one unless capped.
HammingIsa hamming_active_isa();

/// Restrict dispatch to at most `isa` (Scalar forces the portable path). A
/// tier the CPU cannot run falls back to the best available one at or below it
/// in the same family. Returns the previous cap. Test hook; not thread-safe
/// against concurrent matching.
HammingIsa hamming_set_isa_cap(HammingIsa isa);

/// Word layout of a packed descriptor: 8 little-endian 64-bit words.
inline constexpr std::size_t kHammingWords = 8;

/// out[j] = hamming(query, keys[j]) for j in [0, count). `query` and each key
/// point at kHammingWords uint64 words (keys contiguous, stride kHammingWords).
void hamming_row(const std::uint64_t* query, const std::uint64_t* keys, std::size_t count,
                 std::uint16_t* out);

/// Same as hamming_row() on a specific tier (which must be available).
void hamming_row_isa(HammingIsa isa, const std::uint64_t* query, const std::uint64_t* keys,
                     std::size_t count, std::uint16_t* out);

}  // namespace alphashape::match
