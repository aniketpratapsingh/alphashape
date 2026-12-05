#pragma once

// Approximate nearest-neighbour indices over binary (Hamming) descriptors.
//
// Brute-force 2-NN costs O(N) per query; for the tens of thousands of keypoints
// a full-resolution photo yields that dominates matching. Two published
// structures are provided (Muja & Lowe 2014, "Scalable Nearest Neighbor
// Algorithms for High Dimensional Data"): a family of randomised k-d trees
// searched with one shared priority queue under a fixed leaf budget, and a
// multi-table hash index for binary codes. An exact brute-force index with the
// same interface backs small sets and serves as the reference.
//
// An index is immutable after construction and safe to query from many threads.

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "common/core/types.hpp"

namespace alphashape::match {

struct TreeOptions {
    int trees = 8;                 ///< randomised k-d trees (RKDTree)
    int checks = 256;              ///< candidate leaves expanded per query (RKDTree); HCTree
                                   ///< examines at most 4 * checks bucket entries
    int hc_tables = 8;             ///< HCTree hash tables
    int hc_bits = 16;              ///< bits per hash key (clamped to [1, 20])
    std::uint64_t seed = 0x5eed;   ///< seeds every random choice made while building
};

/// Set-size thresholds used by build_default().
inline constexpr std::size_t kBruteForceMaxKeys = 2048;
inline constexpr std::size_t kHcTreeMaxKeys = 100000;

class DescriptorIndex {
public:
    virtual ~DescriptorIndex() = default;

    /// Indices of the nearest and second-nearest stored descriptors (distinct
    /// indices, ordered by Hamming distance then by index). Either is -1 when no
    /// such candidate exists; with fewer than two stored descriptors both are -1.
    virtual void knn2(const Descriptor& query, int& best, int& second) const = 0;

    /// "bruteforce", "kdtree", "rkdtree" or "hctree".
    virtual const char* kind() const = 0;
};

/// Single randomised k-d tree (the RKDTree machinery with one tree).
std::unique_ptr<DescriptorIndex> build_kdtree(const std::vector<Descriptor>& descriptors,
                                              const TreeOptions& options);
/// `options.trees` randomised k-d trees searched with a shared priority queue.
std::unique_ptr<DescriptorIndex> build_rkdtree(const std::vector<Descriptor>& descriptors,
                                               const TreeOptions& options);
/// `options.hc_tables` hash tables over `options.hc_bits`-bit sampled keys.
std::unique_ptr<DescriptorIndex> build_hctree(const std::vector<Descriptor>& descriptors,
                                              const TreeOptions& options);
/// Exact linear scan; ties resolve to the lowest index.
std::unique_ptr<DescriptorIndex> build_bruteforce(const std::vector<Descriptor>& descriptors);
/// Chooses by size: <= 2048 keys brute force, <= 100000 HCTree, above RKDTree.
std::unique_ptr<DescriptorIndex> build_default(const std::vector<Descriptor>& descriptors,
                                               const TreeOptions& options);

namespace detail {

// 63 descriptor bytes zero-padded to 8 little-endian 64-bit words.
constexpr std::size_t kIndexWords = 8;
using PackedDescriptor = std::array<std::uint64_t, kIndexWords>;

inline PackedDescriptor pack_descriptor(const Descriptor& descriptor) {
    std::array<std::uint8_t, kIndexWords * 8> buffer{};
    std::memcpy(buffer.data(), descriptor.bytes.data(), Descriptor::kBytes);
    PackedDescriptor words{};
    std::memcpy(words.data(), buffer.data(), buffer.size());
    return words;
}

inline int packed_distance(const PackedDescriptor& x, const PackedDescriptor& y) {
    int distance = 0;
    for (std::size_t word = 0; word < kIndexWords; ++word) {
        distance += std::popcount(x[word] ^ y[word]);
    }
    return distance;
}

/// Seeded splitmix64 stream (Steele, Lea, Flood 2014): portable and cheap.
class SplitMix64 {
public:
    explicit SplitMix64(std::uint64_t seed) : state_(seed) {}
    std::uint64_t next() {
        state_ += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    /// Value in [0, bound); the tiny modulo bias is irrelevant for tree shapes.
    std::uint32_t below(std::uint32_t bound) {
        return static_cast<std::uint32_t>(next() % bound);
    }

private:
    std::uint64_t state_;
};

/// Running two best candidates ordered by (distance, index). Offering an index
/// more than once is harmless: a candidate that was displaced from the top two
/// can never re-enter, and one still inside is ignored.
struct Top2 {
    int best = -1;
    int second = -1;
    int best_distance = 0;
    int second_distance = 0;

    static bool before(int d, int i, int other_d, int other_i) {
        return other_i < 0 || d < other_d || (d == other_d && i < other_i);
    }
    void offer(int distance, int index) {
        if (index == best || index == second) return;
        if (before(distance, index, best_distance, best)) {
            second = best;
            second_distance = best_distance;
            best = index;
            best_distance = distance;
        } else if (before(distance, index, second_distance, second)) {
            second = index;
            second_distance = distance;
        }
    }
};

/// Implemented in rkdtree.cpp / hctree.cpp.
std::unique_ptr<DescriptorIndex> make_rkdtree(const std::vector<Descriptor>& descriptors,
                                              int trees, const TreeOptions& options,
                                              const char* kind);
std::unique_ptr<DescriptorIndex> make_hctree(const std::vector<Descriptor>& descriptors,
                                             const TreeOptions& options);

}  // namespace detail
}  // namespace alphashape::match
