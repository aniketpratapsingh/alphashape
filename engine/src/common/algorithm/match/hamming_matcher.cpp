#include "common/algorithm/match/hamming_matcher.hpp"

#include <algorithm>
#include <array>
#include <bit>          // std::popcount
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <unordered_set>
#include <vector>

#include "common/algorithm/match/hamming_gpu.hpp"

#if defined(ALPHASHAPE_HAVE_OPENMP)
#include <omp.h>
#endif

namespace alphashape::match {
namespace {

// A 63-byte descriptor is 504 bits; we pack it into 8 64-bit words (512 bits)
// with the final byte zero-padded. Packing happens once per match_descriptors
// call, never per comparison.
constexpr std::size_t kWords = 8;
constexpr std::size_t kBufferBytes = kWords * 8;  // 64 bytes, one pad byte

using Packed = std::array<std::uint64_t, kWords>;

Packed pack(const Descriptor& descriptor) {
    // Copy the 63 stored bytes into a 64-byte zeroed buffer so the trailing
    // byte is 0, then reinterpret as 8 little-endian words. The buffer is
    // byte-aligned, so no aliasing or alignment assumptions are made.
    std::array<std::uint8_t, kBufferBytes> buffer{};
    std::memcpy(buffer.data(), descriptor.bytes.data(), Descriptor::kBytes);
    Packed words{};
    std::memcpy(words.data(), buffer.data(), buffer.size());
    return words;
}

int hamming_packed(const Packed& x, const Packed& y) {
    int distance = 0;
    for (std::size_t word = 0; word < kWords; ++word) {
        distance += std::popcount(x[word] ^ y[word]);
    }
    return distance;
}

/// Lowe's ratio test plus the optional absolute cap, shared by the CPU scan and
/// the device path so both accept exactly the same candidates. Integer
/// distances, evaluated as floats per Lowe 2004. If the second best is 0 the
/// best is also 0 and the strict inequality fails.
bool passes_ratio(int best, int second, const MatchOptions& options) {
    const bool ratio_ok = static_cast<float>(best) < options.ratio * static_cast<float>(second);
    const bool cap_ok = options.max_distance <= 0 || best <= options.max_distance;
    return ratio_ok && cap_ok;
}

/// Matches from per-query 2-NN results computed on the device. `key_count` is the
/// size of the searched set; fewer than two keys never match, as on the CPU.
std::vector<KeypointMatch> matches_from_nearest(const std::vector<TwoNearest>& nearest,
                                                std::size_t key_count,
                                                const MatchOptions& options) {
    std::vector<KeypointMatch> result;
    if (nearest.empty() || key_count < 2) return result;
    result.reserve(nearest.size());
    for (std::size_t i = 0; i < nearest.size(); ++i) {
        if (passes_ratio(nearest[i].best, nearest[i].second, options)) {
            result.push_back(KeypointMatch{static_cast<std::uint32_t>(i), nearest[i].index});
        }
    }
    return result;
}

/// 2-nearest-neighbour search of every descriptor in `a` against `b`, applying
/// the ratio test and the optional absolute cap. Each query yields at most one
/// match, so the result (ordered by index_a) is already sorted.
///
/// Tie-breaking: candidates are scanned in ascending index order and the best
/// is replaced only on a strictly smaller distance, so at equal distance the
/// lowest index wins. Parallelised over queries; the per-query outputs are
/// combined in index order, making the result independent of thread count.
std::vector<KeypointMatch> ratio_matches(const std::vector<Packed>& a,
                                         const std::vector<Packed>& b,
                                         const MatchOptions& options) {
    std::vector<KeypointMatch> result;
    // Fewer than two candidates in b means there is no second-best distance and
    // the ratio test cannot be evaluated, so nothing matches.
    if (a.empty() || b.size() < 2) return result;

    std::vector<char> accepted(a.size(), 0);
    std::vector<std::uint32_t> partner(a.size(), 0);

#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t query = 0; query < static_cast<std::ptrdiff_t>(a.size()); ++query) {
        const std::size_t i = static_cast<std::size_t>(query);
        int best = std::numeric_limits<int>::max();
        int second = std::numeric_limits<int>::max();
        std::uint32_t best_index = 0;
        for (std::size_t j = 0; j < b.size(); ++j) {
            const int d = hamming_packed(a[i], b[j]);
            if (d < best) {
                second = best;
                best = d;
                best_index = static_cast<std::uint32_t>(j);
            } else if (d < second) {
                second = d;
            }
        }
        if (passes_ratio(best, second, options)) {
            accepted[i] = 1;
            partner[i] = best_index;
        }
    }

    result.reserve(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (accepted[i] != 0) {
            result.push_back(KeypointMatch{static_cast<std::uint32_t>(i), partner[i]});
        }
    }
    return result;
}

std::uint64_t key(std::uint32_t first, std::uint32_t second) {
    return (static_cast<std::uint64_t>(first) << 32) | static_cast<std::uint64_t>(second);
}

/// Forward matches whose reverse entry is the exact mutual pair (index_a of a
/// reverse match indexes into b, its index_b into a).
std::vector<KeypointMatch> mutual_matches(const std::vector<KeypointMatch>& forward,
                                          const std::vector<KeypointMatch>& reverse) {
    std::unordered_set<std::uint64_t> reverse_keys;
    reverse_keys.reserve(reverse.size() * 2);
    for (const KeypointMatch& match : reverse) {
        reverse_keys.insert(key(match.index_a, match.index_b));
    }
    std::vector<KeypointMatch> mutual;
    mutual.reserve(forward.size());
    for (const KeypointMatch& match : forward) {
        if (reverse_keys.contains(key(match.index_b, match.index_a))) {
            mutual.push_back(match);
        }
    }
    return mutual;
}

/// ratio_matches() with the candidate search delegated to an index. Distances
/// are recomputed exactly for the two returned candidates, so the acceptance
/// rule is identical; only the candidates may differ for approximate indices.
std::vector<KeypointMatch> ratio_matches_indexed(const std::vector<Descriptor>& queries,
                                                 const std::vector<Descriptor>& keys,
                                                 const DescriptorIndex& index,
                                                 const MatchOptions& options) {
    std::vector<KeypointMatch> result;
    if (queries.empty() || keys.size() < 2) return result;

    std::vector<char> accepted(queries.size(), 0);
    std::vector<std::uint32_t> partner(queries.size(), 0);

#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t query = 0; query < static_cast<std::ptrdiff_t>(queries.size()); ++query) {
        const std::size_t i = static_cast<std::size_t>(query);
        int best = -1;
        int second = -1;
        index.knn2(queries[i], best, second);
        if (best < 0 || second < 0) continue;
        const int best_distance = hamming(queries[i], keys[static_cast<std::size_t>(best)]);
        const int second_distance = hamming(queries[i], keys[static_cast<std::size_t>(second)]);
        const bool ratio_ok =
            static_cast<float>(best_distance) < options.ratio * static_cast<float>(second_distance);
        const bool cap_ok = options.max_distance <= 0 || best_distance <= options.max_distance;
        if (ratio_ok && cap_ok) {
            accepted[i] = 1;
            partner[i] = static_cast<std::uint32_t>(best);
        }
    }

    result.reserve(queries.size());
    for (std::size_t i = 0; i < queries.size(); ++i) {
        if (accepted[i] != 0) {
            result.push_back(KeypointMatch{static_cast<std::uint32_t>(i), partner[i]});
        }
    }
    return result;
}

std::unique_ptr<DescriptorIndex> build_engine_index(const std::vector<Descriptor>& descriptors,
                                                    const MatchOptions& options) {
    TreeOptions tree;
    tree.checks = options.checks;
    tree.seed = options.seed;
    switch (options.engine) {
        case MatchEngine::KdTree: return build_kdtree(descriptors, tree);
        case MatchEngine::RkdTree: return build_rkdtree(descriptors, tree);
        case MatchEngine::HcTree: return build_hctree(descriptors, tree);
        case MatchEngine::BruteForce: return build_bruteforce(descriptors);
        case MatchEngine::Auto: break;
    }
    return build_default(descriptors, tree);
}

}  // namespace

const char* match_engine_name(MatchEngine engine) {
    switch (engine) {
        case MatchEngine::Auto: return "auto";
        case MatchEngine::BruteForce: return "bruteforce";
        case MatchEngine::KdTree: return "kdtree";
        case MatchEngine::RkdTree: return "rkdtree";
        case MatchEngine::HcTree: return "hctree";
    }
    return "auto";
}

bool parse_match_engine(std::string_view name, MatchEngine& out) {
    for (MatchEngine engine : {MatchEngine::Auto, MatchEngine::BruteForce, MatchEngine::KdTree,
                               MatchEngine::RkdTree, MatchEngine::HcTree}) {
        if (name == match_engine_name(engine)) {
            out = engine;
            return true;
        }
    }
    return false;
}

int hamming(const Descriptor& x, const Descriptor& y) {
    return hamming_packed(pack(x), pack(y));
}

std::vector<KeypointMatch> match_descriptors(const std::vector<Descriptor>& a,
                                             const std::vector<Descriptor>& b,
                                             const MatchOptions& options) {
    if (a.empty() || b.empty()) return {};

    // Indexed path: any explicit tree engine, or Auto once a set is too large
    // for a linear scan to be cheap. Everything else is the exact scan below.
    const bool small_sets = b.size() <= kBruteForceMaxKeys &&
                            (!options.cross_check || a.size() <= kBruteForceMaxKeys);
    const bool use_index = options.engine != MatchEngine::BruteForce &&
                           !(options.engine == MatchEngine::Auto && small_sets);
    if (use_index) {
        const std::unique_ptr<DescriptorIndex> index_b = build_engine_index(b, options);
        if (!options.cross_check) {
            return ratio_matches_indexed(a, b, *index_b, options);
        }
        const std::unique_ptr<DescriptorIndex> index_a = build_engine_index(a, options);
        return match_descriptors(a, *index_a, b, *index_b, options);
    }

    // Exact brute force on the device when the sets are large enough to pay for
    // it; the result is identical to the CPU scan below (same tie rule, same
    // ratio test), and any device failure falls through to the CPU.
    if (hamming_gpu_worthwhile(a.size(), b.size())) {
        std::vector<TwoNearest> forward_nearest;
        std::vector<TwoNearest> reverse_nearest;
        if (hamming_two_nearest_device(a, b, options.cross_check, forward_nearest,
                                       reverse_nearest)) {
            std::vector<KeypointMatch> forward_matches =
                matches_from_nearest(forward_nearest, b.size(), options);
            if (!options.cross_check) return forward_matches;
            return mutual_matches(forward_matches,
                                  matches_from_nearest(reverse_nearest, a.size(), options));
        }
    }

    std::vector<Packed> packed_a;
    packed_a.reserve(a.size());
    for (const Descriptor& descriptor : a) packed_a.push_back(pack(descriptor));
    std::vector<Packed> packed_b;
    packed_b.reserve(b.size());
    for (const Descriptor& descriptor : b) packed_b.push_back(pack(descriptor));

    std::vector<KeypointMatch> forward = ratio_matches(packed_a, packed_b, options);
    if (!options.cross_check) return forward;

    // Cross-check: match b->a under the same rule and keep only the forward
    // matches whose reverse entry is the exact mutual pair.
    const std::vector<KeypointMatch> reverse = ratio_matches(packed_b, packed_a, options);
    return mutual_matches(forward, reverse);
}

std::vector<KeypointMatch> match_descriptors(const std::vector<Descriptor>& a,
                                             const DescriptorIndex& index_a,
                                             const std::vector<Descriptor>& b,
                                             const DescriptorIndex& index_b,
                                             const MatchOptions& options) {
    if (a.empty() || b.empty()) return {};
    const std::vector<KeypointMatch> forward = ratio_matches_indexed(a, b, index_b, options);
    if (!options.cross_check) return forward;
    const std::vector<KeypointMatch> reverse = ratio_matches_indexed(b, a, index_a, options);
    return mutual_matches(forward, reverse);
}

}  // namespace alphashape::match
