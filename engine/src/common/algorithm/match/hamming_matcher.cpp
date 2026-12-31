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
#include "common/algorithm/match/hamming_kernels.hpp"

#if defined(ALPHASHAPE_HAVE_OPENMP)
#include <omp.h>
#endif

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define ALPHASHAPE_MATCH_SSE2 1
#elif defined(__ARM_NEON) || defined(_M_ARM64)
#include <arm_neon.h>
#define ALPHASHAPE_MATCH_NEON 1
#endif

namespace alphashape::match {
namespace {

// A 63-byte descriptor is 504 bits; we pack it into 8 64-bit words (512 bits)
// with the final byte zero-padded. Packing happens once per match_descriptors
// call, never per comparison.
constexpr std::size_t kWords = 8;
constexpr std::size_t kBufferBytes = kWords * 8;  // 64 bytes, one pad byte

using Packed = std::array<std::uint64_t, kWords>;

// Keys per cache tile of the brute-force scan: 256 keys are 16 KiB, and the
// matching column state is 3 KiB.
constexpr std::size_t kKeyTile = 256;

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
    std::uint16_t distance = 0;
    hamming_row(x.data(), y.data(), 1, &distance);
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

/// Running two smallest distances of one query (a row) or one key (a column),
/// with the index of the smallest. Candidates must arrive in ascending index
/// order; the best is replaced only on a strictly smaller distance, so at equal
/// distance the lowest index wins.
struct Nearest {
    int best = std::numeric_limits<int>::max();
    int second = std::numeric_limits<int>::max();
    std::uint32_t index = 0;

    void add(int d, std::uint32_t candidate) {
        if (d < best) {
            second = best;
            best = d;
            index = candidate;
        } else if (d < second) {
            second = d;
        }
    }
};

/// Merge `later` (candidates all with higher indices) into `earlier`; the
/// result equals feeding both streams, in order, through add().
void merge_nearest(Nearest& earlier, const Nearest& later) {
    if (later.best < earlier.best) {
        earlier.second = std::min(later.second, earlier.best);
        earlier.best = later.best;
        earlier.index = later.index;
    } else {
        earlier.second = std::min(earlier.second, later.best);
    }
}

// Distances never exceed 512, so the scan keeps them in signed 16-bit lanes with
// a "no distance yet" sentinel far above any real one.
constexpr std::int16_t kNoDistance = 0x7FFF;
constexpr std::size_t kBlock = 16;  // lanes tested at once; kKeyTile is a multiple

/// True when d[k] < limit[k] for some k in [0, kBlock).
inline bool any_less(const std::int16_t* d, const std::int16_t* limit) {
#if defined(ALPHASHAPE_MATCH_SSE2)
    const __m128i lo = _mm_cmpgt_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(limit)),
                                       _mm_loadu_si128(reinterpret_cast<const __m128i*>(d)));
    const __m128i hi = _mm_cmpgt_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(limit + 8)),
                                       _mm_loadu_si128(reinterpret_cast<const __m128i*>(d + 8)));
    return _mm_movemask_epi8(_mm_or_si128(lo, hi)) != 0;
#elif defined(ALPHASHAPE_MATCH_NEON)
    const uint16x8_t lo = vcltq_s16(vld1q_s16(d), vld1q_s16(limit));
    const uint16x8_t hi = vcltq_s16(vld1q_s16(d + 8), vld1q_s16(limit + 8));
    return vmaxvq_u16(vorrq_u16(lo, hi)) != 0;
#else
    bool any = false;
    for (std::size_t k = 0; k < kBlock; ++k) any = any || d[k] < limit[k];
    return any;
#endif
}

/// True when d[k] < limit for some k in [0, kBlock).
inline bool any_less(const std::int16_t* d, std::int16_t limit) {
#if defined(ALPHASHAPE_MATCH_SSE2)
    const __m128i bound = _mm_set1_epi16(limit);
    const __m128i lo = _mm_cmpgt_epi16(bound, _mm_loadu_si128(reinterpret_cast<const __m128i*>(d)));
    const __m128i hi =
        _mm_cmpgt_epi16(bound, _mm_loadu_si128(reinterpret_cast<const __m128i*>(d + 8)));
    return _mm_movemask_epi8(_mm_or_si128(lo, hi)) != 0;
#elif defined(ALPHASHAPE_MATCH_NEON)
    const int16x8_t bound = vdupq_n_s16(limit);
    const uint16x8_t lo = vcltq_s16(vld1q_s16(d), bound);
    const uint16x8_t hi = vcltq_s16(vld1q_s16(d + 8), bound);
    return vmaxvq_u16(vorrq_u16(lo, hi)) != 0;
#else
    bool any = false;
    for (std::size_t k = 0; k < kBlock; ++k) any = any || d[k] < limit;
    return any;
#endif
}

/// One thread's running two smallest distances per key (a column), as separate
/// arrays so a block of columns can be tested against its distances at once.
/// Padded to whole blocks; padding lanes only ever see kNoDistance.
struct ColumnState {
    std::vector<std::int16_t> best;
    std::vector<std::int16_t> second;
    std::vector<std::uint32_t> index;

    void reset(std::size_t cols) {
        const std::size_t padded = (cols + kBlock - 1) / kBlock * kBlock;
        best.assign(padded, kNoDistance);
        second.assign(padded, kNoDistance);
        index.assign(padded, 0);
    }
    Nearest get(std::size_t j) const {
        Nearest n;
        if (best[j] != kNoDistance) n.best = best[j];
        if (second[j] != kNoDistance) n.second = second[j];
        n.index = index[j];
        return n;
    }
};

/// Matches from per-query 2-NN results, in query order.
std::vector<KeypointMatch> accepted_matches(const std::vector<Nearest>& nearest,
                                            const MatchOptions& options) {
    std::vector<KeypointMatch> result;
    result.reserve(nearest.size());
    for (std::size_t i = 0; i < nearest.size(); ++i) {
        if (passes_ratio(nearest[i].best, nearest[i].second, options)) {
            result.push_back(KeypointMatch{static_cast<std::uint32_t>(i), nearest[i].index});
        }
    }
    return result;
}

/// Exact 2-NN search of every descriptor in `a` against `b` (rows) and, when
/// `reverse` is requested, of every descriptor in `b` against `a` (columns of
/// the same distance matrix), in a single pass: each distance is computed once
/// and feeds both its row and its column. Queries are split into contiguous
/// chunks, one per thread; each thread keeps its own column state, and the
/// chunks are merged in ascending order, so the result (including the
/// lowest-index tie rule in both directions) is identical to scanning each
/// direction on its own and independent of the thread count.
void two_nearest_both(const std::vector<Packed>& a, const std::vector<Packed>& b, bool reverse,
                      std::vector<Nearest>& forward, std::vector<Nearest>& backward) {
    const std::size_t rows = a.size();
    const std::size_t cols = b.size();
    forward.assign(rows, Nearest{});
    if (reverse) backward.assign(cols, Nearest{});

    // Packed is a std::array of 8 words, so a vector of them is contiguous.
    const std::uint64_t* keys = b.empty() ? nullptr : b.front().data();

    int team = 1;
#if defined(ALPHASHAPE_HAVE_OPENMP)
    // Inside an enclosing parallel region (the per-pair loop of MatchPhotos)
    // the inner region would run its chunks one after another on this thread;
    // a single chunk gives the same result without the per-chunk column state
    // and the merge.
    team = omp_in_parallel() != 0 ? 1 : std::max(1, omp_get_max_threads());
#endif
    if (static_cast<std::size_t>(team) > rows) team = static_cast<int>(rows);
    std::vector<ColumnState> column_state(reverse ? static_cast<std::size_t>(team) : 0);

#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static, 1) num_threads(team)
#endif
    for (int t = 0; t < team; ++t) {
        const std::size_t first = rows * static_cast<std::size_t>(t) / static_cast<std::size_t>(team);
        const std::size_t last =
            rows * static_cast<std::size_t>(t + 1) / static_cast<std::size_t>(team);
        std::vector<std::uint16_t> distance_storage(kKeyTile, static_cast<std::uint16_t>(kNoDistance));
        std::uint16_t* const distances = distance_storage.data();
        const std::int16_t* const lanes = reinterpret_cast<const std::int16_t*>(distances);
        ColumnState* columns = nullptr;
        if (reverse) {
            column_state[static_cast<std::size_t>(t)].reset(cols);
            columns = &column_state[static_cast<std::size_t>(t)];
        }
        // Key-blocked scan: a tile of keys (and its column state) stays in the
        // L1 cache while every query of the chunk runs over it. Tiles ascend
        // and each row's running state carries across them, so every row and
        // every column still sees its candidates in ascending index order.
        // Within a tile, 16 distances are tested against the running second
        // best at once; a block with no distance below it changes nothing (a
        // candidate must beat the second best to matter), so it is skipped, and
        // any other block goes through the exact update in index order.
        for (std::size_t tile = 0; tile < cols; tile += kKeyTile) {
            const std::size_t count = std::min(kKeyTile, cols - tile);
            const std::size_t blocks = (count + kBlock - 1) / kBlock;
            const std::uint64_t* tile_keys = keys + tile * kWords;
            // Lanes past the last key must never look like a candidate.
            for (std::size_t j = count; j < blocks * kBlock; ++j) {
                distances[j] = static_cast<std::uint16_t>(kNoDistance);
            }
            const std::uint32_t base = static_cast<std::uint32_t>(tile);
            for (std::size_t i = first; i < last; ++i) {
                hamming_row(a[i].data(), tile_keys, count, distances);
                Nearest row = forward[i];
                for (std::size_t blk = 0; blk < blocks; ++blk) {
                    const std::size_t lo = blk * kBlock;
                    const std::int16_t limit = static_cast<std::int16_t>(
                        std::min<int>(row.second, kNoDistance));
                    if (!any_less(lanes + lo, limit)) continue;
                    const std::size_t hi = std::min(count, lo + kBlock);
                    for (std::size_t j = lo; j < hi; ++j) {
                        row.add(lanes[j], base + static_cast<std::uint32_t>(j));
                    }
                }
                forward[i] = row;
                if (columns == nullptr) continue;
                const std::uint32_t query = static_cast<std::uint32_t>(i);
                std::int16_t* const best = columns->best.data() + tile;
                std::int16_t* const second = columns->second.data() + tile;
                std::uint32_t* const index = columns->index.data() + tile;
                for (std::size_t blk = 0; blk < blocks; ++blk) {
                    const std::size_t lo = blk * kBlock;
                    if (!any_less(lanes + lo, second + lo)) continue;
                    const std::size_t hi = std::min(count, lo + kBlock);
                    for (std::size_t j = lo; j < hi; ++j) {
                        const std::int16_t d = lanes[j];
                        if (d < best[j]) {
                            second[j] = best[j];
                            best[j] = d;
                            index[j] = query;
                        } else if (d < second[j]) {
                            second[j] = d;
                        }
                    }
                }
            }
        }
    }

    if (reverse) {
        // Chunks hold ascending, disjoint query ranges, so merging in chunk
        // order reproduces a single ascending scan.
        for (std::size_t t = 0; t < column_state.size(); ++t) {
            for (std::size_t j = 0; j < cols; ++j) {
                if (t == 0) {
                    backward[j] = column_state[0].get(j);
                } else {
                    merge_nearest(backward[j], column_state[t].get(j));
                }
            }
        }
    }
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

    // One pass over the distance matrix feeds the forward search and, with
    // cross-check on, the reverse one. A side with fewer than two candidates
    // has no second-best distance and never matches.
    std::vector<Nearest> forward_nearest;
    std::vector<Nearest> reverse_nearest;
    two_nearest_both(packed_a, packed_b, options.cross_check, forward_nearest, reverse_nearest);

    std::vector<KeypointMatch> forward;
    if (b.size() >= 2) forward = accepted_matches(forward_nearest, options);
    if (!options.cross_check) return forward;

    // Cross-check: keep only the forward matches whose reverse entry (b->a under
    // the same rule) is the exact mutual pair.
    std::vector<KeypointMatch> reverse;
    if (a.size() >= 2) reverse = accepted_matches(reverse_nearest, options);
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
