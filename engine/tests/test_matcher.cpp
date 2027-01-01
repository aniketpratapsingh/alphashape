// Tests for the Hamming brute-force matcher: synthetic descriptors from a
// deterministic RNG, the ratio test, cross-check, the absolute cap, known-byte
// distance, and thread-count determinism.

#include <algorithm>
#include <array>
#include <cstring>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <unordered_set>
#include <cstdint>
#include <random>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include "base/utils/portable_rng.hpp"
#include "common/algorithm/match/hamming_gpu.hpp"
#include "common/algorithm/match/hamming_kernels.hpp"
#include "common/algorithm/match/hamming_matcher.hpp"

#if defined(ALPHASHAPE_HAVE_OPENMP)
#include <omp.h>
#endif

namespace alphashape::match {
namespace {

Descriptor make_descriptor(std::mt19937& rng) {
    Descriptor descriptor;
    for (std::uint8_t& byte : descriptor.bytes) {
        byte = static_cast<std::uint8_t>(rng() & 0xFFU);
    }
    return descriptor;
}

/// Flip `bits` distinct bits in a descriptor, leaving it close to the original.
Descriptor flip_bits(const Descriptor& source, int bits, std::mt19937& rng) {
    Descriptor result = source;
    std::set<int> flipped;
    while (static_cast<int>(flipped.size()) < bits) {
        const int bit = static_cast<int>(rng() % (Descriptor::kBytes * 8));
        if (!flipped.insert(bit).second) continue;
        const std::size_t byte = static_cast<std::size_t>(bit) / 8;
        const int offset = bit % 8;
        result.bytes[byte] = static_cast<std::uint8_t>(result.bytes[byte] ^ (1U << offset));
    }
    return result;
}

// --------------------------------------------------------------------------

TEST(MatcherHashing, KnownBytes) {
    Descriptor zero;  // all zero
    Descriptor ones;
    ones.bytes.fill(0xFFU);

    EXPECT_EQ(hamming(zero, zero), 0);
    EXPECT_EQ(hamming(zero, ones), static_cast<int>(Descriptor::kBytes * 8));

    Descriptor a;
    Descriptor b;
    b.bytes[0] = 0b10100001U;  // three differing bits
    EXPECT_EQ(hamming(a, b), 3);

    // A differing bit in the last (63rd) byte must be counted.
    Descriptor c;
    c.bytes[Descriptor::kBytes - 1] = 0b00000001U;
    EXPECT_EQ(hamming(a, c), 1);
}

TEST(MatcherRecall, PermutationWithFlips) {
    std::mt19937 rng(20261017U);
    constexpr int kCount = 500;
    constexpr int kDistractors = 200;

    std::vector<Descriptor> a;
    a.reserve(kCount);
    for (int i = 0; i < kCount; ++i) a.push_back(make_descriptor(rng));

    // b is a random permutation of a with <= 30 random bit flips per descriptor.
    std::vector<int> order(kCount);
    for (int i = 0; i < kCount; ++i) order[static_cast<std::size_t>(i)] = i;
    // Fisher-Yates through the portable index draw: std::shuffle's algorithm is
    // implementation-defined, so libc++ and libstdc++ permuted differently from
    // one seed and the recall figures came from different scenes.
    for (std::size_t i = order.size(); i > 1; --i) {
        const std::size_t j = alphashape::rng::index_below(rng, i);
        std::swap(order[i - 1], order[j]);
    }

    std::vector<Descriptor> b;
    b.reserve(kCount + kDistractors);
    std::vector<std::uint32_t> expected_partner(kCount, 0);
    for (int slot = 0; slot < kCount; ++slot) {
        const int source = order[static_cast<std::size_t>(slot)];
        const int flips = static_cast<int>(rng() % 31);  // 0..30
        b.push_back(flip_bits(a[static_cast<std::size_t>(source)], flips, rng));
        expected_partner[static_cast<std::size_t>(source)] = static_cast<std::uint32_t>(slot);
    }
    for (int i = 0; i < kDistractors; ++i) b.push_back(make_descriptor(rng));

    const std::vector<KeypointMatch> matches =
        match_descriptors(a, b, MatchOptions{.ratio = 0.8F, .cross_check = false, .max_distance = 0});

    int correct = 0;
    for (const KeypointMatch& match : matches) {
        ASSERT_LT(match.index_a, static_cast<std::uint32_t>(kCount));
        EXPECT_EQ(match.index_b, expected_partner[match.index_a])
            << "wrong match for query " << match.index_a;
        if (match.index_b == expected_partner[match.index_a]) ++correct;
    }
    const double recall = static_cast<double>(correct) / static_cast<double>(kCount);
    EXPECT_GT(recall, 0.95);

    // Cross-check must not remove true partners: for these well-separated
    // descriptors each true partner is the unique nearest both ways.
    const std::vector<KeypointMatch> checked =
        match_descriptors(a, b, MatchOptions{.ratio = 0.8F, .cross_check = true, .max_distance = 0});
    EXPECT_GE(checked.size(), static_cast<std::size_t>(correct));
    for (const KeypointMatch& match : checked) {
        EXPECT_EQ(match.index_b, expected_partner[match.index_a]);
    }
}

TEST(MatcherRatio, RejectsAmbiguousQuery) {
    Descriptor query;  // all zero
    Descriptor near_best;
    near_best.bytes[0] = 0x0FU;  // 4 bits set -> distance 4
    Descriptor near_second;
    near_second.bytes[0] = 0x1FU;  // 5 bits set -> distance 5; 4 < 0.8*5 = 4.0 is false

    const std::vector<Descriptor> a{query};
    const std::vector<Descriptor> b{near_best, near_second};
    EXPECT_TRUE(
        match_descriptors(a, b, MatchOptions{.ratio = 0.8F, .cross_check = false, .max_distance = 0})
            .empty());

    // A clearer gap passes: best 1, second 8 -> 1 < 6.4.
    Descriptor clear_best;
    clear_best.bytes[0] = 0x01U;  // distance 1
    Descriptor far_second;
    far_second.bytes[0] = 0xFFU;  // distance 8
    const std::vector<Descriptor> b2{clear_best, far_second};
    const std::vector<KeypointMatch> accepted =
        match_descriptors(a, b2, MatchOptions{.ratio = 0.8F, .cross_check = false, .max_distance = 0});
    ASSERT_EQ(accepted.size(), 1U);
    EXPECT_EQ(accepted[0].index_a, 0U);
    EXPECT_EQ(accepted[0].index_b, 0U);
}

TEST(MatcherRatio, SecondBestZeroFails) {
    // Both candidates are exact; best == second == 0, so best < ratio*second is
    // false and the query is rejected.
    const Descriptor identical;
    const std::vector<Descriptor> a{identical};
    const std::vector<Descriptor> b{identical, identical};
    EXPECT_TRUE(match_descriptors(a, b, MatchOptions{}).empty());
}

TEST(MatcherCrossCheck, RemovesNonMutual) {
    // Distances (byte 0 only):
    //   d(a0,b0)=2  d(a0,b1)=3
    //   d(a1,b0)=1  d(a1,b1)=2
    // Forward a->b: a0->b0 (2<0.8*3) and a1->b0 (1<0.8*2).
    // Reverse b->a: b0->a1 (1<0.8*2) and b1->a1 (2<0.8*3).
    // Cross-check drops a0->b0 (reverse picks a1, not a0) and keeps a1->b0.
    std::vector<Descriptor> a(2);
    std::vector<Descriptor> b(2);
    a[0].bytes[0] = 0x00U;
    a[1].bytes[0] = 0x02U;
    b[0].bytes[0] = 0x03U;
    b[1].bytes[0] = 0x07U;

    const std::vector<KeypointMatch> forward =
        match_descriptors(a, b, MatchOptions{.ratio = 0.8F, .cross_check = false, .max_distance = 0});
    EXPECT_EQ(forward.size(), 2U);

    const std::vector<KeypointMatch> checked =
        match_descriptors(a, b, MatchOptions{.ratio = 0.8F, .cross_check = true, .max_distance = 0});
    ASSERT_EQ(checked.size(), 1U);
    EXPECT_EQ(checked[0].index_a, 1U);
    EXPECT_EQ(checked[0].index_b, 0U);
}

TEST(MatcherMaxDistance, Rejects) {
    // query all-zero; b0 is 8 bits away and b1 is maximally far (504 bits), so
    // the query passes the ratio test (8 < 0.8*504) and matches b0.
    std::vector<Descriptor> a(1);
    std::vector<Descriptor> b(2);
    b[0].bytes[0] = 0xFFU;  // distance 8 from a0
    b[1].bytes.fill(0xFFU);  // distance 504 from a0

    MatchOptions options{.ratio = 0.8F, .cross_check = false, .max_distance = 0};
    const std::vector<KeypointMatch> uncapped = match_descriptors(a, b, options);
    ASSERT_EQ(uncapped.size(), 1U);
    EXPECT_EQ(uncapped[0].index_b, 0U);

    options.max_distance = 4;  // below the best distance of 8
    EXPECT_TRUE(match_descriptors(a, b, options).empty());

    options.max_distance = 8;  // exactly the best distance: still accepted
    EXPECT_EQ(match_descriptors(a, b, options).size(), 1U);
}

TEST(MatcherEdges, EmptyAndSingleCandidate) {
    std::mt19937 rng(11U);
    const std::vector<Descriptor> empty;
    std::vector<Descriptor> two{make_descriptor(rng), make_descriptor(rng)};

    EXPECT_TRUE(match_descriptors(empty, two, MatchOptions{}).empty());
    EXPECT_TRUE(match_descriptors(two, empty, MatchOptions{}).empty());
    EXPECT_TRUE(match_descriptors(empty, empty, MatchOptions{}).empty());

    // A single candidate in b gives no second-best distance, so no match.
    std::vector<Descriptor> one{make_descriptor(rng)};
    EXPECT_TRUE(match_descriptors(two, one, MatchOptions{}).empty());
    EXPECT_TRUE(match_descriptors(one, two, MatchOptions{}).empty());
}

TEST(MatcherDeterminism, ThreadCountIndependent) {
#if defined(ALPHASHAPE_HAVE_OPENMP)
    std::mt19937 rng(99U);
    constexpr int kCount = 1000;
    std::vector<Descriptor> a;
    for (int i = 0; i < kCount; ++i) a.push_back(make_descriptor(rng));
    std::vector<Descriptor> b;
    for (int i = 0; i < kCount; ++i) b.push_back(make_descriptor(rng));
    for (int i = 0; i < 200; ++i) {
        b.push_back(flip_bits(a[static_cast<std::size_t>(i)], 3, rng));
    }

    omp_set_num_threads(1);
    const std::vector<KeypointMatch> single = match_descriptors(a, b, MatchOptions{});
    omp_set_num_threads(4);
    const std::vector<KeypointMatch> multi = match_descriptors(a, b, MatchOptions{});
    EXPECT_EQ(single, multi);
#else
    GTEST_SKIP() << "OpenMP not available";
#endif
}

// ---------------------------------------------------------------------------
// Equivalence against the previous two-pass implementation, kept verbatim in
// spirit: independent bytewise popcount, a forward scan, a second full scan for
// the cross-check, and the same tie rule (lowest index wins at equal distance).

int reference_hamming(const Descriptor& x, const Descriptor& y) {
    int distance = 0;
    for (std::size_t i = 0; i < Descriptor::kBytes; ++i) {
        distance += std::popcount(static_cast<unsigned>(x.bytes[i] ^ y.bytes[i]));
    }
    return distance;
}

std::vector<KeypointMatch> reference_ratio_matches(const std::vector<Descriptor>& a,
                                                   const std::vector<Descriptor>& b,
                                                   const MatchOptions& options) {
    std::vector<KeypointMatch> result;
    if (a.empty() || b.size() < 2) return result;
    for (std::size_t i = 0; i < a.size(); ++i) {
        int best = std::numeric_limits<int>::max();
        int second = std::numeric_limits<int>::max();
        std::uint32_t best_index = 0;
        for (std::size_t j = 0; j < b.size(); ++j) {
            const int d = reference_hamming(a[i], b[j]);
            if (d < best) {
                second = best;
                best = d;
                best_index = static_cast<std::uint32_t>(j);
            } else if (d < second) {
                second = d;
            }
        }
        const bool ratio_ok = static_cast<float>(best) < options.ratio * static_cast<float>(second);
        const bool cap_ok = options.max_distance <= 0 || best <= options.max_distance;
        if (ratio_ok && cap_ok) {
            result.push_back(KeypointMatch{static_cast<std::uint32_t>(i), best_index});
        }
    }
    return result;
}

std::vector<KeypointMatch> reference_match_descriptors(const std::vector<Descriptor>& a,
                                                       const std::vector<Descriptor>& b,
                                                       const MatchOptions& options) {
    if (a.empty() || b.empty()) return {};
    const std::vector<KeypointMatch> forward = reference_ratio_matches(a, b, options);
    if (!options.cross_check) return forward;
    const std::vector<KeypointMatch> reverse = reference_ratio_matches(b, a, options);
    std::unordered_set<std::uint64_t> reverse_keys;
    for (const KeypointMatch& match : reverse) {
        reverse_keys.insert((static_cast<std::uint64_t>(match.index_a) << 32) | match.index_b);
    }
    std::vector<KeypointMatch> mutual;
    for (const KeypointMatch& match : forward) {
        if (reverse_keys.contains((static_cast<std::uint64_t>(match.index_b) << 32) |
                                  match.index_a)) {
            mutual.push_back(match);
        }
    }
    return mutual;
}

/// Restores the ISA cap, the thread count and the device threshold on exit.
class MatcherGuard {
public:
    MatcherGuard()
        : cap_(hamming_set_isa_cap(HammingIsa::Neon)),
          gpu_pairs_(hamming_gpu_set_min_pairs(std::numeric_limits<std::uint64_t>::max())) {
        hamming_set_isa_cap(cap_);
#if defined(ALPHASHAPE_HAVE_OPENMP)
        threads_ = omp_get_max_threads();
#endif
    }
    ~MatcherGuard() {
        hamming_set_isa_cap(cap_);
        hamming_gpu_set_min_pairs(gpu_pairs_);
#if defined(ALPHASHAPE_HAVE_OPENMP)
        omp_set_num_threads(threads_);
#endif
    }
    MatcherGuard(const MatcherGuard&) = delete;
    MatcherGuard& operator=(const MatcherGuard&) = delete;

private:
    HammingIsa cap_;
    std::uint64_t gpu_pairs_;
    int threads_ = 1;
};

/// A descriptor set that produces many exact distance ties: descriptors are
/// drawn from a small pool, and most carry only a few set bits.
std::vector<Descriptor> tie_heavy_set(std::size_t count, std::mt19937& rng) {
    std::vector<Descriptor> pool;
    const std::size_t pool_size = 1 + rng() % 6;
    for (std::size_t i = 0; i < pool_size; ++i) {
        Descriptor d;
        const int bits = static_cast<int>(rng() % 6);
        for (int k = 0; k < bits; ++k) {
            const std::size_t bit = rng() % (Descriptor::kBytes * 8);
            d.bytes[bit / 8] = static_cast<std::uint8_t>(d.bytes[bit / 8] | (1U << (bit % 8)));
        }
        pool.push_back(d);
    }
    std::vector<Descriptor> set;
    for (std::size_t i = 0; i < count; ++i) {
        Descriptor d = pool[rng() % pool.size()];
        if (rng() % 3 == 0) {
            const std::size_t bit = rng() % (Descriptor::kBytes * 8);
            d.bytes[bit / 8] = static_cast<std::uint8_t>(d.bytes[bit / 8] ^ (1U << (bit % 8)));
        }
        set.push_back(d);
    }
    return set;
}

TEST(MatcherEquivalence, MatchesTwoPassReferenceOnEveryPath) {
    const MatcherGuard guard;
    std::mt19937 rng(20240611U);
    std::vector<int> thread_counts{1, 3};
#if defined(ALPHASHAPE_HAVE_OPENMP)
    thread_counts.push_back(7);
#endif
    const std::vector<HammingIsa> isas = hamming_available_isas();
    ASSERT_FALSE(isas.empty());
    ASSERT_EQ(isas.front(), HammingIsa::Scalar);

    std::size_t compared_matches = 0;
    for (int trial = 0; trial < 160; ++trial) {
        const std::size_t na = rng() % 40;
        const std::size_t nb = rng() % 40;
        std::vector<Descriptor> a;
        std::vector<Descriptor> b;
        switch (trial % 3) {
            case 0:  // plain random: few ties
                for (std::size_t i = 0; i < na; ++i) a.push_back(make_descriptor(rng));
                for (std::size_t i = 0; i < nb; ++i) b.push_back(make_descriptor(rng));
                break;
            case 1:  // pool-based: many exact ties and duplicates
                a = tie_heavy_set(na, rng);
                b = tie_heavy_set(nb, rng);
                break;
            default:  // near-copies of each other plus duplicates
                for (std::size_t i = 0; i < na; ++i) a.push_back(make_descriptor(rng));
                for (std::size_t i = 0; i < nb; ++i) {
                    if (a.empty()) {
                        b.push_back(make_descriptor(rng));
                        continue;
                    }
                    const std::size_t source = rng() % a.size();
                    const int flips = static_cast<int>(rng() % 4);
                    b.push_back(flip_bits(a[source], flips, rng));
                }
                if (!b.empty()) b.push_back(b[rng() % b.size()]);
                break;
        }
        MatchOptions options;
        options.cross_check = (trial % 4) != 1;
        options.ratio = (trial % 5 == 0) ? 1.0F : 0.8F;
        options.max_distance = (trial % 7 == 0) ? 3 : 0;

        const std::vector<KeypointMatch> expected = reference_match_descriptors(a, b, options);
        compared_matches += expected.size();
        for (const int threads : thread_counts) {
#if defined(ALPHASHAPE_HAVE_OPENMP)
            omp_set_num_threads(threads);
#else
            (void)threads;
#endif
            for (const HammingIsa isa : isas) {
                hamming_set_isa_cap(isa);
                EXPECT_EQ(match_descriptors(a, b, options), expected)
                    << "trial " << trial << " isa " << hamming_isa_name(isa) << " threads "
                    << threads;
            }
        }
    }
    EXPECT_GT(compared_matches, 0U);
}

TEST(MatcherEquivalence, ForcedScalarIsHonoured) {
    const MatcherGuard guard;
    hamming_set_isa_cap(HammingIsa::Scalar);
    EXPECT_EQ(hamming_active_isa(), HammingIsa::Scalar);
    hamming_set_isa_cap(HammingIsa::Neon);
    const std::vector<HammingIsa> isas = hamming_available_isas();
    EXPECT_EQ(hamming_active_isa(), isas.back());
}

TEST(MatcherEquivalence, KernelsAgreeOnExtremeAndRandomWords) {
    std::mt19937_64 rng(77U);
    constexpr std::size_t kKeys = 37;  // odd count: exercises any tail handling
    std::vector<std::uint64_t> keys(kKeys * kHammingWords);
    for (std::uint64_t& word : keys) word = rng();
    // Fixed patterns in the first keys: zero, all ones, single bits per word.
    for (std::size_t w = 0; w < kHammingWords; ++w) {
        keys[w] = 0;
        keys[kHammingWords + w] = ~0ULL;
        keys[2 * kHammingWords + w] = 1ULL << (w * 8);
    }
    std::vector<std::uint64_t> queries(5 * kHammingWords);
    for (std::uint64_t& word : queries) word = rng();
    for (std::size_t w = 0; w < kHammingWords; ++w) {
        queries[w] = 0;
        queries[kHammingWords + w] = ~0ULL;
    }
    for (std::size_t q = 0; q < 5; ++q) {
        std::vector<std::uint16_t> expected(kKeys);
        for (std::size_t k = 0; k < kKeys; ++k) {
            int d = 0;
            for (std::size_t w = 0; w < kHammingWords; ++w) {
                d += std::popcount(queries[q * kHammingWords + w] ^ keys[k * kHammingWords + w]);
            }
            expected[k] = static_cast<std::uint16_t>(d);
        }
        for (const HammingIsa isa : hamming_available_isas()) {
            std::vector<std::uint16_t> got(kKeys, 0xFFFF);
            hamming_row_isa(isa, &queries[q * kHammingWords], keys.data(), kKeys, got.data());
            EXPECT_EQ(got, expected) << "isa " << hamming_isa_name(isa) << " query " << q;
        }
    }
}

// Timing is reported, not asserted: it records what each tier achieves on the
// machine running the suite.
TEST(MatcherEquivalence, ReportsThroughputPerIsa) {
    const MatcherGuard guard;
    std::mt19937 rng(5U);
    constexpr std::size_t kCount = 2000;
    std::vector<Descriptor> a;
    std::vector<Descriptor> b;
    for (std::size_t i = 0; i < kCount; ++i) a.push_back(make_descriptor(rng));
    for (std::size_t i = 0; i < kCount; ++i) b.push_back(make_descriptor(rng));
    MatchOptions options;

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const std::vector<KeypointMatch> expected = reference_match_descriptors(a, b, options);
    const double reference_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    const double comparisons = 2.0 * static_cast<double>(kCount) * static_cast<double>(kCount);
    std::printf("[ matcher  ] reference two-pass: %.1f ms (%.2f ns/comparison)\n", reference_ms,
                reference_ms * 1e6 / comparisons);
    for (const HammingIsa isa : hamming_available_isas()) {
        hamming_set_isa_cap(isa);
        const auto start = Clock::now();
        const std::vector<KeypointMatch> got = match_descriptors(a, b, options);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        std::printf("[ matcher  ] %-7s one-pass: %.1f ms (%.2f ns per comparison pair, %.2fx)\n",
                    hamming_isa_name(isa), ms, ms * 1e6 / comparisons, reference_ms / ms);
        EXPECT_EQ(got, expected);
    }
}


// Sets larger than one key tile of the scan: sizes straddle the tile edge, with
// ties and near-copies, on every ISA, several thread counts, and from inside an
// enclosing parallel region (how MatchPhotos calls the matcher).
TEST(MatcherEquivalence, MatchesReferenceAcrossKeyTiles) {
    const MatcherGuard guard;
    std::mt19937 rng(424242U);
    std::vector<int> thread_counts{1, 3};
#if defined(ALPHASHAPE_HAVE_OPENMP)
    thread_counts.push_back(6);
#endif
    const std::size_t sizes_b[] = {255, 256, 257, 511, 513, 700};
    const std::size_t sizes_a[] = {1, 40, 301};
    int trial = 0;
    for (const std::size_t nb : sizes_b) {
        for (const std::size_t na : sizes_a) {
            std::vector<Descriptor> a;
            std::vector<Descriptor> b;
            if (trial % 3 == 1) {
                a = tie_heavy_set(na, rng);
                b = tie_heavy_set(nb, rng);
            } else {
                for (std::size_t i = 0; i < nb; ++i) b.push_back(make_descriptor(rng));
                for (std::size_t i = 0; i < na; ++i) {
                    const std::size_t source = rng() % nb;
                    const int flips = static_cast<int>(rng() % 90);
                    a.push_back(flip_bits(b[source], flips, rng));
                }
                b.push_back(b[rng() % b.size()]);  // an exact duplicate: a tie
            }
            MatchOptions options;
            options.cross_check = (trial % 4) != 2;
            options.max_distance = (trial % 5 == 0) ? 40 : 0;
            ++trial;
            const std::vector<KeypointMatch> expected = reference_match_descriptors(a, b, options);
            for (const int threads : thread_counts) {
#if defined(ALPHASHAPE_HAVE_OPENMP)
                omp_set_num_threads(threads);
#endif
                for (const HammingIsa isa : hamming_available_isas()) {
                    hamming_set_isa_cap(isa);
                    EXPECT_EQ(match_descriptors(a, b, options), expected)
                        << "na " << na << " nb " << nb << " isa " << hamming_isa_name(isa)
                        << " threads " << threads;
                }
            }
#if defined(ALPHASHAPE_HAVE_OPENMP)
            // Called from inside a parallel region, as MatchPhotos does per pair.
            omp_set_num_threads(4);
            hamming_set_isa_cap(HammingIsa::Neon);
            std::vector<std::vector<KeypointMatch>> nested(4);
#pragma omp parallel for schedule(dynamic, 1)
            for (int k = 0; k < 4; ++k) {
                nested[static_cast<std::size_t>(k)] = match_descriptors(a, b, options);
            }
            for (const auto& got : nested) {
                EXPECT_EQ(got, expected) << "nested, na " << na << " nb " << nb;
            }
#endif
        }
    }
}

// The one-pass scan as it was before the key-blocked, block-skipping version,
// kept verbatim (apart from the names) as the baseline for equivalence and for
// a same-machine timing comparison.
struct LegacyNearest {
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

void legacy_merge(LegacyNearest& earlier, const LegacyNearest& later) {
    if (later.best < earlier.best) {
        earlier.second = std::min(later.second, earlier.best);
        earlier.best = later.best;
        earlier.index = later.index;
    } else {
        earlier.second = std::min(earlier.second, later.best);
    }
}

using LegacyPacked = std::array<std::uint64_t, kHammingWords>;

LegacyPacked legacy_pack(const Descriptor& descriptor) {
    std::array<std::uint8_t, kHammingWords * 8> buffer{};
    std::memcpy(buffer.data(), descriptor.bytes.data(), Descriptor::kBytes);
    LegacyPacked words{};
    std::memcpy(words.data(), buffer.data(), buffer.size());
    return words;
}

void legacy_two_nearest_both(const std::vector<LegacyPacked>& a, const std::vector<LegacyPacked>& b,
                             bool reverse, int team, std::vector<LegacyNearest>& forward,
                             std::vector<LegacyNearest>& backward) {
    const std::size_t rows = a.size();
    const std::size_t cols = b.size();
    forward.assign(rows, LegacyNearest{});
    if (reverse) backward.assign(cols, LegacyNearest{});
    const std::uint64_t* keys = b.empty() ? nullptr : b.front().data();
    if (static_cast<std::size_t>(team) > rows) team = static_cast<int>(rows);
    std::vector<std::vector<LegacyNearest>> column_state(
        reverse ? static_cast<std::size_t>(team) : 0);
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static, 1) num_threads(team)
#endif
    for (int t = 0; t < team; ++t) {
        const std::size_t first = rows * static_cast<std::size_t>(t) / static_cast<std::size_t>(team);
        const std::size_t last =
            rows * static_cast<std::size_t>(t + 1) / static_cast<std::size_t>(team);
        std::vector<std::uint16_t> distances(cols);
        std::vector<LegacyNearest>* columns = nullptr;
        if (reverse) {
            column_state[static_cast<std::size_t>(t)].assign(cols, LegacyNearest{});
            columns = &column_state[static_cast<std::size_t>(t)];
        }
        for (std::size_t i = first; i < last; ++i) {
            hamming_row(a[i].data(), keys, cols, distances.data());
            LegacyNearest row;
            const std::uint32_t query = static_cast<std::uint32_t>(i);
            if (columns != nullptr) {
                LegacyNearest* column = columns->data();
                for (std::size_t j = 0; j < cols; ++j) {
                    const int d = distances[j];
                    row.add(d, static_cast<std::uint32_t>(j));
                    column[j].add(d, query);
                }
            } else {
                for (std::size_t j = 0; j < cols; ++j) {
                    row.add(distances[j], static_cast<std::uint32_t>(j));
                }
            }
            forward[i] = row;
        }
    }
    if (reverse) {
        for (std::size_t t = 0; t < column_state.size(); ++t) {
            for (std::size_t j = 0; j < cols; ++j) {
                if (t == 0) {
                    backward[j] = column_state[0][j];
                } else {
                    legacy_merge(backward[j], column_state[t][j]);
                }
            }
        }
    }
}

std::vector<KeypointMatch> legacy_accepted(const std::vector<LegacyNearest>& nearest,
                                           const MatchOptions& options) {
    std::vector<KeypointMatch> result;
    for (std::size_t i = 0; i < nearest.size(); ++i) {
        const bool ratio_ok = static_cast<float>(nearest[i].best) <
                              options.ratio * static_cast<float>(nearest[i].second);
        const bool cap_ok = options.max_distance <= 0 || nearest[i].best <= options.max_distance;
        if (ratio_ok && cap_ok) {
            result.push_back(KeypointMatch{static_cast<std::uint32_t>(i), nearest[i].index});
        }
    }
    return result;
}

std::vector<KeypointMatch> legacy_match_descriptors(const std::vector<Descriptor>& a,
                                                    const std::vector<Descriptor>& b,
                                                    const MatchOptions& options, int team) {
    if (a.empty() || b.empty()) return {};
    std::vector<LegacyPacked> packed_a;
    std::vector<LegacyPacked> packed_b;
    for (const Descriptor& d : a) packed_a.push_back(legacy_pack(d));
    for (const Descriptor& d : b) packed_b.push_back(legacy_pack(d));
    std::vector<LegacyNearest> forward_nearest;
    std::vector<LegacyNearest> reverse_nearest;
    legacy_two_nearest_both(packed_a, packed_b, options.cross_check, team, forward_nearest,
                            reverse_nearest);
    std::vector<KeypointMatch> forward;
    if (b.size() >= 2) forward = legacy_accepted(forward_nearest, options);
    if (!options.cross_check) return forward;
    std::vector<KeypointMatch> reverse;
    if (a.size() >= 2) reverse = legacy_accepted(reverse_nearest, options);
    std::unordered_set<std::uint64_t> reverse_keys;
    for (const KeypointMatch& m : reverse) {
        reverse_keys.insert((static_cast<std::uint64_t>(m.index_a) << 32) | m.index_b);
    }
    std::vector<KeypointMatch> mutual;
    for (const KeypointMatch& m : forward) {
        if (reverse_keys.contains((static_cast<std::uint64_t>(m.index_b) << 32) | m.index_a)) {
            mutual.push_back(m);
        }
    }
    return mutual;
}

TEST(MatcherEquivalence, MatchesPreviousOnePassAndReportsSpeedup) {
    const MatcherGuard guard;
    std::mt19937 rng(8675309U);
    constexpr std::size_t kCount = 2500;
    std::vector<Descriptor> b;
    for (std::size_t i = 0; i < kCount; ++i) b.push_back(make_descriptor(rng));
    std::vector<Descriptor> a;
    for (std::size_t i = 0; i < kCount; ++i) {
        if (i % 2 == 0) {
            const std::size_t source = rng() % kCount;
            const int flips = static_cast<int>(rng() % 70);
            a.push_back(flip_bits(b[source], flips, rng));
        } else {
            a.push_back(make_descriptor(rng));
        }
    }
    MatchOptions options;
#if defined(ALPHASHAPE_HAVE_OPENMP)
    omp_set_num_threads(1);
#endif
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const std::vector<KeypointMatch> expected = legacy_match_descriptors(a, b, options, 1);
    const double legacy_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    EXPECT_GT(expected.size(), 100U);
    for (const HammingIsa isa : hamming_available_isas()) {
        hamming_set_isa_cap(isa);
        const auto start = Clock::now();
        const std::vector<KeypointMatch> got = match_descriptors(a, b, options);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        std::printf("[ matcher  ] %-7s blocked: %.1f ms, previous one-pass (best kernel): %.1f ms, "
                    "%.2fx\n",
                    hamming_isa_name(isa), ms, legacy_ms,
                    legacy_ms / ms);
        EXPECT_EQ(got, expected) << hamming_isa_name(isa);
    }
    // The previous scan is also the baseline for other chunk counts and cross-check off.
    hamming_set_isa_cap(HammingIsa::Neon);
    for (const int chunks : {1, 4}) {
        for (const bool cross : {true, false}) {
            options.cross_check = cross;
            EXPECT_EQ(match_descriptors(a, b, options),
                      legacy_match_descriptors(a, b, options, chunks));
        }
    }
}

// Old-versus-new scan timing on realistic sizes, printed for the benchmark
// workflow. It only runs when ALPHASHAPE_MATCHER_BENCH is set, so the normal
// suite is unaffected. Every timing is the best of several repeats, and each
// comparison also checks that both scans return the same matches.
TEST(MatcherBench, OldVersusNewScan) {
    if (std::getenv("ALPHASHAPE_MATCHER_BENCH") == nullptr) {
        GTEST_SKIP() << "set ALPHASHAPE_MATCHER_BENCH=1 to run";
    }
    const MatcherGuard guard;
    std::mt19937 rng(31415U);
    constexpr std::size_t kCount = 8000;
    std::vector<Descriptor> b;
    for (std::size_t i = 0; i < kCount; ++i) b.push_back(make_descriptor(rng));
    std::vector<Descriptor> a;
    for (std::size_t i = 0; i < kCount; ++i) {
        if (i % 2 == 0) {
            const std::size_t source = rng() % kCount;
            const int flips = static_cast<int>(rng() % 70);
            a.push_back(flip_bits(b[source], flips, rng));
        } else {
            a.push_back(make_descriptor(rng));
        }
    }
    const MatchOptions options;
    using Clock = std::chrono::steady_clock;
    const auto millis = [](Clock::time_point from) {
        return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
    };
    constexpr int kRepeats = 5;
    std::printf("[ bench    ] %zu x %zu descriptors, best of %d, kernel %s\n", kCount, kCount,
                kRepeats, hamming_isa_name(hamming_active_isa()));

    const std::vector<KeypointMatch> expected = legacy_match_descriptors(a, b, options, 1);
    for (const int threads : {1, 2, 4}) {
#if defined(ALPHASHAPE_HAVE_OPENMP)
        omp_set_num_threads(threads);
#endif
        double old_ms = 1e30;
        double new_ms = 1e30;
        for (int r = 0; r < kRepeats; ++r) {
            auto t0 = Clock::now();
            const std::vector<KeypointMatch> old_result =
                legacy_match_descriptors(a, b, options, threads);
            old_ms = std::min(old_ms, millis(t0));
            t0 = Clock::now();
            const std::vector<KeypointMatch> new_result = match_descriptors(a, b, options);
            new_ms = std::min(new_ms, millis(t0));
            EXPECT_EQ(old_result, expected);
            EXPECT_EQ(new_result, expected);
        }
        std::printf("[ bench    ] one pair, %d thread(s): old %.1f ms / new %.1f ms = %.2fx\n",
                    threads, old_ms, new_ms, old_ms / new_ms);
    }

#if defined(ALPHASHAPE_HAVE_OPENMP)
    // How MatchPhotos calls it: one pair per thread inside a parallel region.
    constexpr int kThreads = 4;
    constexpr int kPairs = 8;
    omp_set_num_threads(kThreads);
    double old_ms = 1e30;
    double new_ms = 1e30;
    for (int r = 0; r < 3; ++r) {
        std::vector<std::vector<KeypointMatch>> results(kPairs);
        auto t0 = Clock::now();
#pragma omp parallel for schedule(dynamic, 1)
        for (int k = 0; k < kPairs; ++k) {
            results[static_cast<std::size_t>(k)] =
                legacy_match_descriptors(a, b, options, omp_get_max_threads());
        }
        old_ms = std::min(old_ms, millis(t0));
        for (const auto& got : results) EXPECT_EQ(got, expected);
        t0 = Clock::now();
#pragma omp parallel for schedule(dynamic, 1)
        for (int k = 0; k < kPairs; ++k) {
            results[static_cast<std::size_t>(k)] = match_descriptors(a, b, options);
        }
        new_ms = std::min(new_ms, millis(t0));
        for (const auto& got : results) EXPECT_EQ(got, expected);
    }
    std::printf("[ bench    ] %d pairs on %d threads (nested, as in MatchPhotos): old %.1f ms / "
                "new %.1f ms = %.2fx\n",
                kPairs, kThreads, old_ms, new_ms, old_ms / new_ms);
#endif
}

}  // namespace
}  // namespace alphashape::match
