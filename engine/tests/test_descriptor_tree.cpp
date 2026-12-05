// Tests for the descriptor search indices (RKDTree, HCTree, brute force) and
// the index-aware dispatch of the Hamming matcher. Descriptors are synthetic
// and come from std::mt19937_64's raw output (portable across standard
// libraries) with fixed seeds.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "common/algorithm/match/descriptor_tree.hpp"
#include "common/algorithm/match/hamming_matcher.hpp"
#include "perf_gate.hpp"

namespace alphashape::match {
namespace {

std::vector<Descriptor> random_descriptors(std::size_t count, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<Descriptor> result(count);
    for (Descriptor& d : result) {
        for (std::uint8_t& byte : d.bytes) byte = static_cast<std::uint8_t>(rng() & 0xFFU);
    }
    return result;
}

Descriptor flipped(const Descriptor& source, int bits, std::mt19937_64& rng) {
    Descriptor result = source;
    std::set<std::uint64_t> chosen;
    while (static_cast<int>(chosen.size()) < bits) {
        const std::uint64_t bit = rng() % (Descriptor::kBytes * 8);
        if (!chosen.insert(bit).second) continue;
        result.bytes[bit / 8] = static_cast<std::uint8_t>(result.bytes[bit / 8] ^ (1U << (bit % 8)));
    }
    return result;
}

/// Noisy copies of random keys (the matchable queries) followed by unrelated
/// random descriptors (which both exact and approximate search must reject).
std::vector<Descriptor> make_queries(const std::vector<Descriptor>& keys, std::size_t planted,
                                     std::size_t unrelated, int flips, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<Descriptor> queries;
    for (std::size_t i = 0; i < planted; ++i) {
        queries.push_back(flipped(keys[rng() % keys.size()], flips, rng));
    }
    const std::vector<Descriptor> extra = random_descriptors(unrelated, seed ^ 0xABCDEFULL);
    queries.insert(queries.end(), extra.begin(), extra.end());
    return queries;
}

/// The matcher's ratio-test acceptance applied to an index's two candidates.
bool accepts(const DescriptorIndex& index, const std::vector<Descriptor>& keys,
             const Descriptor& query, float ratio = 0.8F) {
    int best = -1;
    int second = -1;
    index.knn2(query, best, second);
    if (best < 0 || second < 0) return false;
    const float db = static_cast<float>(hamming(query, keys[static_cast<std::size_t>(best)]));
    const float ds = static_cast<float>(hamming(query, keys[static_cast<std::size_t>(second)]));
    return db < ratio * ds;
}

struct Built {
    std::string name;
    std::unique_ptr<DescriptorIndex> index;
};

std::vector<Built> build_all_trees(const std::vector<Descriptor>& keys, const TreeOptions& options) {
    std::vector<Built> built;
    built.push_back({"hctree", build_hctree(keys, options)});
    built.push_back({"rkdtree", build_rkdtree(keys, options)});
    built.push_back({"kdtree", build_kdtree(keys, options)});
    return built;
}

TEST(Matcher, TreeRecallMatchesBruteForce) {
    const std::vector<Descriptor> keys = random_descriptors(10000, 11);
    const std::vector<Descriptor> queries = make_queries(keys, 1500, 300, 12, 12);
    TreeOptions options;
    options.checks = 256;
    const auto brute = build_bruteforce(keys);

    std::vector<char> truth(queries.size());
    std::size_t truth_accepts = 0;
    for (std::size_t i = 0; i < queries.size(); ++i) {
        truth[i] = accepts(*brute, keys, queries[i]) ? 1 : 0;
        truth_accepts += static_cast<std::size_t>(truth[i]);
    }
    // The planted queries must be real matches, otherwise the test is vacuous.
    ASSERT_GE(truth_accepts, 1400U);

    for (const Built& built : build_all_trees(keys, options)) {
        if (built.name == "kdtree") continue;  // single tree: covered by the engine test
        std::size_t agree = 0;
        for (std::size_t i = 0; i < queries.size(); ++i) {
            if ((accepts(*built.index, keys, queries[i]) ? 1 : 0) == truth[i]) ++agree;
        }
        const double fraction = static_cast<double>(agree) / static_cast<double>(queries.size());
        std::cout << "[TreeRecall] " << built.name << " acceptance agreement " << fraction << "\n";
        EXPECT_GE(fraction, 0.99) << built.name;
    }
}

TEST(Matcher, TreeEnginesAgreeWithBruteForceMatches) {
    // End to end through match_descriptors with cross-check, above the size at
    // which Auto switches to an index.
    const std::vector<Descriptor> b = random_descriptors(3000, 21);
    std::mt19937_64 rng(22);
    std::vector<Descriptor> a;
    for (std::size_t i = 0; i < 2500; ++i) a.push_back(flipped(b[(i * 7) % b.size()], 10, rng));

    MatchOptions exact;
    exact.engine = MatchEngine::BruteForce;
    const std::vector<KeypointMatch> truth = match_descriptors(a, b, exact);
    ASSERT_GE(truth.size(), 2000U);

    std::set<std::pair<std::uint32_t, std::uint32_t>> truth_set;
    for (const KeypointMatch& m : truth) truth_set.insert({m.index_a, m.index_b});

    for (MatchEngine engine : {MatchEngine::Auto, MatchEngine::HcTree, MatchEngine::RkdTree,
                               MatchEngine::KdTree}) {  // explicit opt-in
        MatchOptions options;
        options.engine = engine;
        const std::vector<KeypointMatch> got = match_descriptors(a, b, options);
        std::size_t common = 0;
        for (const KeypointMatch& m : got) common += truth_set.count({m.index_a, m.index_b});
        const double recall = static_cast<double>(common) / static_cast<double>(truth.size());
        std::cout << "[TreeEngines] " << match_engine_name(engine) << " recall " << recall << "\n";
        // The single k-d tree is the weakest of the family; it only has to be
        // useful, the others carry the 99 % bound.
        const double required = (engine == MatchEngine::KdTree) ? 0.8 : 0.98;
        EXPECT_GE(recall, required) << match_engine_name(engine);
        EXPECT_LE(got.size(), truth.size() + truth.size() / 50);
    }
}

TEST(Matcher, TreeSpeedup) {
    const std::vector<Descriptor> keys = random_descriptors(40000, 31);
    const std::vector<Descriptor> queries = make_queries(keys, 2000, 0, 12, 32);
    TreeOptions options;
    options.checks = 256;

    using Clock = std::chrono::steady_clock;
    const auto brute = build_bruteforce(keys);
    constexpr std::size_t kBruteQueries = 100;
    int sink = 0;
    auto start = Clock::now();
    for (std::size_t i = 0; i < kBruteQueries; ++i) {
        int best = 0;
        int second = 0;
        brute->knn2(queries[i], best, second);
        sink += best;
    }
    const double brute_us =
        std::chrono::duration<double, std::micro>(Clock::now() - start).count() / kBruteQueries;

    double hc_factor = 0.0;
    double rkd_factor = 0.0;
    for (const char* which : {"hctree", "rkdtree"}) {
        start = Clock::now();
        const auto index = std::string(which) == "hctree" ? build_hctree(keys, options)
                                                          : build_rkdtree(keys, options);
        const double build_s = std::chrono::duration<double>(Clock::now() - start).count();
        start = Clock::now();
        for (const Descriptor& q : queries) {
            int best = 0;
            int second = 0;
            index->knn2(q, best, second);
            sink += best;
        }
        const double tree_us =
            std::chrono::duration<double, std::micro>(Clock::now() - start).count() /
            static_cast<double>(queries.size());
        const double factor = brute_us / tree_us;
        (std::string(which) == "hctree" ? hc_factor : rkd_factor) = factor;
        std::cout << "[TreeSpeedup] " << which << " build " << build_s << " s, query " << tree_us
                  << " us vs brute " << brute_us << " us -> " << factor << "x\n";
    }
    EXPECT_NE(sink, -1);  // keeps the loops observable

    // Timing is a budget, not a correctness bound. Debug and sanitized builds
    // distort the ratio (the brute-force scan inlines far better than the tree
    // walk in an unoptimised build) and shared runners are noisy, so it is only
    // enforced for optimised builds with perf asserts on.
#if defined(NDEBUG) && !defined(ALPHASHAPE_SANITIZED_BUILD)
    if (test::perf_asserts_enabled()) {
        EXPECT_GE(hc_factor, 8.0);
        EXPECT_GE(rkd_factor, 3.0);
    }
#else
    (void)hc_factor;
    (void)rkd_factor;
    std::cout << "[TreeSpeedup] unoptimised or sanitized build: factors logged only\n";
#endif
}

TEST(Matcher, TreesDeterministic) {
    const std::vector<Descriptor> keys = random_descriptors(6000, 41);
    const std::vector<Descriptor> queries = make_queries(keys, 400, 100, 14, 42);
    TreeOptions options;
    options.seed = 0xC0FFEE;

    const std::vector<Built> first = build_all_trees(keys, options);
    const std::vector<Built> second = build_all_trees(keys, options);
    for (std::size_t t = 0; t < first.size(); ++t) {
        for (const Descriptor& q : queries) {
            int b1 = -2;
            int s1 = -2;
            int b2 = -3;
            int s2 = -3;
            first[t].index->knn2(q, b1, s1);
            second[t].index->knn2(q, b2, s2);
            ASSERT_EQ(b1, b2) << first[t].name;
            ASSERT_EQ(s1, s2) << first[t].name;
        }
    }

    // Whole-matcher determinism, including under the parallel query loop.
    MatchOptions match;
    match.seed = 0xC0FFEE;
    for (MatchEngine engine : {MatchEngine::HcTree, MatchEngine::RkdTree}) {
        match.engine = engine;
        const std::vector<KeypointMatch> m1 = match_descriptors(queries, keys, match);
        const std::vector<KeypointMatch> m2 = match_descriptors(queries, keys, match);
        ASSERT_EQ(m1.size(), m2.size());
        for (std::size_t i = 0; i < m1.size(); ++i) {
            EXPECT_EQ(m1[i].index_a, m2[i].index_a);
            EXPECT_EQ(m1[i].index_b, m2[i].index_b);
        }
    }
}

TEST(Matcher, EmptyAndSingletonSets) {
    const std::vector<Descriptor> none;
    const std::vector<Descriptor> one = random_descriptors(1, 51);
    const std::vector<Descriptor> queries = random_descriptors(5, 52);
    TreeOptions options;

    std::vector<std::unique_ptr<DescriptorIndex>> indices;
    for (const std::vector<Descriptor>* set : {&none, &one}) {
        indices.push_back(build_bruteforce(*set));
        indices.push_back(build_kdtree(*set, options));
        indices.push_back(build_rkdtree(*set, options));
        indices.push_back(build_hctree(*set, options));
        indices.push_back(build_default(*set, options));
    }
    for (const auto& index : indices) {
        for (const Descriptor& q : queries) {
            int best = 7;
            int second = 7;
            index->knn2(q, best, second);
            EXPECT_EQ(best, -1) << index->kind();
            EXPECT_EQ(second, -1) << index->kind();
        }
    }

    for (MatchEngine engine : {MatchEngine::BruteForce, MatchEngine::HcTree, MatchEngine::RkdTree}) {
        MatchOptions match;
        match.engine = engine;
        EXPECT_TRUE(match_descriptors(queries, none, match).empty());
        EXPECT_TRUE(match_descriptors(none, queries, match).empty());
        EXPECT_TRUE(match_descriptors(queries, one, match).empty());
    }
}

TEST(Matcher, TwoDescriptorsAndDuplicatesReturnDistinctCandidates) {
    // Fewer candidates than the leaf size, and a set of identical descriptors
    // (no feature can split it): a distinct pair must still come back.
    TreeOptions options;
    const std::vector<Descriptor> pair = random_descriptors(2, 61);
    const std::vector<Descriptor> twins(300, random_descriptors(1, 62)[0]);
    for (const std::vector<Descriptor>* set : {&pair, &twins}) {
        const std::vector<Built> built = build_all_trees(*set, options);
        for (const Built& b : built) {
            int best = -1;
            int second = -1;
            b.index->knn2((*set)[0], best, second);
            EXPECT_GE(best, 0) << b.name;
            EXPECT_GE(second, 0) << b.name;
            EXPECT_NE(best, second) << b.name;
        }
    }
    int best = -1;
    int second = -1;
    build_bruteforce(twins)->knn2(twins[0], best, second);
    EXPECT_EQ(best, 0);
    EXPECT_EQ(second, 1);
}

TEST(Matcher, BruteForcePathUnchanged) {
    const std::vector<Descriptor> b = random_descriptors(500, 71);
    std::mt19937_64 rng(72);
    std::vector<Descriptor> a;
    for (std::size_t i = 0; i < 400; ++i) a.push_back(flipped(b[(i * 3) % b.size()], 20, rng));

    MatchOptions exact;
    exact.engine = MatchEngine::BruteForce;
    const std::vector<KeypointMatch> reference = match_descriptors(a, b, exact);
    ASSERT_GE(reference.size(), 300U);

    // The default engine is the exact scan.
    EXPECT_EQ(MatchOptions{}.engine, MatchEngine::BruteForce);
    const std::vector<KeypointMatch> automatic = match_descriptors(a, b, MatchOptions{});
    ASSERT_EQ(automatic.size(), reference.size());

    // The exact index through the index overload gives the same list.
    const auto index_a = build_bruteforce(a);
    const auto index_b = build_bruteforce(b);
    const std::vector<KeypointMatch> via_index =
        match_descriptors(a, *index_a, b, *index_b, MatchOptions{});
    ASSERT_EQ(via_index.size(), reference.size());
    for (std::size_t i = 0; i < reference.size(); ++i) {
        EXPECT_EQ(automatic[i].index_a, reference[i].index_a);
        EXPECT_EQ(automatic[i].index_b, reference[i].index_b);
        EXPECT_EQ(via_index[i].index_a, reference[i].index_a);
        EXPECT_EQ(via_index[i].index_b, reference[i].index_b);
    }
}

TEST(Matcher, EngineNamesRoundTripAndDefaultsDispatch) {
    for (MatchEngine engine : {MatchEngine::Auto, MatchEngine::BruteForce, MatchEngine::KdTree,
                               MatchEngine::RkdTree, MatchEngine::HcTree}) {
        MatchEngine parsed = MatchEngine::Auto;
        ASSERT_TRUE(parse_match_engine(match_engine_name(engine), parsed));
        EXPECT_EQ(parsed, engine);
    }
    MatchEngine untouched = MatchEngine::HcTree;
    EXPECT_FALSE(parse_match_engine("flann", untouched));
    EXPECT_EQ(untouched, MatchEngine::HcTree);

    TreeOptions options;
    EXPECT_STREQ(build_default(random_descriptors(100, 81), options)->kind(), "bruteforce");
    EXPECT_STREQ(build_default(random_descriptors(3000, 82), options)->kind(), "hctree");
    EXPECT_STREQ(build_kdtree(random_descriptors(50, 83), options)->kind(), "kdtree");
    EXPECT_STREQ(build_rkdtree(random_descriptors(50, 84), options)->kind(), "rkdtree");
}

}  // namespace
}  // namespace alphashape::match
