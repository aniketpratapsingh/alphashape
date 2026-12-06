// The matching graph: adjacency, degrees, weak links and connected components.

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "common/algorithm/match/match_graph.hpp"
#include "common/core/types.hpp"

namespace alphashape {
namespace {

PairMatches pair_of(std::int32_t a, std::int32_t b, std::size_t count) {
    PairMatches pair;
    pair.camera_a = a;
    pair.camera_b = b;
    for (std::size_t i = 0; i < count; ++i) {
        pair.matches.push_back(
            KeypointMatch{static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(i)});
    }
    return pair;
}

}  // namespace

TEST(MatchGraph, ComponentsAndDegrees) {
    // Block {1,2,3,4}: a path 1-2-3 plus a weak spur 3-4; block {7,8}; camera 9
    // has no matches but is a known camera.
    const std::vector<PairMatches> matches = {
        pair_of(1, 2, 50), pair_of(2, 3, 30), pair_of(3, 4, 4),
        pair_of(7, 8, 12), pair_of(5, 6, 0),
    };
    const match::MatchGraph graph = match::MatchGraph::build(matches, {1, 2, 3, 4, 7, 8, 9});

    // The empty pair 5-6 adds no edge and no node.
    EXPECT_EQ(graph.edges().size(), 4U);
    EXPECT_FALSE(graph.contains(5));
    EXPECT_FALSE(graph.contains(6));
    EXPECT_TRUE(graph.contains(9));

    EXPECT_EQ(graph.degree(1), 1U);
    EXPECT_EQ(graph.degree(2), 2U);
    EXPECT_EQ(graph.degree(3), 2U);
    EXPECT_EQ(graph.degree(4), 1U);
    EXPECT_EQ(graph.degree(9), 0U);
    EXPECT_EQ(graph.degree(42), 0U);
    EXPECT_EQ(graph.weighted_degree(2), 80U);
    EXPECT_EQ(graph.weighted_degree(3), 34U);
    EXPECT_EQ(graph.weighted_degree(9), 0U);

    EXPECT_EQ(graph.weight(1, 2), 50U);
    EXPECT_EQ(graph.weight(2, 1), 50U);
    EXPECT_EQ(graph.weight(1, 3), 0U);
    const auto around_three = graph.neighbours(3);
    ASSERT_EQ(around_three.size(), 2U);
    EXPECT_EQ(around_three[0].first, 2);
    EXPECT_EQ(around_three[0].second, 30U);
    EXPECT_EQ(around_three[1].first, 4);
    EXPECT_EQ(around_three[1].second, 4U);

    const auto weak = graph.weak_edges(10);
    ASSERT_EQ(weak.size(), 1U);
    EXPECT_EQ(weak[0].camera_a, 3);
    EXPECT_EQ(weak[0].camera_b, 4);

    const auto components = graph.components();
    ASSERT_EQ(components.size(), 3U);
    EXPECT_EQ(components[0].cameras, (std::vector<std::int32_t>{1, 2, 3, 4}));
    EXPECT_EQ(components[0].edges, 3U);
    EXPECT_EQ(components[0].weight, 84U);
    EXPECT_EQ(components[1].cameras, (std::vector<std::int32_t>{7, 8}));
    EXPECT_EQ(components[1].edges, 1U);
    EXPECT_EQ(components[1].weight, 12U);
    EXPECT_EQ(components[2].cameras, (std::vector<std::int32_t>{9}));
    EXPECT_EQ(components[2].edges, 0U);
    EXPECT_EQ(components[2].weight, 0U);
}

TEST(MatchGraph, RepeatedPairsAccumulateAndOrderIsFree) {
    const std::vector<PairMatches> matches = {pair_of(4, 2, 5), pair_of(2, 4, 7)};
    const match::MatchGraph graph = match::MatchGraph::build(matches);
    ASSERT_EQ(graph.edges().size(), 1U);
    EXPECT_EQ(graph.edges()[0].camera_a, 2);
    EXPECT_EQ(graph.edges()[0].camera_b, 4);
    EXPECT_EQ(graph.weight(4, 2), 12U);
    EXPECT_EQ(graph.cameras(), (std::vector<std::int32_t>{2, 4}));
}

TEST(MatchGraph, EmptyGraphHasNoComponents) {
    const match::MatchGraph graph = match::MatchGraph::build({});
    EXPECT_TRUE(graph.edges().empty());
    EXPECT_TRUE(graph.components().empty());
}

}  // namespace alphashape
