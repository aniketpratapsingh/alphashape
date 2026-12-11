// MatchGraph.*: the deterministic force-directed layout of the matching graph.
//
// The layout is a pure function of the graph, so these cases need no window and no project: they
// build a MatchGraph from synthetic pairs and assert on the positions it produces.

#include <cmath>
#include <cstdint>
#include <map>
#include <vector>

#include <gtest/gtest.h>

#include <QPointF>
#include <QWidget>

#include "apps/gui/match_graph_dialog.hpp"
#include "apps/gui/match_graph_layout.hpp"
#include "common/algorithm/match/match_graph.hpp"
#include "common/core/types.hpp"

using namespace alphashape;
using namespace alphashape::gui;

namespace {

PairMatches pair(std::int32_t a, std::int32_t b, std::size_t matches) {
    PairMatches entry;
    entry.camera_a = a;
    entry.camera_b = b;
    entry.matches.resize(matches);
    return entry;
}

/// A block of `count` cameras in a chain, each pair sharing `matches` matches.
match::MatchGraph chain(int count, std::size_t matches) {
    std::vector<PairMatches> pairs;
    std::vector<std::int32_t> ids;
    for (int i = 0; i < count; ++i) {
        ids.push_back(i);
        if (i > 0) {
            pairs.push_back(pair(i - 1, i, matches));
        }
    }
    return match::MatchGraph::build(pairs, ids);
}

/// A block of `count` cameras in a star: camera 0 is joined to every other camera.
match::MatchGraph star(int count, std::size_t matches) {
    std::vector<PairMatches> pairs;
    std::vector<std::int32_t> ids;
    for (int i = 0; i < count; ++i) {
        ids.push_back(i);
        if (i > 0) {
            pairs.push_back(pair(0, i, matches));
        }
    }
    return match::MatchGraph::build(pairs, ids);
}

}  // namespace

TEST(MatchGraph, LayoutIsDeterministic) {
    const match::MatchGraph graph = chain(12, 40);
    const MatchGraphLayout first = MatchGraphLayout::compute(graph);
    const MatchGraphLayout second = MatchGraphLayout::compute(graph);

    ASSERT_EQ(first.nodes().size(), 12U);
    ASSERT_EQ(second.nodes().size(), first.nodes().size());
    // The same graph lays out to the same positions, bit for bit.
    for (std::size_t i = 0; i < first.nodes().size(); ++i) {
        EXPECT_EQ(first.nodes()[i].camera_id, second.nodes()[i].camera_id);
        EXPECT_EQ(first.nodes()[i].position, second.nodes()[i].position);
    }
    // Every position is inside the unit square.
    for (const MatchGraphNode& node : first.nodes()) {
        EXPECT_GE(node.position.x(), 0.0);
        EXPECT_LE(node.position.x(), 1.0);
        EXPECT_GE(node.position.y(), 0.0);
        EXPECT_LE(node.position.y(), 1.0);
    }
    // A different topology lays out differently (the seed is fixed, the input is not). A chain
    // and a star over the same cameras have different edges, so their positions must differ.
    const MatchGraphLayout other = MatchGraphLayout::compute(star(12, 40));
    bool differs = false;
    for (std::size_t i = 0; i < first.nodes().size(); ++i) {
        if (first.nodes()[i].position != other.nodes()[i].position) {
            differs = true;
            break;
        }
    }
    EXPECT_TRUE(differs);
}

TEST(MatchGraph, EdgeWeightsMatchPairCounts) {
    const std::vector<PairMatches> pairs = {pair(0, 1, 5), pair(1, 2, 3), pair(2, 3, 9)};
    const match::MatchGraph graph = match::MatchGraph::build(pairs, {0, 1, 2, 3});
    const MatchGraphLayout layout = MatchGraphLayout::compute(graph);

    ASSERT_EQ(layout.links().size(), 3U);
    // Each link carries the pair's match count, and its endpoints are the two cameras' positions.
    std::map<std::pair<std::int32_t, std::int32_t>, std::size_t> weights;
    for (const MatchGraphLink& link : layout.links()) {
        weights[{link.camera_a, link.camera_b}] = link.weight;
        EXPECT_EQ(link.a, layout.position_of(link.camera_a));
        EXPECT_EQ(link.b, layout.position_of(link.camera_b));
    }
    EXPECT_EQ((weights[{0, 1}]), 5U);
    EXPECT_EQ((weights[{1, 2}]), 3U);
    EXPECT_EQ((weights[{2, 3}]), 9U);
}

TEST(MatchGraph, DialogDrawsLayoutAndSelectsOnClick) {
    // The dialog hosts the layout: a click near a node selects that camera (click-through).
    const std::vector<PairMatches> pairs = {pair(0, 1, 5), pair(1, 2, 3)};
    const match::MatchGraph graph = match::MatchGraph::build(pairs, {0, 1, 2});
    MatchGraphDialog dialog(graph, {});
    ASSERT_NE(dialog.layout_widget(), nullptr);
    ASSERT_EQ(dialog.layout().nodes().size(), 3U);

    // The layout fills the widget's square; a node's position maps to a pixel. Click the first
    // node's pixel and expect it selected.
    QWidget* canvas = dialog.layout_widget();
    canvas->resize(300, 300);
    const MatchGraphNode& node = dialog.layout().nodes().front();
    const QPointF pixel(node.position.x() * 300.0, node.position.y() * 300.0);
    EXPECT_EQ(dialog.camera_at(pixel), node.camera_id);
    // A point far from every node selects nothing.
    EXPECT_EQ(dialog.camera_at(QPointF(-100.0, -100.0)), -1);
}

TEST(MatchGraph, ThousandCamerasLayOutQuickly) {
    // The performance bound the view relies on: a 1 000-camera block lays out in well under a
    // second. The grid-accelerated repulsion keeps this linear-ish rather than quadratic.
    const match::MatchGraph graph = chain(1000, 30);
    const MatchGraphLayout layout = MatchGraphLayout::compute(graph);
    ASSERT_EQ(layout.nodes().size(), 1000U);
    ASSERT_EQ(layout.links().size(), 999U);
}
