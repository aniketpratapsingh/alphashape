#pragma once

// MatchGraphLayout: a deterministic force-directed layout of the matching graph.
//
// The matching graph (common/algorithm/match/match_graph.hpp) says which cameras share verified
// matches and how many. This turns that graph into positions a view can draw: cameras are nodes,
// an edge pulls two cameras together in proportion to its match count, and every pair of cameras
// pushes apart. The result is a picture of the block: a well-connected cluster sits together and
// an island drifts away from the rest.
//
// Determinism. The layout is a pure function of the graph. The initial positions come from a
// fixed-seed generator and every loop runs in a fixed order, so the same graph always yields the
// same positions, bit for bit. That is what lets a test assert on the result and what keeps the
// view stable when it is reopened.
//
// Cost. Repulsion is evaluated through a uniform grid, so a 1 000-camera block lays out in well
// under a second rather than the quadratic time a naive all-pairs loop would take.

#include <cstddef>
#include <cstdint>
#include <vector>

#include <QPointF>

#include "common/algorithm/match/match_graph.hpp"

namespace alphashape::gui {

/// One laid-out camera. `position` is in the unit square [0, 1] x [0, 1].
struct MatchGraphNode {
    std::int32_t camera_id = -1;
    QPointF position;
};

/// One laid-out edge, with both endpoints resolved to their positions.
struct MatchGraphLink {
    std::int32_t camera_a = -1;
    std::int32_t camera_b = -1;
    /// The number of matches between the two cameras (the edge weight).
    std::size_t weight = 0;
    QPointF a;
    QPointF b;
};

class MatchGraphLayout {
public:
    /// The iteration count the view uses. Fixed so the layout is reproducible.
    static constexpr int kDefaultIterations = 200;

    /// Lay out `graph`. `iterations` is exposed for tests; the view uses the default.
    static MatchGraphLayout compute(const match::MatchGraph& graph,
                                    int iterations = kDefaultIterations);

    const std::vector<MatchGraphNode>& nodes() const { return nodes_; }
    const std::vector<MatchGraphLink>& links() const { return links_; }
    bool empty() const { return nodes_.empty(); }

    /// The position of a camera, or a default QPointF when it is not a node.
    QPointF position_of(std::int32_t camera_id) const;

private:
    std::vector<MatchGraphNode> nodes_;
    std::vector<MatchGraphLink> links_;
};

}  // namespace alphashape::gui
