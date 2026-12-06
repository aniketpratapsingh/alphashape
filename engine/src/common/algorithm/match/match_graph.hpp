#pragma once

// The matching graph: cameras are nodes, and two cameras are joined by an edge
// when verified matches link them. The edge weight is the number of matches.
// Built from TiePoints::matches, it answers the questions a user asks of a
// match run: how connected is each camera (degree), which pairs are only weakly
// tied (weak links), and does the block fall apart into islands (connected
// components, which a later alignment cannot register to each other).

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "common/core/types.hpp"

namespace alphashape::match {

/// One edge of the graph: camera_a < camera_b, `matches` > 0.
struct MatchGraphEdge {
    std::int32_t camera_a = -1;
    std::int32_t camera_b = -1;
    std::size_t matches = 0;
};

/// A connected component of the graph.
struct MatchGraphComponent {
    /// Camera ids, ascending.
    std::vector<std::int32_t> cameras;
    /// Number of edges inside the component.
    std::size_t edges = 0;
    /// Sum of the edge weights (matches) inside the component.
    std::size_t weight = 0;
};

class MatchGraph {
public:
    /// Build the graph. A pair listed twice contributes the sum of its matches;
    /// pairs without matches and pairs of a camera with itself are ignored.
    /// `camera_ids` lists cameras that are nodes even without an edge (they form
    /// single-camera components); cameras named by a pair are always nodes.
    static MatchGraph build(const std::vector<PairMatches>& matches,
                            const std::vector<std::int32_t>& camera_ids = {});

    /// Nodes, ascending camera id.
    const std::vector<std::int32_t>& cameras() const { return cameras_; }
    /// Edges sorted by (camera_a, camera_b).
    const std::vector<MatchGraphEdge>& edges() const { return edges_; }

    /// True when `camera_id` is a node.
    bool contains(std::int32_t camera_id) const;

    /// Number of distinct cameras `camera_id` shares matches with (0 for an
    /// unknown camera).
    std::size_t degree(std::int32_t camera_id) const;
    /// Total matches over the camera's edges (0 for an unknown camera).
    std::size_t weighted_degree(std::int32_t camera_id) const;
    /// Matches between two cameras, 0 when they share none (order-free).
    std::size_t weight(std::int32_t camera_a, std::int32_t camera_b) const;
    /// Neighbours of a camera with the match count, ascending neighbour id.
    std::vector<std::pair<std::int32_t, std::size_t>> neighbours(std::int32_t camera_id) const;

    /// Edges with fewer than `min_common_points` matches, in edge order.
    std::vector<MatchGraphEdge> weak_edges(std::size_t min_common_points) const;

    /// Connected components, largest first (by camera count, then weight, then
    /// lowest camera id), so components()[0] is the main block.
    std::vector<MatchGraphComponent> components() const;

private:
    /// Index of a camera in cameras_, or cameras_.size() when absent.
    std::size_t index_of(std::int32_t camera_id) const;

    std::vector<std::int32_t> cameras_;
    std::vector<MatchGraphEdge> edges_;
};

}  // namespace alphashape::match
