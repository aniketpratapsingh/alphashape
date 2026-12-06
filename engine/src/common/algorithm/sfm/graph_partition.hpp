#pragma once

// graph_partition.hpp -- cutting the camera graph into solvable groups.
//
// The camera graph (match/match_graph.hpp) has one node per camera and one edge
// per matched pair, weighted by the number of matches. Hierarchical SfM solves
// small groups of cameras independently and merges the groups afterwards, so
// the groups should be cut where the graph is weakest.
//
// The partition follows the hierarchical-mapping literature: take a maximum
// spanning forest of the graph (Kruskal, heaviest edges first), then repeatedly
// cut the lightest tree edge that splits an oversize tree into two reasonably
// balanced halves until every piece holds at most `max_group_size` cameras. The
// heavy edges, which carry most of the shared structure, stay inside a group;
// the cut edges are the weak links the merge step has to bridge. See
// J. L. Schonberger and J.-M. Frahm, "Structure-from-Motion Revisited"
// (CVPR 2016) and the clustering step of Schonberger et al., "Pixelwise View
// Selection for Unstructured Multi-View Stereo" (ECCV 2016).

#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/algorithm/match/match_graph.hpp"

namespace alphashape::sfm {

/// Partition the graph's cameras into groups of at most `max_group_size`
/// cameras (values below 3 are treated as 3: a smaller group cannot be solved).
/// A group never spans two connected components of the graph. Each group is
/// sorted ascending by camera id and groups are ordered by their lowest id, so
/// the result is deterministic. Every camera of the graph is in exactly one
/// group (an isolated camera is a group of one).
std::vector<std::vector<std::int32_t>> partition_camera_graph(const match::MatchGraph& graph,
                                                              std::size_t max_group_size);

}  // namespace alphashape::sfm
