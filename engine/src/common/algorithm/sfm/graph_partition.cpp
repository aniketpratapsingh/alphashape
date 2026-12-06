#include "common/algorithm/sfm/graph_partition.hpp"

#include <algorithm>
#include <numeric>
#include <tuple>
#include <utility>

namespace alphashape::sfm {
namespace {

/// A spanning-tree edge between two dense node indices.
struct TreeEdge {
    std::size_t a = 0;
    std::size_t b = 0;
    std::size_t weight = 0;
};

constexpr std::size_t kNone = static_cast<std::size_t>(-1);

std::size_t find_root(std::vector<std::size_t>& parent, std::size_t i) {
    while (parent[i] != i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}

/// Split a tree (`nodes`, sorted dense indices; `edges` joining them) into
/// groups of at most `max_size` nodes, appending the groups to `out`.
void split_tree(const std::vector<std::size_t>& nodes, const std::vector<TreeEdge>& edges,
                std::size_t max_size, std::vector<std::vector<std::size_t>>& out) {
    if (nodes.size() <= max_size) {
        out.push_back(nodes);
        return;
    }
    const std::size_t n = nodes.size();
    const auto local = [&](std::size_t node) {
        return static_cast<std::size_t>(std::lower_bound(nodes.begin(), nodes.end(), node) -
                                        nodes.begin());
    };
    // Adjacency in local indices: (neighbour, edge index).
    std::vector<std::vector<std::pair<std::size_t, std::size_t>>> adj(n);
    for (std::size_t e = 0; e < edges.size(); ++e) {
        const std::size_t a = local(edges[e].a);
        const std::size_t b = local(edges[e].b);
        adj[a].emplace_back(b, e);
        adj[b].emplace_back(a, e);
    }
    // Depth-first preorder from local node 0, with parent edges and subtree sizes.
    std::vector<std::size_t> parent(n, kNone);
    std::vector<std::size_t> parent_edge(n, kNone);
    std::vector<std::size_t> order;
    order.reserve(n);
    std::vector<std::size_t> stack{0};
    std::vector<std::uint8_t> seen(n, 0);
    seen[0] = 1;
    while (!stack.empty()) {
        const std::size_t v = stack.back();
        stack.pop_back();
        order.push_back(v);
        for (const auto& [w, e] : adj[v]) {
            if (seen[w] == 0) {
                seen[w] = 1;
                parent[w] = v;
                parent_edge[w] = e;
                stack.push_back(w);
            }
        }
    }
    std::vector<std::size_t> size(n, 1);
    for (std::size_t i = order.size(); i-- > 1;) {
        size[parent[order[i]]] += size[order[i]];
    }

    // Choose the cut: the lightest edge whose smaller side is not a sliver; if
    // every edge leaves a sliver (a star), the most balanced one.
    const std::size_t min_side = std::max<std::size_t>(1, max_size / 4);
    std::size_t best = kNone;
    std::size_t best_weight = 0;
    std::size_t best_small = 0;
    std::size_t fallback = kNone;
    std::size_t fallback_small = 0;
    for (std::size_t v = 1; v < n; ++v) {
        if (parent_edge[v] == kNone) {
            continue;  // not reached: the tree was not connected
        }
        const std::size_t small = std::min(size[v], n - size[v]);
        const std::size_t weight = edges[parent_edge[v]].weight;
        if (fallback == kNone || small > fallback_small) {
            fallback = v;
            fallback_small = small;
        }
        if (small < min_side) {
            continue;
        }
        if (best == kNone || weight < best_weight ||
            (weight == best_weight && small > best_small)) {
            best = v;
            best_weight = weight;
            best_small = small;
        }
    }
    const std::size_t cut = best != kNone ? best : fallback;
    if (cut == kNone) {
        out.push_back(nodes);  // no edge to cut (cannot happen for a tree)
        return;
    }

    // Mark the subtree below the cut.
    std::vector<std::uint8_t> below(n, 0);
    below[cut] = 1;
    for (const std::size_t v : order) {
        if (v != cut && parent[v] != kNone && below[parent[v]] != 0) {
            below[v] = 1;
        }
    }
    std::vector<std::size_t> nodes_a;
    std::vector<std::size_t> nodes_b;
    for (std::size_t i = 0; i < n; ++i) {
        if (below[i] != 0) {
            nodes_b.push_back(nodes[i]);
        } else {
            nodes_a.push_back(nodes[i]);
        }
    }
    std::vector<TreeEdge> edges_a;
    std::vector<TreeEdge> edges_b;
    for (std::size_t e = 0; e < edges.size(); ++e) {
        if (e == parent_edge[cut]) {
            continue;
        }
        if (below[local(edges[e].a)] != 0) {
            edges_b.push_back(edges[e]);
        } else {
            edges_a.push_back(edges[e]);
        }
    }
    split_tree(nodes_a, edges_a, max_size, out);
    split_tree(nodes_b, edges_b, max_size, out);
}

}  // namespace

std::vector<std::vector<std::int32_t>> partition_camera_graph(const match::MatchGraph& graph,
                                                              std::size_t max_group_size) {
    const std::size_t max_size = std::max<std::size_t>(3, max_group_size);
    const std::vector<std::int32_t>& ids = graph.cameras();
    const std::size_t n = ids.size();
    const auto index_of = [&](std::int32_t id) {
        return static_cast<std::size_t>(std::lower_bound(ids.begin(), ids.end(), id) -
                                        ids.begin());
    };

    // Maximum spanning forest: heaviest edges first, ties by camera ids.
    std::vector<match::MatchGraphEdge> sorted = graph.edges();
    std::sort(sorted.begin(), sorted.end(),
              [](const match::MatchGraphEdge& l, const match::MatchGraphEdge& r) {
                  return std::make_tuple(r.matches, l.camera_a, l.camera_b) <
                         std::make_tuple(l.matches, r.camera_a, r.camera_b);
              });
    std::vector<std::size_t> uf(n);
    std::iota(uf.begin(), uf.end(), std::size_t{0});
    std::vector<TreeEdge> forest;
    for (const match::MatchGraphEdge& edge : sorted) {
        const std::size_t a = index_of(edge.camera_a);
        const std::size_t b = index_of(edge.camera_b);
        const std::size_t ra = find_root(uf, a);
        const std::size_t rb = find_root(uf, b);
        if (ra != rb) {
            uf[std::max(ra, rb)] = std::min(ra, rb);
            forest.push_back(TreeEdge{a, b, edge.matches});
        }
    }

    // One tree per forest component, then split each tree.
    std::vector<std::vector<std::size_t>> tree_nodes(n);
    for (std::size_t i = 0; i < n; ++i) {
        tree_nodes[find_root(uf, i)].push_back(i);
    }
    std::vector<std::vector<TreeEdge>> tree_edges(n);
    for (const TreeEdge& e : forest) {
        tree_edges[find_root(uf, e.a)].push_back(e);
    }
    std::vector<std::vector<std::size_t>> pieces;
    for (std::size_t r = 0; r < n; ++r) {
        if (!tree_nodes[r].empty()) {
            split_tree(tree_nodes[r], tree_edges[r], max_size, pieces);
        }
    }

    std::vector<std::vector<std::int32_t>> groups;
    groups.reserve(pieces.size());
    for (const std::vector<std::size_t>& piece : pieces) {
        std::vector<std::int32_t> group;
        group.reserve(piece.size());
        for (const std::size_t node : piece) {
            group.push_back(ids[node]);
        }
        std::sort(group.begin(), group.end());
        groups.push_back(std::move(group));
    }
    std::sort(groups.begin(), groups.end(),
              [](const std::vector<std::int32_t>& l, const std::vector<std::int32_t>& r) {
                  return l.front() < r.front();
              });
    return groups;
}

}  // namespace alphashape::sfm
