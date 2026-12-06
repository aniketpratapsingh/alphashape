#include "common/algorithm/match/match_graph.hpp"

#include <algorithm>
#include <numeric>
#include <tuple>

namespace alphashape::match {
namespace {

/// Union-find with path halving; the root of a set is its smallest index.
class DisjointSets {
public:
    explicit DisjointSets(std::size_t count) : parent_(count) {
        std::iota(parent_.begin(), parent_.end(), std::size_t{0});
    }

    std::size_t find(std::size_t node) {
        while (parent_[node] != node) {
            parent_[node] = parent_[parent_[node]];
            node = parent_[node];
        }
        return node;
    }

    void join(std::size_t a, std::size_t b) {
        a = find(a);
        b = find(b);
        if (a == b) {
            return;
        }
        if (a < b) {
            parent_[b] = a;
        } else {
            parent_[a] = b;
        }
    }

private:
    std::vector<std::size_t> parent_;
};

}  // namespace

MatchGraph MatchGraph::build(const std::vector<PairMatches>& matches,
                             const std::vector<std::int32_t>& camera_ids) {
    MatchGraph graph;
    graph.cameras_ = camera_ids;
    std::vector<MatchGraphEdge> raw;
    raw.reserve(matches.size());
    for (const PairMatches& pair : matches) {
        if (pair.matches.empty() || pair.camera_a == pair.camera_b) {
            continue;
        }
        MatchGraphEdge edge;
        edge.camera_a = std::min(pair.camera_a, pair.camera_b);
        edge.camera_b = std::max(pair.camera_a, pair.camera_b);
        edge.matches = pair.matches.size();
        raw.push_back(edge);
        graph.cameras_.push_back(edge.camera_a);
        graph.cameras_.push_back(edge.camera_b);
    }
    std::sort(graph.cameras_.begin(), graph.cameras_.end());
    graph.cameras_.erase(std::unique(graph.cameras_.begin(), graph.cameras_.end()),
                         graph.cameras_.end());

    std::sort(raw.begin(), raw.end(), [](const MatchGraphEdge& l, const MatchGraphEdge& r) {
        return std::tie(l.camera_a, l.camera_b) < std::tie(r.camera_a, r.camera_b);
    });
    for (const MatchGraphEdge& edge : raw) {
        if (!graph.edges_.empty() && graph.edges_.back().camera_a == edge.camera_a &&
            graph.edges_.back().camera_b == edge.camera_b) {
            graph.edges_.back().matches += edge.matches;
        } else {
            graph.edges_.push_back(edge);
        }
    }
    return graph;
}

std::size_t MatchGraph::index_of(std::int32_t camera_id) const {
    const auto it = std::lower_bound(cameras_.begin(), cameras_.end(), camera_id);
    if (it == cameras_.end() || *it != camera_id) {
        return cameras_.size();
    }
    return static_cast<std::size_t>(it - cameras_.begin());
}

bool MatchGraph::contains(std::int32_t camera_id) const {
    return index_of(camera_id) != cameras_.size();
}

std::size_t MatchGraph::degree(std::int32_t camera_id) const {
    std::size_t count = 0;
    for (const MatchGraphEdge& edge : edges_) {
        if (edge.camera_a == camera_id || edge.camera_b == camera_id) {
            ++count;
        }
    }
    return count;
}

std::size_t MatchGraph::weighted_degree(std::int32_t camera_id) const {
    std::size_t total = 0;
    for (const MatchGraphEdge& edge : edges_) {
        if (edge.camera_a == camera_id || edge.camera_b == camera_id) {
            total += edge.matches;
        }
    }
    return total;
}

std::size_t MatchGraph::weight(std::int32_t camera_a, std::int32_t camera_b) const {
    const std::int32_t lo = std::min(camera_a, camera_b);
    const std::int32_t hi = std::max(camera_a, camera_b);
    const auto it = std::lower_bound(
        edges_.begin(), edges_.end(), std::make_pair(lo, hi),
        [](const MatchGraphEdge& edge, const std::pair<std::int32_t, std::int32_t>& key) {
            return std::tie(edge.camera_a, edge.camera_b) < std::tie(key.first, key.second);
        });
    if (it == edges_.end() || it->camera_a != lo || it->camera_b != hi) {
        return 0;
    }
    return it->matches;
}

std::vector<std::pair<std::int32_t, std::size_t>> MatchGraph::neighbours(
    std::int32_t camera_id) const {
    std::vector<std::pair<std::int32_t, std::size_t>> out;
    for (const MatchGraphEdge& edge : edges_) {
        if (edge.camera_a == camera_id) {
            out.emplace_back(edge.camera_b, edge.matches);
        } else if (edge.camera_b == camera_id) {
            out.emplace_back(edge.camera_a, edge.matches);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<MatchGraphEdge> MatchGraph::weak_edges(std::size_t min_common_points) const {
    std::vector<MatchGraphEdge> weak;
    for (const MatchGraphEdge& edge : edges_) {
        if (edge.matches < min_common_points) {
            weak.push_back(edge);
        }
    }
    return weak;
}

std::vector<MatchGraphComponent> MatchGraph::components() const {
    DisjointSets sets(cameras_.size());
    for (const MatchGraphEdge& edge : edges_) {
        sets.join(index_of(edge.camera_a), index_of(edge.camera_b));
    }
    // Roots are the smallest member index, so ascending root order is ascending
    // lowest camera id; map each root to its slot in `out`.
    std::vector<std::size_t> slot(cameras_.size(), cameras_.size());
    std::vector<MatchGraphComponent> out;
    for (std::size_t i = 0; i < cameras_.size(); ++i) {
        const std::size_t root = sets.find(i);
        if (slot[root] == cameras_.size()) {
            slot[root] = out.size();
            out.emplace_back();
        }
        out[slot[root]].cameras.push_back(cameras_[i]);
    }
    for (const MatchGraphEdge& edge : edges_) {
        MatchGraphComponent& component = out[slot[sets.find(index_of(edge.camera_a))]];
        ++component.edges;
        component.weight += edge.matches;
    }
    std::stable_sort(out.begin(), out.end(),
                     [](const MatchGraphComponent& l, const MatchGraphComponent& r) {
                         if (l.cameras.size() != r.cameras.size()) {
                             return l.cameras.size() > r.cameras.size();
                         }
                         return l.weight > r.weight;
                     });
    return out;
}

}  // namespace alphashape::match
