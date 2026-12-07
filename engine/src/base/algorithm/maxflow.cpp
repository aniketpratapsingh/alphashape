// Push-relabel max-flow -- see maxflow.hpp.

#include "base/algorithm/maxflow.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace alphashape {

MaxFlow::MaxFlow(int nodes)
    : head_(static_cast<std::size_t>(nodes), -1),
      height_(static_cast<std::size_t>(nodes), 0),
      current_(static_cast<std::size_t>(nodes), -1),
      excess_(static_cast<std::size_t>(nodes), 0.0),
      seen_(static_cast<std::size_t>(nodes), 0) {}

void MaxFlow::add_edge(int u, int v, double capacity) {
    if (capacity <= kMaxFlowEps) {
        return;
    }
    const int a = static_cast<int>(to_.size());
    to_.push_back(v);
    cap_.push_back(capacity);
    next_.push_back(head_[static_cast<std::size_t>(u)]);
    head_[static_cast<std::size_t>(u)] = a;
    to_.push_back(u);
    cap_.push_back(0.0);
    next_.push_back(head_[static_cast<std::size_t>(v)]);
    head_[static_cast<std::size_t>(v)] = a + 1;
}

void MaxFlow::add_symmetric_edge(int u, int v, double capacity) {
    if (capacity <= kMaxFlowEps) {
        return;
    }
    const int a = static_cast<int>(to_.size());
    to_.push_back(v);
    cap_.push_back(capacity);
    next_.push_back(head_[static_cast<std::size_t>(u)]);
    head_[static_cast<std::size_t>(u)] = a;
    to_.push_back(u);
    cap_.push_back(capacity);
    next_.push_back(head_[static_cast<std::size_t>(v)]);
    head_[static_cast<std::size_t>(v)] = a + 1;
}

void MaxFlow::run(int source, int sink) {
    source_ = source;
    sink_ = sink;
    nodes_ = static_cast<int>(head_.size());
    height_[static_cast<std::size_t>(source)] = nodes_;
    for (int e = head_[static_cast<std::size_t>(source)]; e != -1;
         e = next_[static_cast<std::size_t>(e)]) {
        const std::size_t es = static_cast<std::size_t>(e);
        const double capacity = cap_[es];
        if (capacity > kMaxFlowEps) {
            cap_[es] = 0.0;
            cap_[es ^ 1] += capacity;
            excess_[static_cast<std::size_t>(to_[es])] += capacity;
        }
    }
    global_relabel();
    std::size_t head = 0;
    std::size_t discharges_since_relabel = 0;
    while (head < queue_.size()) {
        const int u = queue_[head++];
        seen_[static_cast<std::size_t>(u)] = 0;
        discharge(u);
        if (excess_[static_cast<std::size_t>(u)] > kMaxFlowEps &&
            height_[static_cast<std::size_t>(u)] < 2 * nodes_) {
            enqueue(u);  // still pumpable; a capped node is done
        }
        // Periodic global relabeling bounds the relabel work on dense grids.
        if (++discharges_since_relabel > 4u * static_cast<std::size_t>(nodes_)) {
            global_relabel();
            head = 0;
            discharges_since_relabel = 0;
        }
        if (head > 8u * static_cast<std::size_t>(nodes_) && head * 2 > queue_.size()) {
            queue_.erase(queue_.begin(),
                         queue_.begin() + static_cast<std::ptrdiff_t>(head));
            head = 0;  // bound the queue's memory on pathological inputs
        }
    }
}

/// Residual reachability from `source`: the cut's source side, i.e. the
/// cells that take the new label in an alpha-expansion move.
std::vector<char> MaxFlow::source_side(int source) const {
    std::vector<char> side(head_.size(), 0);
    std::vector<int> stack;
    stack.push_back(source);
    side[static_cast<std::size_t>(source)] = 1;
    while (!stack.empty()) {
        const int u = stack.back();
        stack.pop_back();
        for (int e = head_[static_cast<std::size_t>(u)]; e != -1;
             e = next_[static_cast<std::size_t>(e)]) {
            const std::size_t es = static_cast<std::size_t>(e);
            const int v = to_[es];
            if (cap_[es] > kMaxFlowEps && side[static_cast<std::size_t>(v)] == 0) {
                side[static_cast<std::size_t>(v)] = 1;
                stack.push_back(v);
            }
        }
    }
    return side;
}


void MaxFlow::enqueue(int v) {
    const std::size_t vs = static_cast<std::size_t>(v);
    if (seen_[vs] != 0) {
        return;
    }
    seen_[vs] = 1;
    queue_.push_back(v);
}

void MaxFlow::discharge(int u) {
    const std::size_t us = static_cast<std::size_t>(u);
    // A node whose height reaches the top cannot reach the sink: its excess
    // is already on the source side of the cut, so it stays put. This caps
    // the relabel/push loop and guarantees termination.
    while (excess_[us] > kMaxFlowEps && height_[us] < 2 * nodes_) {
        if (current_[us] == -1) {
            relabel(u);
            current_[us] = head_[us];
            continue;
        }
        const int e = current_[us];
        const std::size_t es = static_cast<std::size_t>(e);
        const int v = to_[es];
        if (cap_[es] > kMaxFlowEps && height_[us] == height_[static_cast<std::size_t>(v)] + 1) {
            const double delta = std::min(excess_[us], cap_[es]);
            cap_[es] -= delta;
            cap_[es ^ 1] += delta;
            excess_[us] -= delta;
            excess_[static_cast<std::size_t>(v)] += delta;
            if (v != source_ && v != sink_) {
                enqueue(v);
            }
        } else {
            current_[us] = next_[es];
        }
    }
}

void MaxFlow::relabel(int u) {
    const std::size_t us = static_cast<std::size_t>(u);
    int best = 2 * nodes_;
    for (int e = head_[us]; e != -1; e = next_[static_cast<std::size_t>(e)]) {
        const std::size_t es = static_cast<std::size_t>(e);
        if (cap_[es] > kMaxFlowEps) {
            best = std::min(best, height_[static_cast<std::size_t>(to_[es])] + 1);
        }
    }
    height_[us] = best;
}

/// Recompute exact heights by a backward BFS from the sink over the residual
/// graph: height[v] is the residual distance to the sink, and nodes that
/// cannot reach it get nodes_ + 1. Draining and requeuing the active set
/// keeps FIFO behaviour with exact labels, which collapses the relabel work.
void MaxFlow::global_relabel() {
    std::fill(height_.begin(), height_.end(), nodes_ + 1);
    std::fill(current_.begin(), current_.end(), -1);
    height_[static_cast<std::size_t>(sink_)] = 0;
    std::vector<int> bfs;
    bfs.push_back(sink_);
    std::size_t head = 0;
    while (head < bfs.size()) {
        const int u = bfs[head++];
        const int next_height = height_[static_cast<std::size_t>(u)] + 1;
        for (int e = head_[static_cast<std::size_t>(u)]; e != -1;
             e = next_[static_cast<std::size_t>(e)]) {
            const std::size_t es = static_cast<std::size_t>(e);
            // The reverse edge v -> u has residual capacity cap_[es ^ 1].
            if (cap_[es ^ 1] > kMaxFlowEps &&
                height_[static_cast<std::size_t>(to_[es])] == nodes_ + 1) {
                height_[static_cast<std::size_t>(to_[es])] = next_height;
                bfs.push_back(to_[es]);
            }
        }
    }
    height_[static_cast<std::size_t>(source_)] = nodes_;
    queue_.clear();
    for (int v = 0; v < nodes_; ++v) {
        const std::size_t vs = static_cast<std::size_t>(v);
        seen_[vs] = 0;
        if (v != source_ && v != sink_ && excess_[vs] > kMaxFlowEps) {
            enqueue(v);
        }
    }
}

}  // namespace alphashape
