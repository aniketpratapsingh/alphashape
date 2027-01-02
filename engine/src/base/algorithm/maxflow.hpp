#pragma once

// Max-flow / min-cut on a directed graph with real capacities.
//
// FIFO push-relabel with periodic global relabelling (Cherkassky & Goldberg,
// "On implementing the push-relabel method for the maximum flow problem",
// Algorithmica 19, 1997). The solver is single-threaded with a fixed edge order
// and a FIFO queue, so the residual graph -- and therefore the min cut it
// reports -- is deterministic for a given edge insertion order.
//
// It serves both the orthomosaic seamline labelling (alpha-expansion moves on a
// pixel grid) and the graph-cuts surface reconstruction (labelling of
// tetrahedra). Both build the graph through add_edge(), call run() once, and read
// the cut with source_side().

#include <vector>

#include "base/platform/page_allocator.hpp"

namespace alphashape {

/// Capacities at or below this are treated as zero (edges are not stored,
/// residuals are not pushed through).
constexpr double kMaxFlowEps = 1e-11;

class MaxFlow {
public:
    /// A graph with `nodes` nodes numbered 0 .. nodes-1 and no edges.
    explicit MaxFlow(int nodes);

    /// Adds a directed edge u -> v of the given capacity (with a zero-capacity
    /// reverse arc). Capacities <= kMaxFlowEps are dropped.
    void add_edge(int u, int v, double capacity);

    /// Adds an undirected edge u -- v: capacity `capacity` in both directions
    /// (one arc pair, half the memory of two add_edge calls). Dropped when the
    /// capacity is <= kMaxFlowEps.
    void add_symmetric_edge(int u, int v, double capacity);

    /// Computes a maximum flow from `source` to `sink`. Call once.
    void run(int source, int sink);

    /// Residual reachability from `source` after run(): 1 for the nodes on the
    /// source side of the minimal min cut, 0 for the others.
    std::vector<char> source_side(int source) const;

private:
    void enqueue(int v);
    void discharge(int u);
    void relabel(int u);
    void global_relabel();

    platform::PageVector<int> head_;
    platform::PageVector<int> to_;
    platform::PageVector<int> next_;
    platform::PageVector<double> cap_;
    platform::PageVector<int> height_;
    platform::PageVector<int> current_;
    platform::PageVector<double> excess_;
    platform::PageVector<char> seen_;
    platform::PageVector<int> queue_;
    int nodes_ = 0;
    int source_ = -1;
    int sink_ = -1;
};

}  // namespace alphashape
