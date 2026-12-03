#include "base/algorithm/kdtree.hpp"

#include <algorithm>
#include <limits>
#include <queue>
#include <utility>

#include "base/utils/error.hpp"

namespace alphashape {

namespace {

using Entry = std::pair<double, std::uint32_t>;  // (squared distance, point index)

constexpr std::uint32_t kLeafSize = 16;

}  // namespace

KdTree KdTree::build(const std::vector<Eigen::Vector3d>& points) {
    if (points.size() >= std::numeric_limits<std::uint32_t>::max()) {
        throw ValueError("kdtree: too many points");
    }
    KdTree tree;
    tree.points_ = points;
    tree.order_.resize(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        tree.order_[i] = static_cast<std::uint32_t>(i);
    }
    if (!points.empty()) {
        tree.nodes_.reserve(2 * (points.size() / kLeafSize + 1));
        tree.build_node(0, static_cast<std::uint32_t>(points.size()));
    }
    return tree;
}

std::uint32_t KdTree::build_node(std::uint32_t begin, std::uint32_t end) {
    const std::uint32_t self = static_cast<std::uint32_t>(nodes_.size());
    nodes_.emplace_back();
    if (end - begin <= kLeafSize) {
        nodes_[self].begin = begin;
        nodes_[self].end = end;
        return self;
    }
    Eigen::Vector3d lo = points_[order_[begin]];
    Eigen::Vector3d hi = lo;
    for (std::uint32_t i = begin + 1; i < end; ++i) {
        lo = lo.cwiseMin(points_[order_[i]]);
        hi = hi.cwiseMax(points_[order_[i]]);
    }
    int axis = 0;
    (hi - lo).maxCoeff(&axis);
    const std::uint32_t mid = begin + (end - begin) / 2;
    const auto first = order_.begin() + static_cast<std::ptrdiff_t>(begin);
    const auto nth = order_.begin() + static_cast<std::ptrdiff_t>(mid);
    const auto last = order_.begin() + static_cast<std::ptrdiff_t>(end);
    const auto& pts = points_;
    std::nth_element(first, nth, last, [&pts, axis](std::uint32_t a, std::uint32_t b) {
        const double va = pts[a][axis];
        const double vb = pts[b][axis];
        return va < vb || (va == vb && a < b);
    });
    const double split = points_[order_[mid]][axis];
    const std::uint32_t left = build_node(begin, mid);
    const std::uint32_t right = build_node(mid, end);
    nodes_[self].axis = axis;
    nodes_[self].split = split;
    nodes_[self].left = left;
    nodes_[self].right = right;
    return self;
}

struct KdTree::KnnState {
    Eigen::Vector3d q = Eigen::Vector3d::Zero();
    std::size_t k = 0;
    std::priority_queue<Entry> heap;  // max-heap: the worst kept candidate on top
};

struct KdTree::RadiusState {
    Eigen::Vector3d q = Eigen::Vector3d::Zero();
    double r2 = 0.0;
    std::vector<Entry> found;
};

void KdTree::search_knn(std::uint32_t node_index, KnnState& state) const {
    const Node& node = nodes_[node_index];
    if (node.axis < 0) {
        for (std::uint32_t i = node.begin; i < node.end; ++i) {
            const std::uint32_t p = order_[i];
            const double d2 = (points_[p] - state.q).squaredNorm();
            const Entry candidate(d2, p);
            if (state.heap.size() < state.k) {
                state.heap.push(candidate);
            } else if (candidate < state.heap.top()) {
                state.heap.pop();
                state.heap.push(candidate);
            }
        }
        return;
    }
    const double diff = state.q[node.axis] - node.split;
    const std::uint32_t near_child = diff < 0.0 ? node.left : node.right;
    const std::uint32_t far_child = diff < 0.0 ? node.right : node.left;
    search_knn(near_child, state);
    if (state.heap.size() < state.k || diff * diff <= state.heap.top().first) {
        search_knn(far_child, state);
    }
}

void KdTree::search_radius(std::uint32_t node_index, RadiusState& state) const {
    const Node& node = nodes_[node_index];
    if (node.axis < 0) {
        for (std::uint32_t i = node.begin; i < node.end; ++i) {
            const std::uint32_t p = order_[i];
            const double d2 = (points_[p] - state.q).squaredNorm();
            if (d2 <= state.r2) {
                state.found.emplace_back(d2, p);
            }
        }
        return;
    }
    const double diff = state.q[node.axis] - node.split;
    if (diff <= 0.0 || diff * diff <= state.r2) {
        search_radius(node.left, state);
    }
    if (diff >= 0.0 || diff * diff <= state.r2) {
        search_radius(node.right, state);
    }
}

namespace {

void emit(const std::vector<std::pair<double, std::uint32_t>>& sorted,
          std::vector<std::size_t>* idx, std::vector<double>* d2) {
    if (idx != nullptr) {
        idx->clear();
        idx->reserve(sorted.size());
    }
    if (d2 != nullptr) {
        d2->clear();
        d2->reserve(sorted.size());
    }
    for (const auto& e : sorted) {
        if (idx != nullptr) {
            idx->push_back(static_cast<std::size_t>(e.second));
        }
        if (d2 != nullptr) {
            d2->push_back(e.first);
        }
    }
}

}  // namespace

void KdTree::knn(const Eigen::Vector3d& q, int k, std::vector<std::size_t>* idx,
                 std::vector<double>* d2) const {
    std::vector<Entry> sorted;
    if (k > 0 && !nodes_.empty()) {
        KnnState state;
        state.q = q;
        state.k = std::min(static_cast<std::size_t>(k), points_.size());
        search_knn(0, state);
        sorted.resize(state.heap.size());
        for (std::size_t i = sorted.size(); i > 0; --i) {
            sorted[i - 1] = state.heap.top();
            state.heap.pop();
        }
    }
    emit(sorted, idx, d2);
}

void KdTree::radius_search(const Eigen::Vector3d& q, double radius, std::vector<std::size_t>* idx,
                           std::vector<double>* d2) const {
    std::vector<Entry> sorted;
    if (radius >= 0.0 && !nodes_.empty()) {
        RadiusState state;
        state.q = q;
        state.r2 = radius * radius;
        search_radius(0, state);
        sorted = std::move(state.found);
        std::sort(sorted.begin(), sorted.end());
    }
    emit(sorted, idx, d2);
}

}  // namespace alphashape
