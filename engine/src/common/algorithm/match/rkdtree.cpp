#include "common/algorithm/match/rkdtree.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <numeric>
#include <queue>
#include <vector>

namespace alphashape::match::detail {
namespace {

// A tree node splits on one feature: the popcount (0..16) of two bytes of one
// 64-bit word of the packed descriptor. Points with feature <= threshold go
// left. A node with an empty mask is an arbitrary half-split used when no
// sampled feature separates the points (e.g. many identical descriptors); the
// search explores both of its children at no extra cost.
struct Node {
    std::uint64_t mask = 0;
    std::int32_t a = 0;  // internal: left child; leaf: first slot in `order`
    std::int32_t b = 0;  // internal: right child; leaf: one past the last slot
    std::uint8_t word = 0;
    std::uint8_t threshold = 0;
    bool leaf = false;
};

struct Tree {
    std::vector<Node> nodes;
    std::vector<std::uint32_t> order;  // descriptor indices, leaves own ranges
};

constexpr int kLeafSize = 4;         // descriptors per leaf
constexpr int kFeatureSamples = 5;   // random features tried per node

class RKDTreeIndex final : public DescriptorIndex {
public:
    RKDTreeIndex(const std::vector<Descriptor>& descriptors, int trees,
                 const TreeOptions& options, const char* kind)
        : checks_(std::max(1, options.checks)), kind_(kind) {
        packed_.reserve(descriptors.size());
        for (const Descriptor& d : descriptors) packed_.push_back(pack_descriptor(d));
        trees_.resize(static_cast<std::size_t>(trees));
        if (packed_.size() < 2) return;
        for (std::size_t t = 0; t < trees_.size(); ++t) {
            // Each tree owns an independent stream derived from the seed.
            SplitMix64 rng(options.seed + 0x632BE59BD9B4E019ULL * (t + 1));
            Tree& tree = trees_[t];
            tree.order.resize(packed_.size());
            std::iota(tree.order.begin(), tree.order.end(), 0U);
            tree.nodes.reserve(packed_.size());
            build(tree, 0, static_cast<std::int32_t>(packed_.size()), rng);
        }
    }

    void knn2(const Descriptor& query, int& best, int& second) const override {
        best = -1;
        second = -1;
        if (packed_.size() < 2) return;
        const PackedDescriptor q = pack_descriptor(query);

        struct Branch {
            float priority;
            std::int32_t tree;
            std::int32_t node;
        };
        // Min-heap on (priority, tree, node): ties are broken structurally so
        // the visiting order never depends on heap internals.
        const auto later = [](const Branch& x, const Branch& y) {
            if (x.priority != y.priority) return x.priority > y.priority;
            if (x.tree != y.tree) return x.tree > y.tree;
            return x.node > y.node;
        };
        std::priority_queue<Branch, std::vector<Branch>, decltype(later)> heap(later);
        for (std::size_t t = 0; t < trees_.size(); ++t) {
            heap.push(Branch{0.0F, static_cast<std::int32_t>(t), 0});
        }

        Top2 top;
        int leaves = 0;
        // Keep going past the budget only while fewer than two distinct
        // candidates have been seen, so a result exists whenever n >= 2.
        while (!heap.empty() && (leaves < checks_ || top.second < 0)) {
            Branch branch = heap.top();
            heap.pop();
            const Tree& tree = trees_[static_cast<std::size_t>(branch.tree)];
            std::int32_t node_index = branch.node;
            while (!tree.nodes[static_cast<std::size_t>(node_index)].leaf) {
                const Node& node = tree.nodes[static_cast<std::size_t>(node_index)];
                std::int32_t near = node.a;
                std::int32_t far = node.b;
                float margin = 0.0F;
                if (node.mask != 0) {
                    const int feature = std::popcount(q[node.word] & node.mask);
                    const float edge = static_cast<float>(node.threshold) + 0.5F;
                    if (feature <= node.threshold) {
                        margin = edge - static_cast<float>(feature);
                    } else {
                        std::swap(near, far);
                        margin = static_cast<float>(feature) - edge;
                    }
                }
                heap.push(Branch{branch.priority + margin, branch.tree, far});
                node_index = near;
            }
            const Node& leaf = tree.nodes[static_cast<std::size_t>(node_index)];
            for (std::int32_t slot = leaf.a; slot < leaf.b; ++slot) {
                const std::uint32_t index = tree.order[static_cast<std::size_t>(slot)];
                top.offer(packed_distance(q, packed_[index]), static_cast<int>(index));
            }
            ++leaves;
        }
        best = top.best;
        second = top.second;
    }

    const char* kind() const override { return kind_; }

private:
    int feature_value(const PackedDescriptor& d, std::uint8_t word, std::uint64_t mask) const {
        return std::popcount(d[word] & mask);
    }

    // Builds the subtree over tree.order[begin, end); returns its node index.
    std::int32_t build(Tree& tree, std::int32_t begin, std::int32_t end, SplitMix64& rng) {
        const std::int32_t self = static_cast<std::int32_t>(tree.nodes.size());
        tree.nodes.emplace_back();
        if (end - begin <= kLeafSize) {
            Node& leaf = tree.nodes[static_cast<std::size_t>(self)];
            leaf.leaf = true;
            leaf.a = begin;
            leaf.b = end;
            return self;
        }

        // Sample a few random features and keep the one with the largest
        // variance over this node's points (the most discriminating split).
        const std::int64_t count = end - begin;
        std::int64_t best_variance = 0;
        std::uint8_t best_word = 0;
        std::uint64_t best_mask = 0;
        std::int64_t best_sum = 0;
        for (int s = 0; s < kFeatureSamples; ++s) {
            const std::uint8_t word = static_cast<std::uint8_t>(rng.below(static_cast<std::uint32_t>(kIndexWords)));
            const std::uint32_t first = rng.below(8);
            const std::uint32_t other = (first + 1 + rng.below(7)) % 8;
            const std::uint64_t mask = (0xFFULL << (8 * first)) | (0xFFULL << (8 * other));
            std::int64_t sum = 0;
            std::int64_t sum_sq = 0;
            for (std::int32_t i = begin; i < end; ++i) {
                const std::int64_t v = feature_value(
                    packed_[tree.order[static_cast<std::size_t>(i)]], word, mask);
                sum += v;
                sum_sq += v * v;
            }
            const std::int64_t variance = count * sum_sq - sum * sum;  // count^2 * var
            if (variance > best_variance) {
                best_variance = variance;
                best_word = word;
                best_mask = mask;
                best_sum = sum;
            }
        }

        std::int32_t mid = begin + (end - begin) / 2;
        Node node;
        if (best_variance > 0) {
            // floor(mean): at least one point is <= it and, because the
            // variance is positive, at least one is above it.
            const std::int64_t threshold = best_sum / count;
            auto* first = tree.order.data() + begin;
            auto* last = tree.order.data() + end;
            auto* split = std::partition(first, last, [&](std::uint32_t index) {
                return feature_value(packed_[index], best_word, best_mask) <= threshold;
            });
            mid = begin + static_cast<std::int32_t>(split - first);
            node.mask = best_mask;
            node.word = best_word;
            node.threshold = static_cast<std::uint8_t>(threshold);
        }
        const std::int32_t left = build(tree, begin, mid, rng);
        const std::int32_t right = build(tree, mid, end, rng);
        node.a = left;
        node.b = right;
        tree.nodes[static_cast<std::size_t>(self)] = node;
        return self;
    }

    std::vector<PackedDescriptor> packed_;
    std::vector<Tree> trees_;
    int checks_;
    const char* kind_;
};

}  // namespace

std::unique_ptr<DescriptorIndex> make_rkdtree(const std::vector<Descriptor>& descriptors,
                                              int trees, const TreeOptions& options,
                                              const char* kind) {
    return std::make_unique<RKDTreeIndex>(descriptors, trees, options, kind);
}

}  // namespace alphashape::match::detail
