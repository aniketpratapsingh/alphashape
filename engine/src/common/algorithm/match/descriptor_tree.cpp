#include "common/algorithm/match/descriptor_tree.hpp"

#include <algorithm>

namespace alphashape::match {
namespace {

class BruteForceIndex final : public DescriptorIndex {
public:
    explicit BruteForceIndex(const std::vector<Descriptor>& descriptors) {
        packed_.reserve(descriptors.size());
        for (const Descriptor& d : descriptors) packed_.push_back(detail::pack_descriptor(d));
    }

    void knn2(const Descriptor& query, int& best, int& second) const override {
        best = -1;
        second = -1;
        if (packed_.size() < 2) return;
        const detail::PackedDescriptor q = detail::pack_descriptor(query);
        detail::Top2 top;
        for (std::size_t i = 0; i < packed_.size(); ++i) {
            top.offer(detail::packed_distance(q, packed_[i]), static_cast<int>(i));
        }
        best = top.best;
        second = top.second;
    }

    const char* kind() const override { return "bruteforce"; }

private:
    std::vector<detail::PackedDescriptor> packed_;
};

}  // namespace

std::unique_ptr<DescriptorIndex> build_bruteforce(const std::vector<Descriptor>& descriptors) {
    return std::make_unique<BruteForceIndex>(descriptors);
}

std::unique_ptr<DescriptorIndex> build_kdtree(const std::vector<Descriptor>& descriptors,
                                              const TreeOptions& options) {
    return detail::make_rkdtree(descriptors, 1, options, "kdtree");
}

std::unique_ptr<DescriptorIndex> build_rkdtree(const std::vector<Descriptor>& descriptors,
                                               const TreeOptions& options) {
    return detail::make_rkdtree(descriptors, std::max(1, options.trees), options, "rkdtree");
}

std::unique_ptr<DescriptorIndex> build_hctree(const std::vector<Descriptor>& descriptors,
                                              const TreeOptions& options) {
    return detail::make_hctree(descriptors, options);
}

std::unique_ptr<DescriptorIndex> build_default(const std::vector<Descriptor>& descriptors,
                                               const TreeOptions& options) {
    if (descriptors.size() <= kBruteForceMaxKeys) return build_bruteforce(descriptors);
    if (descriptors.size() <= kHcTreeMaxKeys) return build_hctree(descriptors, options);
    return build_rkdtree(descriptors, options);
}

}  // namespace alphashape::match
