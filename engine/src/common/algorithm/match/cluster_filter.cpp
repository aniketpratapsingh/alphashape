#include "common/algorithm/match/cluster_filter.hpp"

#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace alphashape::match {
namespace {

/// Pack a grid cell into one key. Keypoints can sit slightly outside the image,
/// so cell coordinates are signed; both halves keep their 32-bit pattern.
std::uint64_t cell_key(const Keypoint& keypoint, double cell_px) {
    const auto cx = static_cast<std::int32_t>(std::floor(static_cast<double>(keypoint.x) / cell_px));
    const auto cy = static_cast<std::int32_t>(std::floor(static_cast<double>(keypoint.y) / cell_px));
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(cx)) << 32) |
           static_cast<std::uint64_t>(static_cast<std::uint32_t>(cy));
}

}  // namespace

std::vector<unsigned char> cluster_keep_mask(const std::vector<KeypointMatch>& matches,
                                             const KeypointSet& set_a, const KeypointSet& set_b,
                                             const ClusterOptions& options) {
    std::unordered_map<std::uint64_t, std::size_t> count_a;
    std::unordered_map<std::uint64_t, std::size_t> count_b;
    for (const KeypointMatch& m : matches) {
        ++count_a[cell_key(set_a.keypoints[m.index_a], options.cell_px)];
        ++count_b[cell_key(set_b.keypoints[m.index_b], options.cell_px)];
    }
    std::vector<unsigned char> keep(matches.size(), 1);
    for (std::size_t i = 0; i < matches.size(); ++i) {
        const KeypointMatch& m = matches[i];
        if (count_a[cell_key(set_a.keypoints[m.index_a], options.cell_px)] > options.max_per_cell ||
            count_b[cell_key(set_b.keypoints[m.index_b], options.cell_px)] > options.max_per_cell) {
            keep[i] = 0;
        }
    }
    return keep;
}

std::vector<KeypointMatch> filter_clusters(const std::vector<KeypointMatch>& matches,
                                           const KeypointSet& set_a, const KeypointSet& set_b,
                                           const ClusterOptions& options) {
    const std::vector<unsigned char> keep = cluster_keep_mask(matches, set_a, set_b, options);
    std::vector<KeypointMatch> kept;
    kept.reserve(matches.size());
    for (std::size_t i = 0; i < matches.size(); ++i) {
        if (keep[i] != 0) {
            kept.push_back(matches[i]);
        }
    }
    return kept;
}

}  // namespace alphashape::match
