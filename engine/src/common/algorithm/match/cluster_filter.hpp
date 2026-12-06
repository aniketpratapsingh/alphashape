#pragma once

// Repeated-pattern (cluster) filter for the matches of one pair.
//
// A facade of identical windows or a railing produces many keypoints in a small
// image area whose descriptors are interchangeable, so the matcher pairs them
// with the wrong copy. Such matches can be epipolar-consistent by accident. The
// filter grids each image's matched keypoints and drops the matches that fall in
// a cell holding more of the pair's matches than a real surface patch plausibly
// would.

#include <cstddef>
#include <vector>

#include "common/core/types.hpp"

namespace alphashape::match {

struct ClusterOptions {
    /// Grid cell edge in pixels (ours: 16).
    double cell_px = 16.0;
    /// A cell may hold at most this many of the pair's matches (ours: 8).
    std::size_t max_per_cell = 8;
};

/// Per input match: 1 = keep, 0 = it lies in an over-full cell of either image.
std::vector<unsigned char> cluster_keep_mask(const std::vector<KeypointMatch>& matches,
                                             const KeypointSet& set_a, const KeypointSet& set_b,
                                             const ClusterOptions& options);

/// The matches that pass cluster_keep_mask, in their original order.
std::vector<KeypointMatch> filter_clusters(const std::vector<KeypointMatch>& matches,
                                           const KeypointSet& set_a, const KeypointSet& set_b,
                                           const ClusterOptions& options);

}  // namespace alphashape::match
