#pragma once

// Point-cloud clean-up: confidence thresholds, small-component (speckle)
// detection, and removing/restoring flagged points.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "model/mesh/point_cloud.hpp"

namespace alphashape::cloud {

/// One flag per point, nonzero where `confidence < min_confidence` or, when
/// `max_confidence < 1`, `confidence > max_confidence`. A maximum of 1 (the
/// default) means "no upper bound", so clouds whose confidence is a view count
/// rather than a 0..1 score are not wiped. Throws ValueError when a threshold
/// is active (min > 0 or max < 1) but the cloud has no confidence, or when
/// min > max or a bound is not finite.
std::vector<std::uint8_t> weak_by_confidence(const PointCloud& cloud, double min_confidence,
                                             double max_confidence);

/// One flag per point, nonzero where the point belongs to a connected component of
/// fewer than `min_points` points. Two points are connected when they are within
/// `radius` of each other, judged over each point's 16 nearest neighbours
/// (union-find over those edges). Throws ValueError for a non-positive radius.
std::vector<std::uint8_t> small_components(const PointCloud& cloud, double radius,
                                           std::size_t min_points);

/// Everything needed to put removed points back where they were.
struct CompactionRecord {
    /// The removed points with every attribute, in their original order.
    PointCloud removed;
    /// Position in the original cloud of each removed point (ascending).
    std::vector<std::size_t> original_index;
    /// Size of the cloud before the removal.
    std::size_t original_size = 0;
    /// content_hash of the cloud that was left behind.
    std::uint64_t remaining_hash = 0;
};

/// FNV-1a over the point count and the coordinate bytes: detects that the cloud a
/// record was made for has since been replaced.
std::uint64_t content_hash(const PointCloud& cloud);

/// Splits `cloud` by `remove` (one flag per point): returns the kept points, and
/// fills `record` with the rest. Attributes are sliced alongside, so an attribute
/// vector that is empty stays empty.
PointCloud split_removed(const PointCloud& cloud, const std::vector<std::uint8_t>& remove,
                         CompactionRecord& record);

/// True when `record` was made for exactly this remaining cloud.
bool record_matches(const CompactionRecord& record, const PointCloud& remaining);

/// The cloud before the removal: `remaining` with the record's points merged back
/// at their original positions, bit for bit. Throws ValueError when the record does
/// not match `remaining`.
PointCloud merge_removed(const PointCloud& remaining, const CompactionRecord& record);

}  // namespace alphashape::cloud
