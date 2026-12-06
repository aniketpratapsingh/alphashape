#include "model/cloud/cleaning.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "base/algorithm/kdtree.hpp"
#include "base/utils/error.hpp"
#include "base/utils/omp.hpp"
#include "model/cloud/point_attributes.hpp"

namespace alphashape::cloud {
namespace {

constexpr int kComponentNeighbours = 16;

std::size_t find_root(std::vector<std::size_t>& parent, std::size_t x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

/// Appends point `i` of `src`, with every attribute `src` carries, to `dst`.
void append_point(PointCloud& dst, const PointCloud& src, std::size_t i) {
    dst.points.push_back(src.points[i]);
    if (!src.normals.empty()) {
        dst.normals.push_back(src.normals[i]);
    }
    if (!src.colours.empty()) {
        const auto first = src.colours.begin() + static_cast<std::ptrdiff_t>(3 * i);
        dst.colours.insert(dst.colours.end(), first, first + 3);
    }
    if (!src.confidence.empty()) {
        dst.confidence.push_back(src.confidence[i]);
    }
    if (!src.classes.empty()) {
        dst.classes.push_back(src.classes[i]);
    }
    if (!src.selected.empty()) {
        dst.selected.push_back(src.selected[i]);
    }
    if (!src.source_camera.empty()) {
        dst.source_camera.push_back(src.source_camera[i]);
    }
}

}  // namespace

std::vector<std::uint8_t> weak_by_confidence(const PointCloud& cloud, double min_confidence,
                                             double max_confidence) {
    if (!std::isfinite(min_confidence) || !std::isfinite(max_confidence)) {
        throw ValueError("confidence thresholds must be finite numbers");
    }
    if (min_confidence > max_confidence) {
        throw ValueError("min_confidence must not exceed max_confidence");
    }
    const bool use_min = min_confidence > 0.0;
    const bool use_max = max_confidence < 1.0;
    std::vector<std::uint8_t> weak(cloud.points.size(), 0);
    if (!use_min && !use_max) {
        return weak;
    }
    if (cloud.confidence.size() != cloud.points.size()) {
        throw ValueError("the point cloud has no confidence values to threshold");
    }
    for (std::size_t i = 0; i < weak.size(); ++i) {
        const double c = static_cast<double>(cloud.confidence[i]);
        if ((use_min && c < min_confidence) || (use_max && c > max_confidence)) {
            weak[i] = 1;
        }
    }
    return weak;
}

std::vector<std::uint8_t> small_components(const PointCloud& cloud, double radius,
                                           std::size_t min_points) {
    if (!std::isfinite(radius) || radius <= 0.0) {
        throw ValueError("component radius must be a positive number");
    }
    const std::size_t n = cloud.points.size();
    std::vector<std::uint8_t> small(n, 0);
    if (min_points <= 1 || n == 0) {
        return small;
    }
    const KdTree tree = KdTree::build(cloud.points);
    const int k = static_cast<int>(std::min<std::size_t>(n, kComponentNeighbours + 1));
    // The neighbour queries run in parallel; the unions run in index order so the
    // component structure never depends on the thread count.
    std::vector<std::vector<std::uint32_t>> links(n);
    const double r2 = radius * radius;
    const std::int64_t count = static_cast<std::int64_t>(n);
#pragma omp parallel for schedule(static)
    for (std::int64_t ii = 0; ii < count; ++ii) {
        const std::size_t i = static_cast<std::size_t>(ii);
        std::vector<std::size_t> idx;
        std::vector<double> d2;
        tree.knn(cloud.points[i], k, &idx, &d2);
        for (std::size_t m = 0; m < idx.size(); ++m) {
            if (idx[m] > i && d2[m] <= r2) {
                links[i].push_back(static_cast<std::uint32_t>(idx[m]));
            }
        }
    }
    std::vector<std::size_t> parent(n);
    std::iota(parent.begin(), parent.end(), std::size_t{0});
    for (std::size_t i = 0; i < n; ++i) {
        for (const std::uint32_t j : links[i]) {
            const std::size_t a = find_root(parent, i);
            const std::size_t b = find_root(parent, j);
            if (a != b) {
                parent[std::max(a, b)] = std::min(a, b);
            }
        }
    }
    std::vector<std::size_t> size(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        ++size[find_root(parent, i)];
    }
    for (std::size_t i = 0; i < n; ++i) {
        small[i] = size[find_root(parent, i)] < min_points ? 1 : 0;
    }
    return small;
}

std::uint64_t content_hash(const PointCloud& cloud) {
    std::uint64_t hash = 1469598103934665603ULL;
    const auto mix = [&hash](const unsigned char* bytes, std::size_t length) {
        for (std::size_t i = 0; i < length; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;
        }
    };
    const std::uint64_t count = cloud.points.size();
    mix(reinterpret_cast<const unsigned char*>(&count), sizeof(count));
    for (const Eigen::Vector3d& p : cloud.points) {
        mix(reinterpret_cast<const unsigned char*>(p.data()), 3 * sizeof(double));
    }
    return hash;
}

PointCloud split_removed(const PointCloud& cloud, const std::vector<std::uint8_t>& remove,
                         CompactionRecord& record) {
    validate_attributes(cloud);
    if (remove.size() != cloud.points.size()) {
        throw ValueError("split points: expected one removal flag per point");
    }
    PointCloud kept;
    record = CompactionRecord{};
    record.original_size = cloud.points.size();
    for (std::size_t i = 0; i < remove.size(); ++i) {
        if (remove[i] != 0) {
            append_point(record.removed, cloud, i);
            record.original_index.push_back(i);
        } else {
            append_point(kept, cloud, i);
        }
    }
    record.remaining_hash = content_hash(kept);
    return kept;
}

bool record_matches(const CompactionRecord& record, const PointCloud& remaining) {
    return remaining.points.size() + record.removed.points.size() == record.original_size &&
           content_hash(remaining) == record.remaining_hash;
}

PointCloud merge_removed(const PointCloud& remaining, const CompactionRecord& record) {
    if (!record_matches(record, remaining)) {
        throw ValueError("the point cloud changed since it was compacted; nothing to restore");
    }
    PointCloud merged;
    std::size_t from_removed = 0;
    std::size_t from_remaining = 0;
    for (std::size_t i = 0; i < record.original_size; ++i) {
        if (from_removed < record.original_index.size() &&
            record.original_index[from_removed] == i) {
            append_point(merged, record.removed, from_removed++);
        } else {
            append_point(merged, remaining, from_remaining++);
        }
    }
    return merged;
}

}  // namespace alphashape::cloud
