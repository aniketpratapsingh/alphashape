#include "common/algorithm/point_cloud/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <utility>

#include <Eigen/Core>

#include "base/algorithm/kdtree.hpp"
#include "base/utils/error.hpp"

namespace alphashape::cloud {
namespace {

/// The neighbour rank whose distance defines the spacing (the 6th nearest).
constexpr std::size_t kSpacingNeighbour = 6;
/// At most this many query points are used for the spacing estimate.
constexpr std::size_t kSpacingQueries = 20000;
/// Largest |coordinate / spacing| the integer cell grid represents safely.
constexpr double kMaxCell = 4.0e18;

struct CellKey {
    std::int64_t x = 0;
    std::int64_t y = 0;
    std::int64_t z = 0;
    bool operator==(const CellKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct CellHash {
    std::size_t operator()(const CellKey& k) const {
        std::uint64_t h = static_cast<std::uint64_t>(k.x) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<std::uint64_t>(k.y) + 0x7F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<std::uint64_t>(k.z) + 0x9E3779B9ULL + (h << 6) + (h >> 2);
        return static_cast<std::size_t>(h);
    }
};

struct Cell {
    std::size_t best = 0;
    double best_d2 = 0.0;
    bool best_preferred = false;
    float max_confidence = 0.0F;
};

CellKey cell_of(const Eigen::Vector3d& p, double spacing) {
    const double fx = std::floor(p.x() / spacing);
    const double fy = std::floor(p.y() / spacing);
    const double fz = std::floor(p.z() / spacing);
    if (!(std::fabs(fx) < kMaxCell && std::fabs(fy) < kMaxCell && std::fabs(fz) < kMaxCell)) {
        throw ValueError("point spacing is too small for the extent of the point cloud");
    }
    return CellKey{static_cast<std::int64_t>(fx), static_cast<std::int64_t>(fy),
                   static_cast<std::int64_t>(fz)};
}

double centre_d2(const Eigen::Vector3d& p, const CellKey& key, double spacing) {
    const double cx = (static_cast<double>(key.x) + 0.5) * spacing;
    const double cy = (static_cast<double>(key.y) + 0.5) * spacing;
    const double cz = (static_cast<double>(key.z) + 0.5) * spacing;
    const double dx = p.x() - cx;
    const double dy = p.y() - cy;
    const double dz = p.z() - cz;
    return dx * dx + dy * dy + dz * dz;
}

}  // namespace

double estimate_spacing(const PointCloud& cloud) {
    const std::size_t n = cloud.points.size();
    if (n < 2) {
        return 0.0;
    }
    const KdTree tree = KdTree::build(cloud.points);
    const std::size_t stride = std::max<std::size_t>(1, n / kSpacingQueries);
    const int k = static_cast<int>(std::min<std::size_t>(n, kSpacingNeighbour + 1));
    std::vector<double> distances;
    distances.reserve(n / stride + 1);
    std::vector<std::size_t> idx;
    std::vector<double> d2;
    for (std::size_t i = 0; i < n; i += stride) {
        tree.knn(cloud.points[i], k, &idx, &d2);
        if (!d2.empty()) {
            distances.push_back(std::sqrt(d2.back()));
        }
    }
    if (distances.empty()) {
        return 0.0;
    }
    const auto mid = distances.begin() + static_cast<std::ptrdiff_t>(distances.size() / 2);
    std::nth_element(distances.begin(), mid, distances.end());
    return *mid;
}

SampleResult sample_indices(const PointCloud& cloud, double spacing,
                            const SampleSelection& selection) {
    if (!std::isfinite(spacing) || spacing <= 0.0) {
        throw ValueError("point spacing must be a positive number");
    }
    const std::size_t n = cloud.points.size();
    if (!selection.thin.empty() && selection.thin.size() != n) {
        throw ValueError("sampling: the thin mask must have one entry per point");
    }
    if (!selection.prefer.empty() && selection.prefer.size() != n) {
        throw ValueError("sampling: the preference mask must have one entry per point");
    }
    const bool has_confidence = cloud.confidence.size() == n && n > 0;

    std::unordered_map<CellKey, Cell, CellHash> cells;
    cells.reserve(n / 2 + 16);
    for (std::size_t i = 0; i < n; ++i) {
        if (!selection.thin.empty() && selection.thin[i] == 0) {
            continue;
        }
        const Eigen::Vector3d& p = cloud.points[i];
        if (!p.allFinite()) {
            throw ValueError("sampling: the point cloud has a non-finite coordinate");
        }
        const CellKey key = cell_of(p, spacing);
        const double d2 = centre_d2(p, key, spacing);
        const bool preferred = !selection.prefer.empty() && selection.prefer[i] != 0;
        const float conf = has_confidence ? cloud.confidence[i] : 0.0F;
        auto inserted = cells.emplace(key, Cell{i, d2, preferred, conf});
        if (inserted.second) {
            continue;
        }
        Cell& cell = inserted.first->second;
        cell.max_confidence = std::max(cell.max_confidence, conf);
        // Strictly better only: an equal candidate keeps the earlier index.
        bool better = false;
        if (preferred != cell.best_preferred) {
            better = preferred;
        } else if (d2 != cell.best_d2) {
            better = d2 < cell.best_d2;
        } else if (has_confidence) {
            better = conf > cloud.confidence[cell.best];
        }
        if (better) {
            cell.best = i;
            cell.best_d2 = d2;
            cell.best_preferred = preferred;
        }
    }

    SampleResult result;
    result.kept.reserve(cells.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (!selection.thin.empty() && selection.thin[i] == 0) {
            result.kept.push_back(i);
            if (has_confidence) {
                result.confidence.push_back(cloud.confidence[i]);
            }
            continue;
        }
        const auto it = cells.find(cell_of(cloud.points[i], spacing));
        if (it != cells.end() && it->second.best == i) {
            result.kept.push_back(i);
            if (has_confidence) {
                result.confidence.push_back(it->second.max_confidence);
            }
        }
    }
    return result;
}

PointCloud subset(const PointCloud& cloud, const std::vector<std::size_t>& indices) {
    const std::size_t n = cloud.points.size();
    PointCloud out;
    out.points.reserve(indices.size());
    const bool normals = cloud.normals.size() == n;
    const bool colours = cloud.colours.size() == 3 * n;
    const bool confidence = cloud.confidence.size() == n;
    const bool classes = cloud.classes.size() == n;
    const bool selected = cloud.selected.size() == n;
    const bool cameras = cloud.source_camera.size() == n;
    for (const std::size_t i : indices) {
        if (i >= n) {
            throw ValueError("subset: point index out of range");
        }
        out.points.push_back(cloud.points[i]);
        if (normals) {
            out.normals.push_back(cloud.normals[i]);
        }
        if (colours) {
            out.colours.insert(out.colours.end(), cloud.colours.begin() + static_cast<std::ptrdiff_t>(3 * i),
                               cloud.colours.begin() + static_cast<std::ptrdiff_t>(3 * i + 3));
        }
        if (confidence) {
            out.confidence.push_back(cloud.confidence[i]);
        }
        if (classes) {
            out.classes.push_back(cloud.classes[i]);
        }
        if (selected) {
            out.selected.push_back(cloud.selected[i]);
        }
        if (cameras) {
            out.source_camera.push_back(cloud.source_camera[i]);
        }
    }
    return out;
}

std::size_t uniform_sample(PointCloud& cloud, double spacing, const SampleSelection& selection) {
    const SampleResult result = sample_indices(cloud, spacing, selection);
    PointCloud thinned = subset(cloud, result.kept);
    if (!result.confidence.empty()) {
        thinned.confidence = result.confidence;
    }
    cloud = std::move(thinned);
    return cloud.points.size();
}

}  // namespace alphashape::cloud
