#include "model/cloud/cloud_ops.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>

#include "base/utils/error.hpp"

namespace alphashape::cloud {
namespace {

/// Even-odd crossing test; the half-open comparison counts a vertex exactly once.
bool in_ring(const std::vector<Eigen::Vector2d>& ring, double x, double y) {
    bool inside = false;
    const std::size_t n = ring.size();
    for (std::size_t i = 0, j = n - 1; i < n; j = i++) {
        const Eigen::Vector2d& a = ring[i];
        const Eigen::Vector2d& b = ring[j];
        if ((a.y() > y) != (b.y() > y)) {
            const double cross_x = (b.x() - a.x()) * (y - a.y()) / (b.y() - a.y()) + a.x();
            if (x < cross_x) {
                inside = !inside;
            }
        }
    }
    return inside;
}

struct PreparedRegion {
    const PolygonRegion* region = nullptr;
    double min_x = 0.0;
    double max_x = 0.0;
    double min_y = 0.0;
    double max_y = 0.0;
};

}  // namespace

SelectCombine parse_select_combine(const std::string& text) {
    std::string lower;
    for (const char c : text) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (lower == "replace") {
        return SelectCombine::Replace;
    }
    if (lower == "add") {
        return SelectCombine::Add;
    }
    if (lower == "subtract") {
        return SelectCombine::Subtract;
    }
    if (lower == "intersect") {
        return SelectCombine::Intersect;
    }
    throw ValueError("selection: unknown combine mode '" + text +
                     "' (use replace, add, subtract or intersect)");
}

std::vector<std::uint8_t> select_points(const PointCloud& cloud,
                                        const std::function<bool(std::size_t)>& test) {
    std::vector<std::uint8_t> hits(cloud.points.size(), 0);
    for (std::size_t i = 0; i < hits.size(); ++i) {
        hits[i] = test(i) ? 1 : 0;
    }
    return hits;
}

std::vector<std::uint8_t> select_by_height(const PointCloud& cloud, double low, double high) {
    if (std::isnan(low) || std::isnan(high) || low > high) {
        throw ValueError("select by height: need min <= max");
    }
    return select_points(cloud, [&](std::size_t i) {
        const double z = cloud.points[i].z();
        return z >= low && z <= high;
    });
}

std::vector<std::uint8_t> select_by_colour(const PointCloud& cloud, std::uint8_t r,
                                           std::uint8_t g, std::uint8_t b, int tolerance) {
    if (tolerance < 0 || tolerance > 255) {
        throw ValueError("select by colour: tolerance must be within 0..255");
    }
    if (cloud.colours.size() != cloud.points.size() * 3) {
        throw ValueError("select by colour: the point cloud has no colours");
    }
    const int target[3] = {r, g, b};
    return select_points(cloud, [&](std::size_t i) {
        for (std::size_t c = 0; c < 3; ++c) {
            if (std::abs(static_cast<int>(cloud.colours[3 * i + c]) - target[c]) > tolerance) {
                return false;
            }
        }
        return true;
    });
}

std::vector<std::uint8_t> select_in_polygons(const PointCloud& cloud,
                                             const std::vector<PolygonRegion>& regions,
                                             bool inside) {
    std::vector<PreparedRegion> prepared;
    prepared.reserve(regions.size());
    for (const PolygonRegion& region : regions) {
        if (region.ring.size() < 3) {
            throw ValueError("select by polygon: a ring needs at least three vertices");
        }
        PreparedRegion item;
        item.region = &region;
        item.min_x = item.max_x = region.ring[0].x();
        item.min_y = item.max_y = region.ring[0].y();
        for (const Eigen::Vector2d& v : region.ring) {
            item.min_x = std::min(item.min_x, v.x());
            item.max_x = std::max(item.max_x, v.x());
            item.min_y = std::min(item.min_y, v.y());
            item.max_y = std::max(item.max_y, v.y());
        }
        prepared.push_back(item);
    }
    return select_points(cloud, [&](std::size_t i) {
        const Eigen::Vector3d& p = cloud.points[i];
        bool in_any = false;
        for (const PreparedRegion& item : prepared) {
            if (p.x() < item.min_x || p.x() > item.max_x || p.y() < item.min_y ||
                p.y() > item.max_y || p.z() < item.region->z_min || p.z() > item.region->z_max) {
                continue;
            }
            if (in_ring(item.region->ring, p.x(), p.y())) {
                in_any = true;
                break;
            }
        }
        return in_any == inside;
    });
}

std::vector<std::uint8_t> select_in_box(const PointCloud& cloud, const Eigen::Vector3d& centre,
                                        const Eigen::Vector3d& size,
                                        const Eigen::Matrix3d& rotation, bool inside) {
    const Eigen::Matrix3d to_local = rotation.transpose();
    const Eigen::Vector3d half = 0.5 * size;
    return select_points(cloud, [&](std::size_t i) {
        const Eigen::Vector3d local = to_local * (cloud.points[i] - centre);
        const bool in_box = std::abs(local.x()) <= half.x() && std::abs(local.y()) <= half.y() &&
                            std::abs(local.z()) <= half.z();
        return in_box == inside;
    });
}

std::vector<std::uint8_t> combine_selection(const PointCloud& cloud,
                                            const std::vector<std::uint8_t>& hits,
                                            SelectCombine mode) {
    if (hits.size() != cloud.points.size()) {
        throw ValueError("selection: " + std::to_string(hits.size()) + " flags for " +
                         std::to_string(cloud.points.size()) + " points");
    }
    const bool has_current = cloud.selected.size() == hits.size();
    if (!cloud.selected.empty() && !has_current) {
        throw ValueError("selection: the cloud's selection does not match its points");
    }
    std::vector<std::uint8_t> out(hits.size(), 0);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const bool cur = has_current && cloud.selected[i] != 0;
        const bool hit = hits[i] != 0;
        bool value = hit;
        switch (mode) {
            case SelectCombine::Replace: value = hit; break;
            case SelectCombine::Add: value = cur || hit; break;
            case SelectCombine::Subtract: value = cur && !hit; break;
            case SelectCombine::Intersect: value = cur && hit; break;
        }
        out[i] = value ? 1 : 0;
    }
    return out;
}

std::vector<std::uint8_t> invert_selection(const PointCloud& cloud) {
    std::vector<std::uint8_t> out(cloud.points.size(), 1);
    if (!cloud.selected.empty()) {
        if (cloud.selected.size() != out.size()) {
            throw ValueError("selection: the cloud's selection does not match its points");
        }
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] = cloud.selected[i] != 0 ? 0 : 1;
        }
    }
    return out;
}

std::size_t count_selected(const PointCloud& cloud) {
    std::size_t count = 0;
    for (const std::uint8_t flag : cloud.selected) {
        count += flag != 0 ? 1U : 0U;
    }
    return count;
}

std::vector<std::size_t> indices_by_selection(const PointCloud& cloud, bool selected) {
    std::vector<std::size_t> out;
    const std::size_t n = cloud.points.size();
    for (std::size_t i = 0; i < n; ++i) {
        const bool flag = i < cloud.selected.size() && cloud.selected[i] != 0;
        if (flag == selected) {
            out.push_back(i);
        }
    }
    return out;
}

}  // namespace alphashape::cloud
