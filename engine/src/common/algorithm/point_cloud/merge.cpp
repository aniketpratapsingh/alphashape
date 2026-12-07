#include "common/algorithm/point_cloud/merge.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "common/algorithm/point_cloud/sampling.hpp"
#include "model/cloud/point_attributes.hpp"

namespace alphashape::cloud {
namespace {

struct VoxelKey {
    std::int64_t x = 0;
    std::int64_t y = 0;
    std::int64_t z = 0;
    bool operator==(const VoxelKey& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct VoxelHash {
    std::size_t operator()(const VoxelKey& key) const {
        std::uint64_t h = static_cast<std::uint64_t>(key.x) * 0x9E3779B97F4A7C15ULL;
        h ^= (h >> 29) + static_cast<std::uint64_t>(key.y) * 0xBF58476D1CE4E5B9ULL;
        h ^= (h >> 31) + static_cast<std::uint64_t>(key.z) * 0x94D049BB133111EBULL;
        h ^= h >> 32;
        return static_cast<std::size_t>(h);
    }
};

/// Cells beyond +-2^50 would lose integer precision in a double; refuse them.
constexpr double kMaxCell = 1125899906842624.0;

std::int64_t cell_of(double value, double inverse) {
    const double cell = std::floor(value * inverse);
    if (!std::isfinite(cell) || std::abs(cell) > kMaxCell) {
        throw ValueError("merge: point coordinates are not finite or too large for the voxel grid");
    }
    return static_cast<std::int64_t>(cell);
}

VoxelKey key_of(const Eigen::Vector3d& p, double inverse) {
    return VoxelKey{cell_of(p.x(), inverse), cell_of(p.y(), inverse), cell_of(p.z(), inverse)};
}

bool has_n(std::size_t size, std::size_t n) { return size == n; }

/// Which attributes the merged cloud carries.
struct AttributePolicy {
    bool normals = true;
    bool colours = true;
    bool confidence = true;
    bool classes = false;
    bool selected = false;
    bool cameras = false;
};

AttributePolicy policy_for(const std::vector<MergeInput>& inputs) {
    AttributePolicy policy;
    bool any = false;
    for (const MergeInput& input : inputs) {
        const PointCloud& c = *input.cloud;
        const std::size_t n = c.points.size();
        if (n == 0) {
            continue;
        }
        any = true;
        policy.normals = policy.normals && has_n(c.normals.size(), n);
        policy.colours = policy.colours && has_n(c.colours.size(), 3 * n);
        policy.confidence = policy.confidence && has_n(c.confidence.size(), n);
        policy.classes = policy.classes || has_n(c.classes.size(), n);
        policy.selected = policy.selected || has_n(c.selected.size(), n);
        policy.cameras = policy.cameras || has_n(c.source_camera.size(), n);
    }
    if (!any) {
        policy = AttributePolicy{false, false, false, false, false, false};
    }
    return policy;
}

/// Append the points `kept` of one input to `out` under `policy`.
void append_points(PointCloud& out, const MergeInput& input,
                   const std::vector<std::size_t>& kept, const AttributePolicy& policy) {
    const PointCloud& c = *input.cloud;
    const std::size_t n = c.points.size();
    const bool has_classes = has_n(c.classes.size(), n);
    const bool has_selected = has_n(c.selected.size(), n);
    const bool has_cameras = has_n(c.source_camera.size(), n);
    const std::uint8_t unclassified = class_index(PointClass::Unclassified);
    for (const std::size_t i : kept) {
        out.points.push_back(c.points[i]);
        if (policy.normals) {
            out.normals.push_back(c.normals[i]);
        }
        if (policy.colours) {
            out.colours.insert(out.colours.end(),
                               c.colours.begin() + static_cast<std::ptrdiff_t>(3 * i),
                               c.colours.begin() + static_cast<std::ptrdiff_t>(3 * i + 3));
        }
        if (policy.confidence) {
            out.confidence.push_back(c.confidence[i]);
        }
        if (policy.classes) {
            out.classes.push_back(has_classes ? c.classes[i] : unclassified);
        }
        if (policy.selected) {
            out.selected.push_back(has_selected ? c.selected[i] : std::uint8_t{0});
        }
        if (policy.cameras) {
            std::int32_t camera = -1;
            if (has_cameras) {
                camera = c.source_camera[i];
                if (input.camera_map != nullptr && camera >= 0) {
                    const auto it = input.camera_map->find(camera);
                    camera = it == input.camera_map->end() ? -1 : it->second;
                }
            }
            out.source_camera.push_back(camera);
        }
    }
}

std::vector<std::size_t> all_indices(std::size_t n) {
    std::vector<std::size_t> indices(n);
    for (std::size_t i = 0; i < n; ++i) {
        indices[i] = i;
    }
    return indices;
}

/// Per-voxel count of the inputs that occupy it.
struct Occupancy {
    std::size_t last_input = 0;
    std::size_t count = 0;
};

}  // namespace

std::optional<MergeMode> parse_merge_mode(const std::string& text) {
    std::string lower;
    for (const char c : text) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (lower == "union") {
        return MergeMode::Union;
    }
    if (lower == "intersect") {
        return MergeMode::Intersect;
    }
    if (lower == "difference") {
        return MergeMode::Difference;
    }
    return std::nullopt;
}

double coarser_spacing(const std::vector<MergeInput>& inputs) {
    double coarse = 0.0;
    for (const MergeInput& input : inputs) {
        coarse = std::max(coarse, estimate_spacing(*input.cloud));
    }
    return coarse;
}

PointCloud merge_clouds(const std::vector<MergeInput>& inputs, MergeMode mode,
                        double voxel_size) {
    if (inputs.empty()) {
        throw ValueError("merge: no point clouds to merge");
    }
    for (const MergeInput& input : inputs) {
        if (input.cloud == nullptr) {
            throw ValueError("merge: null point cloud");
        }
        validate_attributes(*input.cloud);
    }
    if (!std::isfinite(voxel_size) || voxel_size < 0.0) {
        throw ValueError("merge: the voxel size must be 0 (automatic) or positive");
    }
    if (mode != MergeMode::Union && inputs.size() < 2) {
        throw ValueError("merge: intersect and difference need at least two point clouds");
    }

    const AttributePolicy policy = policy_for(inputs);
    std::vector<std::vector<std::size_t>> kept(inputs.size());

    if (mode == MergeMode::Union) {
        for (std::size_t k = 0; k < inputs.size(); ++k) {
            kept[k] = all_indices(inputs[k].cloud->points.size());
        }
    } else {
        double size = voxel_size;
        if (size == 0.0) {
            size = coarser_spacing(inputs);
        }
        if (!(size > 0.0)) {
            throw ValueError(
                "merge: cannot estimate a voxel size from the point clouds; pass a positive "
                "voxel size");
        }
        const double inverse = 1.0 / size;
        if (mode == MergeMode::Intersect) {
            std::unordered_map<VoxelKey, Occupancy, VoxelHash> grid;
            for (std::size_t k = 0; k < inputs.size(); ++k) {
                for (const Eigen::Vector3d& p : inputs[k].cloud->points) {
                    Occupancy& cell = grid[key_of(p, inverse)];
                    if (cell.count == 0 || cell.last_input != k) {
                        cell.last_input = k;
                        ++cell.count;
                    }
                }
            }
            for (std::size_t k = 0; k < inputs.size(); ++k) {
                const std::vector<Eigen::Vector3d>& points = inputs[k].cloud->points;
                for (std::size_t i = 0; i < points.size(); ++i) {
                    if (grid.at(key_of(points[i], inverse)).count == inputs.size()) {
                        kept[k].push_back(i);
                    }
                }
            }
        } else {
            std::unordered_set<VoxelKey, VoxelHash> others;
            for (std::size_t k = 1; k < inputs.size(); ++k) {
                for (const Eigen::Vector3d& p : inputs[k].cloud->points) {
                    others.insert(key_of(p, inverse));
                }
            }
            const std::vector<Eigen::Vector3d>& points = inputs[0].cloud->points;
            for (std::size_t i = 0; i < points.size(); ++i) {
                if (others.count(key_of(points[i], inverse)) == 0) {
                    kept[0].push_back(i);
                }
            }
        }
    }

    PointCloud merged;
    std::size_t total = 0;
    for (const std::vector<std::size_t>& indices : kept) {
        total += indices.size();
    }
    merged.points.reserve(total);
    for (std::size_t k = 0; k < inputs.size(); ++k) {
        append_points(merged, inputs[k], kept[k], policy);
    }

    if (mode == MergeMode::Union && voxel_size > 0.0 && !merged.points.empty()) {
        const SampleResult result = sample_indices(merged, voxel_size);
        PointCloud thinned = subset(merged, result.kept);
        if (!result.confidence.empty()) {
            thinned.confidence = result.confidence;
        }
        merged = std::move(thinned);
    }
    return merged;
}

Mesh merge_meshes(const std::vector<const Mesh*>& meshes) {
    Mesh out;
    bool colours = true;
    bool confidence = true;
    bool any = false;
    for (const Mesh* mesh : meshes) {
        if (mesh == nullptr || mesh->empty()) {
            continue;
        }
        any = true;
        colours = colours && mesh->colours.size() == 3 * mesh->vertices.size();
        confidence = confidence && mesh->confidence.size() == mesh->vertices.size();
    }
    if (!any) {
        return out;
    }
    for (const Mesh* mesh : meshes) {
        if (mesh == nullptr || mesh->empty()) {
            continue;
        }
        const int base = static_cast<int>(out.vertices.size());
        out.vertices.insert(out.vertices.end(), mesh->vertices.begin(), mesh->vertices.end());
        for (const Eigen::Vector3i& face : mesh->faces) {
            out.faces.push_back(face + Eigen::Vector3i::Constant(base));
        }
        if (colours) {
            out.colours.insert(out.colours.end(), mesh->colours.begin(), mesh->colours.end());
        }
        if (confidence) {
            out.confidence.insert(out.confidence.end(), mesh->confidence.begin(),
                                  mesh->confidence.end());
        }
    }
    return out;
}

std::vector<CloudBlock> split_blocks(const PointCloud& cloud, int blocks_x, int blocks_y) {
    if (blocks_x < 1 || blocks_y < 1) {
        throw ValueError("split: blocks_x and blocks_y must be at least 1");
    }
    if (static_cast<long long>(blocks_x) * static_cast<long long>(blocks_y) > 1000000LL) {
        throw ValueError("split: too many blocks (limit 1000000)");
    }
    if (cloud.points.empty()) {
        throw ValueError("split: the point cloud is empty");
    }
    validate_attributes(cloud);
    double min_x = cloud.points[0].x();
    double max_x = min_x;
    double min_y = cloud.points[0].y();
    double max_y = min_y;
    for (const Eigen::Vector3d& p : cloud.points) {
        if (!std::isfinite(p.x()) || !std::isfinite(p.y())) {
            throw ValueError("split: point coordinates are not finite");
        }
        min_x = std::min(min_x, p.x());
        max_x = std::max(max_x, p.x());
        min_y = std::min(min_y, p.y());
        max_y = std::max(max_y, p.y());
    }
    const auto cell = [](double v, double lo, double hi, int n) {
        const double extent = hi - lo;
        if (!(extent > 0.0)) {
            return 0;
        }
        const double scaled = (v - lo) / extent * static_cast<double>(n);
        return std::clamp(static_cast<int>(std::floor(scaled)), 0, n - 1);
    };
    const std::size_t width = static_cast<std::size_t>(blocks_x);
    std::vector<std::vector<std::size_t>> cells(width * static_cast<std::size_t>(blocks_y));
    for (std::size_t i = 0; i < cloud.points.size(); ++i) {
        const int ix = cell(cloud.points[i].x(), min_x, max_x, blocks_x);
        const int iy = cell(cloud.points[i].y(), min_y, max_y, blocks_y);
        cells[static_cast<std::size_t>(iy) * width + static_cast<std::size_t>(ix)].push_back(i);
    }
    std::vector<CloudBlock> blocks;
    for (int iy = 0; iy < blocks_y; ++iy) {
        for (int ix = 0; ix < blocks_x; ++ix) {
            const std::vector<std::size_t>& indices =
                cells[static_cast<std::size_t>(iy) * width + static_cast<std::size_t>(ix)];
            if (indices.empty()) {
                continue;
            }
            CloudBlock block;
            block.ix = ix;
            block.iy = iy;
            block.cloud = subset(cloud, indices);
            blocks.push_back(std::move(block));
        }
    }
    return blocks;
}

RegionSplit split_by_region(const PointCloud& cloud, const Region& region) {
    validate_attributes(cloud);
    std::vector<std::size_t> inside;
    std::vector<std::size_t> outside;
    const Eigen::Matrix3d to_local = region.rotation.transpose();
    const Eigen::Vector3d half = 0.5 * region.size;
    for (std::size_t i = 0; i < cloud.points.size(); ++i) {
        const Eigen::Vector3d local = to_local * (cloud.points[i] - region.centre);
        const bool in = std::abs(local.x()) <= half.x() && std::abs(local.y()) <= half.y() &&
                        std::abs(local.z()) <= half.z();
        if (in) {
            inside.push_back(i);
        } else {
            outside.push_back(i);
        }
    }
    RegionSplit result;
    result.inside = subset(cloud, inside);
    result.outside = subset(cloud, outside);
    return result;
}

}  // namespace alphashape::cloud
