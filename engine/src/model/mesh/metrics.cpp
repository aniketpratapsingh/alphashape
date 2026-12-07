#include "model/mesh/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Geometry>

#include "model/mesh/mesh_ops.hpp"

namespace alphashape {
namespace {

bool face_in_range(const Mesh& mesh, const Eigen::Vector3i& face) {
    const int n = static_cast<int>(mesh.vertices.size());
    return face[0] >= 0 && face[1] >= 0 && face[2] >= 0 && face[0] < n && face[1] < n &&
           face[2] < n;
}

}  // namespace

double mesh_surface_area(const Mesh& mesh) {
    double area = 0.0;
    for (const Eigen::Vector3i& face : mesh.faces) {
        if (!face_in_range(mesh, face)) {
            continue;
        }
        const Eigen::Vector3d& a = mesh.vertices[static_cast<std::size_t>(face[0])];
        const Eigen::Vector3d& b = mesh.vertices[static_cast<std::size_t>(face[1])];
        const Eigen::Vector3d& c = mesh.vertices[static_cast<std::size_t>(face[2])];
        area += 0.5 * (b - a).cross(c - a).norm();
    }
    return area;
}

double mesh_signed_volume(const Mesh& mesh) {
    if (mesh.vertices.empty()) {
        return 0.0;
    }
    Eigen::Vector3d reference = Eigen::Vector3d::Zero();
    for (const Eigen::Vector3d& v : mesh.vertices) {
        reference += v;
    }
    reference /= static_cast<double>(mesh.vertices.size());

    double volume = 0.0;
    for (const Eigen::Vector3i& face : mesh.faces) {
        if (!face_in_range(mesh, face)) {
            continue;
        }
        const Eigen::Vector3d a = mesh.vertices[static_cast<std::size_t>(face[0])] - reference;
        const Eigen::Vector3d b = mesh.vertices[static_cast<std::size_t>(face[1])] - reference;
        const Eigen::Vector3d c = mesh.vertices[static_cast<std::size_t>(face[2])] - reference;
        volume += a.dot(b.cross(c));
    }
    return volume / 6.0;
}

double mesh_volume(const Mesh& mesh, bool open_surface) {
    const double signed_volume = mesh_signed_volume(mesh);
    return open_surface ? std::abs(signed_volume) : signed_volume;
}

MeshStatistics compute_mesh_statistics(const Mesh& mesh) {
    MeshStatistics stats;
    stats.vertex_count = mesh.vertices.size();
    stats.face_count = mesh.faces.size();
    if (mesh.faces.empty()) {
        return stats;
    }
    stats.area = mesh_surface_area(mesh);
    stats.volume = mesh_signed_volume(mesh);

    const MeshTopology topology = analyse_topology(mesh);
    stats.boundary_edges = topology.boundary_edges;
    stats.nonmanifold_edges = topology.nonmanifold_edges;
    stats.components = topology.components;
    stats.euler_characteristic = topology.euler;
    stats.is_closed = topology.boundary_edges == 0 && topology.nonmanifold_edges == 0;

    // Distinct edges: encode each as (low << 32 | high) and sort.
    std::vector<std::uint64_t> edges;
    edges.reserve(mesh.faces.size() * 3);
    for (const Eigen::Vector3i& face : mesh.faces) {
        if (!face_in_range(mesh, face)) {
            continue;
        }
        for (int i = 0; i < 3; ++i) {
            const auto a = static_cast<std::uint32_t>(face[i]);
            const auto b = static_cast<std::uint32_t>(face[(i + 1) % 3]);
            const std::uint32_t lo = std::min(a, b);
            const std::uint32_t hi = std::max(a, b);
            if (lo != hi) {
                edges.push_back((static_cast<std::uint64_t>(lo) << 32U) | hi);
            }
        }
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    stats.edge_count = edges.size();

    double sum = 0.0;
    double lo_len = 0.0;
    double hi_len = 0.0;
    bool first = true;
    for (const std::uint64_t key : edges) {
        const auto a = static_cast<std::size_t>(key >> 32U);
        const auto b = static_cast<std::size_t>(key & 0xFFFFFFFFULL);
        const double length = (mesh.vertices[a] - mesh.vertices[b]).norm();
        sum += length;
        lo_len = first ? length : std::min(lo_len, length);
        hi_len = first ? length : std::max(hi_len, length);
        first = false;
    }
    if (!edges.empty()) {
        stats.min_edge_length = lo_len;
        stats.max_edge_length = hi_len;
        stats.mean_edge_length = sum / static_cast<double>(edges.size());
    }
    return stats;
}

}  // namespace alphashape
