#include "common/algorithm/mesh/close_holes.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <Eigen/Geometry>

namespace alphashape {
namespace {

std::uint64_t edge_key(int a, int b) {
    const std::uint64_t lo = static_cast<std::uint64_t>(std::min(a, b));
    const std::uint64_t hi = static_cast<std::uint64_t>(std::max(a, b));
    return (hi << 32) | lo;
}

std::uint64_t directed_key(int a, int b) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) |
           static_cast<std::uint32_t>(b);
}

bool valid_face(const Mesh& mesh, const Eigen::Vector3i& f) {
    const int n = static_cast<int>(mesh.vertices.size());
    return f[0] >= 0 && f[1] >= 0 && f[2] >= 0 && f[0] < n && f[1] < n && f[2] < n;
}

/// Minimum-area triangulation of the polygon `p` (vertex indices, in the
/// orientation the new faces must follow). Returns false when every
/// triangulation needs a forbidden chord.
bool triangulate_polygon(const Mesh& mesh, const std::vector<int>& p,
                         const std::unordered_set<std::uint64_t>& existing_edges,
                         std::vector<Eigen::Vector3i>& out) {
    const std::size_t n = p.size();
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> cost(n * n, inf);
    std::vector<int> split(n * n, -1);
    const auto at = [n](std::size_t i, std::size_t j) { return i * n + j; };
    const auto allowed = [&](std::size_t i, std::size_t j) {
        if (j == i + 1 || (i == 0 && j == n - 1)) {
            return true;
        }
        return existing_edges.count(edge_key(p[i], p[j])) == 0;
    };
    for (std::size_t i = 0; i + 1 < n; ++i) {
        cost[at(i, i + 1)] = 0.0;
    }
    for (std::size_t len = 2; len < n; ++len) {
        for (std::size_t i = 0; i + len < n; ++i) {
            const std::size_t j = i + len;
            if (!allowed(i, j)) {
                continue;
            }
            const Eigen::Vector3d& pi = mesh.vertices[static_cast<std::size_t>(p[i])];
            const Eigen::Vector3d& pj = mesh.vertices[static_cast<std::size_t>(p[j])];
            for (std::size_t k = i + 1; k < j; ++k) {
                const double c = cost[at(i, k)] + cost[at(k, j)];
                if (c == inf) {
                    continue;
                }
                const Eigen::Vector3d& pk = mesh.vertices[static_cast<std::size_t>(p[k])];
                const double area = 0.5 * (pk - pi).cross(pj - pi).norm();
                if (c + area < cost[at(i, j)]) {
                    cost[at(i, j)] = c + area;
                    split[at(i, j)] = static_cast<int>(k);
                }
            }
        }
    }
    if (cost[at(0, n - 1)] == inf) {
        return false;
    }
    std::vector<std::pair<std::size_t, std::size_t>> stack{{0, n - 1}};
    while (!stack.empty()) {
        const auto [i, j] = stack.back();
        stack.pop_back();
        if (j <= i + 1) {
            continue;
        }
        const std::size_t k = static_cast<std::size_t>(split[at(i, j)]);
        out.emplace_back(p[i], p[k], p[j]);
        stack.emplace_back(i, k);
        stack.emplace_back(k, j);
    }
    return true;
}

}  // namespace

std::vector<HoleLoop> find_hole_loops(const Mesh& mesh) {
    std::unordered_map<std::uint64_t, int> undirected;
    for (const Eigen::Vector3i& f : mesh.faces) {
        if (!valid_face(mesh, f)) {
            continue;
        }
        for (int e = 0; e < 3; ++e) {
            ++undirected[edge_key(f[e], f[(e + 1) % 3])];
        }
    }
    // Outgoing boundary edges per vertex, in face order.
    std::unordered_map<int, std::vector<int>> outgoing;
    std::vector<int> starts;
    for (const Eigen::Vector3i& f : mesh.faces) {
        if (!valid_face(mesh, f)) {
            continue;
        }
        for (int e = 0; e < 3; ++e) {
            const int a = f[e];
            const int b = f[(e + 1) % 3];
            if (undirected[edge_key(a, b)] == 1) {
                outgoing[a].push_back(b);
                starts.push_back(a);
            }
        }
    }
    std::set<std::uint64_t> used;
    std::vector<HoleLoop> loops;
    for (const int start : starts) {
        for (const int first : outgoing[start]) {
            if (used.count(directed_key(start, first)) != 0) {
                continue;
            }
            used.insert(directed_key(start, first));
            HoleLoop loop{start};
            int current = first;
            bool closed = true;
            while (current != start) {
                loop.push_back(current);
                int next = -1;
                for (const int candidate : outgoing[current]) {
                    if (used.count(directed_key(current, candidate)) == 0) {
                        next = candidate;
                        break;
                    }
                }
                if (next < 0) {
                    closed = false;
                    break;
                }
                used.insert(directed_key(current, next));
                current = next;
            }
            if (!closed) {
                continue;
            }
            const std::set<int> distinct(loop.begin(), loop.end());
            if (distinct.size() != loop.size()) {
                continue;
            }
            loops.push_back(std::move(loop));
        }
    }
    return loops;
}

std::size_t close_holes(Mesh& mesh, std::size_t max_hole_size,
                        const std::vector<char>* vertex_filter, std::size_t* faces_added) {
    if (faces_added != nullptr) {
        *faces_added = 0;
    }
    if (max_hole_size < 3 || mesh.faces.empty()) {
        return 0;
    }
    const std::vector<HoleLoop> loops = find_hole_loops(mesh);
    if (loops.empty()) {
        return 0;
    }
    std::unordered_set<std::uint64_t> existing_edges;
    std::set<std::array<int, 3>> face_sets;
    const bool textured = !mesh.uvs.empty() && mesh.uv_faces.size() == mesh.faces.size();
    if (!textured && !mesh.uv_faces.empty()) {  // mismatched: cannot be kept in step
        mesh.uvs.clear();
        mesh.uv_faces.clear();
    }
    const bool paged = textured && mesh.uv_page.size() == mesh.faces.size();
    if (!paged) {
        mesh.uv_page.clear();
    }
    // Texture index of a directed edge's origin corner, in the face using it.
    std::unordered_map<std::uint64_t, int> edge_uv;
    std::unordered_map<std::uint64_t, std::int32_t> edge_page;
    for (std::size_t fi = 0; fi < mesh.faces.size(); ++fi) {
        const Eigen::Vector3i& f = mesh.faces[fi];
        if (!valid_face(mesh, f)) {
            continue;
        }
        for (int e = 0; e < 3; ++e) {
            existing_edges.insert(edge_key(f[e], f[(e + 1) % 3]));
            if (textured) {
                edge_uv.emplace(directed_key(f[e], f[(e + 1) % 3]), mesh.uv_faces[fi][e]);
                if (paged) {
                    edge_page.emplace(directed_key(f[e], f[(e + 1) % 3]), mesh.uv_page[fi]);
                }
            }
        }
        std::array<int, 3> key{f[0], f[1], f[2]};
        std::sort(key.begin(), key.end());
        face_sets.insert(key);
    }

    const bool has_colours = mesh.colours.size() == 3 * mesh.vertices.size();
    const bool has_confidence = mesh.confidence.size() == mesh.vertices.size();
    std::size_t closed = 0;
    std::vector<Eigen::Vector3i> added;
    std::vector<Eigen::Vector3i> added_uv;
    std::vector<std::int32_t> added_page;
    for (const HoleLoop& loop : loops) {
        if (loop.size() < 3 || loop.size() > max_hole_size) {
            continue;
        }
        if (vertex_filter != nullptr) {
            bool all = true;
            for (const int v : loop) {
                if ((*vertex_filter)[static_cast<std::size_t>(v)] == 0) {
                    all = false;
                    break;
                }
            }
            if (!all) {
                continue;
            }
        }
        if (loop.size() == 3) {
            std::array<int, 3> key{loop[0], loop[1], loop[2]};
            std::sort(key.begin(), key.end());
            if (face_sets.count(key) != 0) {
                continue;  // the rim of a single face: a lone triangle
            }
        }
        // New faces traverse each boundary edge backwards.
        const std::vector<int> polygon(loop.rbegin(), loop.rend());
        std::vector<Eigen::Vector3i> patch;
        bool ok = false;
        if (polygon.size() <= kCloseHolesExactLimit) {
            ok = triangulate_polygon(mesh, polygon, existing_edges, patch);
        }
        if (!ok) {
            patch.clear();
            Eigen::Vector3d centre = Eigen::Vector3d::Zero();
            Eigen::Vector3d colour = Eigen::Vector3d::Zero();
            double confidence = 0.0;
            for (const int v : polygon) {
                const std::size_t u = static_cast<std::size_t>(v);
                centre += mesh.vertices[u];
                if (has_colours) {
                    colour += Eigen::Vector3d(mesh.colours[3 * u], mesh.colours[3 * u + 1],
                                              mesh.colours[3 * u + 2]);
                }
                if (has_confidence) {
                    confidence += static_cast<double>(mesh.confidence[u]);
                }
            }
            const double count = static_cast<double>(polygon.size());
            const int hub = static_cast<int>(mesh.vertices.size());
            mesh.vertices.push_back(centre / count);
            if (has_colours) {
                colour /= count;
                for (int c = 0; c < 3; ++c) {
                    mesh.colours.push_back(static_cast<std::uint8_t>(colour[c] + 0.5));
                }
            }
            if (has_confidence) {
                mesh.confidence.push_back(static_cast<float>(confidence / count));
            }
            for (std::size_t i = 0; i < polygon.size(); ++i) {
                patch.emplace_back(polygon[i], polygon[(i + 1) % polygon.size()], hub);
            }
        }
        if (textured) {
            std::unordered_map<int, int> corner_uv;
            std::int32_t patch_page = 0;
            if (paged) {
                for (std::size_t i = 0; i < loop.size(); ++i) {
                    const auto hit =
                        edge_page.find(directed_key(loop[i], loop[(i + 1) % loop.size()]));
                    if (hit != edge_page.end()) {
                        patch_page = hit->second;
                        break;
                    }
                }
            }
            Eigen::Vector2d uv_sum = Eigen::Vector2d::Zero();
            for (std::size_t i = 0; i < loop.size(); ++i) {
                const auto it = edge_uv.find(directed_key(loop[i], loop[(i + 1) % loop.size()]));
                const int uv = it != edge_uv.end() ? it->second : 0;
                corner_uv[loop[i]] = uv;
                uv_sum += mesh.uvs[static_cast<std::size_t>(uv)].cast<double>();
            }
            for (const Eigen::Vector3i& f : patch) {
                for (int c = 0; c < 3; ++c) {
                    if (corner_uv.count(f[c]) == 0) {  // the centroid cap vertex
                        corner_uv[f[c]] = static_cast<int>(mesh.uvs.size());
                        mesh.uvs.push_back(
                            (uv_sum / static_cast<double>(loop.size())).cast<float>());
                    }
                }
                added_uv.emplace_back(corner_uv[f[0]], corner_uv[f[1]], corner_uv[f[2]]);
                if (paged) {
                    added_page.push_back(patch_page);
                }
            }
        }
        for (const Eigen::Vector3i& f : patch) {
            for (int e = 0; e < 3; ++e) {
                existing_edges.insert(edge_key(f[e], f[(e + 1) % 3]));
            }
            added.push_back(f);
        }
        ++closed;
    }
    if (!added.empty()) {
        mesh.faces.insert(mesh.faces.end(), added.begin(), added.end());
        if (textured) {
            mesh.uv_faces.insert(mesh.uv_faces.end(), added_uv.begin(), added_uv.end());
            if (paged) {
                mesh.uv_page.insert(mesh.uv_page.end(), added_page.begin(), added_page.end());
            }
        }
        if (faces_added != nullptr) {
            *faces_added = added.size();
        }
    }
    return closed;
}

}  // namespace alphashape
