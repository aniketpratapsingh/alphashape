#include "common/algorithm/mesh/topology.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <set>
#include <tuple>
#include <unordered_map>
#include <utility>

#include <Eigen/Geometry>

#include "common/algorithm/mesh/close_holes.hpp"
#include "model/mesh/mesh_ops.hpp"

namespace alphashape {
namespace {

class DisjointSets {
public:
    explicit DisjointSets(std::size_t n) : parent_(n) {
        std::iota(parent_.begin(), parent_.end(), std::size_t{0});
    }
    std::size_t find(std::size_t x) {
        while (parent_[x] != x) {
            parent_[x] = parent_[parent_[x]];
            x = parent_[x];
        }
        return x;
    }
    /// The smaller root survives, so representatives are the lowest indices.
    void unite(std::size_t a, std::size_t b) {
        a = find(a);
        b = find(b);
        if (a == b) {
            return;
        }
        if (a < b) {
            parent_[b] = a;
        } else {
            parent_[a] = b;
        }
    }

private:
    std::vector<std::size_t> parent_;
};

std::uint64_t edge_key(int a, int b) {
    const std::uint64_t lo = static_cast<std::uint64_t>(std::min(a, b));
    const std::uint64_t hi = static_cast<std::uint64_t>(std::max(a, b));
    return (hi << 32) | lo;
}

bool valid_face(const Mesh& mesh, const Eigen::Vector3i& f) {
    const int n = static_cast<int>(mesh.vertices.size());
    return f[0] >= 0 && f[1] >= 0 && f[2] >= 0 && f[0] < n && f[1] < n && f[2] < n;
}

/// (edge key, face, slot) for every face edge, sorted by key.
struct EdgeUse {
    std::uint64_t key;
    std::size_t face;
    int slot;
    bool operator<(const EdgeUse& o) const {
        return std::tie(key, face, slot) < std::tie(o.key, o.face, o.slot);
    }
};

std::vector<EdgeUse> edge_uses(const Mesh& mesh) {
    std::vector<EdgeUse> uses;
    uses.reserve(mesh.faces.size() * 3);
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        const Eigen::Vector3i& face = mesh.faces[f];
        if (!valid_face(mesh, face)) {
            continue;
        }
        for (int e = 0; e < 3; ++e) {
            uses.push_back({edge_key(face[e], face[(e + 1) % 3]), f, e});
        }
    }
    std::sort(uses.begin(), uses.end());
    return uses;
}

/// Component root per face. With `manifold_only` faces join only across edges
/// used by exactly two faces; otherwise across every shared edge.
std::vector<std::size_t> label_faces(const Mesh& mesh, const std::vector<EdgeUse>& uses,
                                     bool manifold_only) {
    DisjointSets sets(mesh.faces.size());
    for (std::size_t i = 0; i < uses.size();) {
        std::size_t j = i;
        while (j < uses.size() && uses[j].key == uses[i].key) {
            ++j;
        }
        if (j - i >= 2 && (!manifold_only || j - i == 2)) {
            for (std::size_t k = i + 1; k < j; ++k) {
                sets.unite(uses[i].face, uses[k].face);
            }
        }
        i = j;
    }
    std::vector<std::size_t> root(mesh.faces.size());
    for (std::size_t f = 0; f < root.size(); ++f) {
        root[f] = sets.find(f);
    }
    return root;
}

void flip_face(Mesh& mesh, std::size_t f) {
    std::swap(mesh.faces[f][1], mesh.faces[f][2]);
    if (mesh.uv_faces.size() == mesh.faces.size()) {
        std::swap(mesh.uv_faces[f][1], mesh.uv_faces[f][2]);
    }
}

std::int64_t cell_of(double x, double cell) {
    return static_cast<std::int64_t>(std::floor(x / cell));
}

std::uint64_t cell_hash(std::int64_t x, std::int64_t y, std::int64_t z) {
    std::uint64_t h = static_cast<std::uint64_t>(x) * 0x9E3779B97F4A7C15ULL;
    h ^= (static_cast<std::uint64_t>(y) + 0x7F4A7C15ULL + (h << 6) + (h >> 2)) *
         0xC2B2AE3D27D4EB4FULL;
    h ^= (static_cast<std::uint64_t>(z) + 0x165667B1ULL + (h << 6) + (h >> 2)) *
         0x27D4EB2F165667C5ULL;
    return h;
}

/// Merge vertices within `tol` of each other. Returns the number merged.
std::size_t weld_vertices(Mesh& mesh, double tol) {
    const std::size_t n = mesh.vertices.size();
    if (n < 2 || !(tol > 0.0)) {
        return 0;
    }
    DisjointSets sets(n);
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> grid;
    grid.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const Eigen::Vector3d& p = mesh.vertices[i];
        const std::int64_t cx = cell_of(p.x(), tol);
        const std::int64_t cy = cell_of(p.y(), tol);
        const std::int64_t cz = cell_of(p.z(), tol);
        for (std::int64_t dx = -1; dx <= 1; ++dx) {
            for (std::int64_t dy = -1; dy <= 1; ++dy) {
                for (std::int64_t dz = -1; dz <= 1; ++dz) {
                    const auto it = grid.find(cell_hash(cx + dx, cy + dy, cz + dz));
                    if (it == grid.end()) {
                        continue;
                    }
                    for (const std::size_t j : it->second) {
                        if ((mesh.vertices[j] - p).norm() <= tol) {
                            sets.unite(i, j);
                        }
                    }
                }
            }
        }
        grid[cell_hash(cx, cy, cz)].push_back(i);
    }
    std::size_t merged = 0;
    std::vector<int> remap(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t r = sets.find(i);
        remap[i] = static_cast<int>(r);
        if (r != i) {
            ++merged;
        }
    }
    if (merged == 0) {
        return 0;
    }
    for (Eigen::Vector3i& f : mesh.faces) {
        for (int c = 0; c < 3; ++c) {
            if (f[c] >= 0 && static_cast<std::size_t>(f[c]) < n) {
                f[c] = remap[static_cast<std::size_t>(f[c])];
            }
        }
    }
    return merged;
}

/// Drop faces that repeat a vertex and faces whose vertex set already occurred.
std::size_t drop_degenerate_and_duplicate(Mesh& mesh) {
    std::vector<char> keep(mesh.faces.size(), 1);
    std::set<std::array<int, 3>> seen;
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        const Eigen::Vector3i& face = mesh.faces[f];
        if (!valid_face(mesh, face) || face[0] == face[1] || face[1] == face[2] ||
            face[0] == face[2]) {
            keep[f] = 0;
            continue;
        }
        std::array<int, 3> key{face[0], face[1], face[2]};
        std::sort(key.begin(), key.end());
        if (!seen.insert(key).second) {
            keep[f] = 0;
        }
    }
    return keep_faces(mesh, keep);
}

/// Clone vertices so that each manifold sheet owns its vertices. Returns the
/// number of clones; `touched` marks the cloned vertices and their originals.
std::size_t split_sheets(Mesh& mesh, std::vector<char>& touched) {
    const std::vector<EdgeUse> uses = edge_uses(mesh);
    const std::vector<std::size_t> group = label_faces(mesh, uses, true);
    const std::size_t n = mesh.vertices.size();
    const bool has_colours = mesh.colours.size() == 3 * n;
    const bool has_confidence = mesh.confidence.size() == n;
    std::vector<std::int64_t> owner(n, -1);
    std::unordered_map<std::uint64_t, int> clones;
    touched.assign(n, 0);
    std::size_t created = 0;
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        const std::int64_t g = static_cast<std::int64_t>(group[f]);
        for (int c = 0; c < 3; ++c) {
            const int v = mesh.faces[f][c];
            const std::size_t u = static_cast<std::size_t>(v);
            if (owner[u] < 0) {
                owner[u] = g;
                continue;
            }
            if (owner[u] == g) {
                continue;
            }
            const std::uint64_t key =
                (static_cast<std::uint64_t>(g) << 32) | static_cast<std::uint32_t>(v);
            auto it = clones.find(key);
            if (it == clones.end()) {
                const int fresh = static_cast<int>(mesh.vertices.size());
                mesh.vertices.push_back(mesh.vertices[u]);
                if (has_colours) {
                    for (int k = 0; k < 3; ++k) {
                        mesh.colours.push_back(mesh.colours[3 * u + static_cast<std::size_t>(k)]);
                    }
                }
                if (has_confidence) {
                    mesh.confidence.push_back(mesh.confidence[u]);
                }
                touched.push_back(1);
                touched[u] = 1;
                ++created;
                it = clones.emplace(key, fresh).first;
            }
            mesh.faces[f][c] = it->second;
        }
    }
    touched.resize(mesh.vertices.size(), 0);
    return created;
}

/// Make the winding of every sheet consistent; closed sheets point outward.
std::size_t orient_faces(Mesh& mesh) {
    const std::vector<EdgeUse> uses = edge_uses(mesh);
    const std::size_t count = mesh.faces.size();
    constexpr std::size_t kNone = static_cast<std::size_t>(-1);
    // Neighbour per face edge, stored with the edge key rather than the slot:
    // flipping a face reorders its slots, the keys stay valid.
    std::vector<std::array<std::size_t, 3>> neighbour(count, {kNone, kNone, kNone});
    std::vector<std::array<std::uint64_t, 3>> neighbour_key(count);
    for (std::size_t i = 0; i + 1 < uses.size();) {
        std::size_t j = i;
        while (j < uses.size() && uses[j].key == uses[i].key) {
            ++j;
        }
        if (j - i == 2 && uses[i].face != uses[i + 1].face) {
            const std::size_t sa = static_cast<std::size_t>(uses[i].slot);
            const std::size_t sb = static_cast<std::size_t>(uses[i + 1].slot);
            neighbour[uses[i].face][sa] = uses[i + 1].face;
            neighbour_key[uses[i].face][sa] = uses[i].key;
            neighbour[uses[i + 1].face][sb] = uses[i].face;
            neighbour_key[uses[i + 1].face][sb] = uses[i].key;
        }
        i = j;
    }
    // True when face g traverses the directed edge a -> b.
    const auto has_directed = [&mesh](std::size_t g, int a, int b) {
        const Eigen::Vector3i& face = mesh.faces[g];
        for (int e = 0; e < 3; ++e) {
            if (face[e] == a && face[(e + 1) % 3] == b) {
                return true;
            }
        }
        return false;
    };
    std::vector<char> visited(count, 0);
    std::size_t flipped = 0;
    std::vector<std::size_t> queue;
    for (std::size_t seed = 0; seed < count; ++seed) {
        if (visited[seed] != 0 || !valid_face(mesh, mesh.faces[seed])) {
            continue;
        }
        std::vector<std::size_t> members;
        queue.assign(1, seed);
        visited[seed] = 1;
        bool closed = true;
        while (!queue.empty()) {
            const std::size_t f = queue.back();
            queue.pop_back();
            members.push_back(f);
            const Eigen::Vector3i current = mesh.faces[f];
            for (int e = 0; e < 3; ++e) {
                const std::uint64_t key = edge_key(current[e], current[(e + 1) % 3]);
                std::size_t g = kNone;
                for (std::size_t slot = 0; slot < 3; ++slot) {
                    if (neighbour[f][slot] != kNone && neighbour_key[f][slot] == key) {
                        g = neighbour[f][slot];
                        break;
                    }
                }
                if (g == kNone) {
                    closed = false;
                    continue;
                }
                if (visited[g] != 0) {
                    continue;
                }
                visited[g] = 1;
                const int a = current[e];
                const int b = current[(e + 1) % 3];
                if (has_directed(g, a, b)) {
                    flip_face(mesh, g);
                    ++flipped;
                }
                queue.push_back(g);
            }
        }
        if (closed) {
            double volume = 0.0;
            for (const std::size_t f : members) {
                const Eigen::Vector3i& face = mesh.faces[f];
                volume += mesh.vertices[static_cast<std::size_t>(face[0])].dot(
                    mesh.vertices[static_cast<std::size_t>(face[1])].cross(
                        mesh.vertices[static_cast<std::size_t>(face[2])]));
            }
            if (volume < 0.0) {
                for (const std::size_t f : members) {
                    flip_face(mesh, f);
                }
                // Net flips for this sheet: members that were not flipped before
                // are now flipped and vice versa; the count is informative only.
                flipped += members.size();
            }
        }
    }
    return flipped;
}

}  // namespace

std::size_t keep_faces(Mesh& mesh, const std::vector<char>& keep) {
    std::vector<Eigen::Vector3i> faces;
    faces.reserve(mesh.faces.size());
    const bool has_uv_faces = mesh.uv_faces.size() == mesh.faces.size();
    std::vector<Eigen::Vector3i> uv_faces;
    const bool has_uv_page = mesh.uv_page.size() == mesh.faces.size();
    std::vector<std::int32_t> uv_page;
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        if (keep[f] == 0) {
            continue;
        }
        faces.push_back(mesh.faces[f]);
        if (has_uv_faces) {
            uv_faces.push_back(mesh.uv_faces[f]);
        }
        if (has_uv_page) {
            uv_page.push_back(mesh.uv_page[f]);
        }
    }
    const std::size_t removed = mesh.faces.size() - faces.size();
    if (removed == 0) {
        return 0;
    }
    mesh.faces = std::move(faces);
    mesh.uv_page = has_uv_page ? std::move(uv_page) : std::vector<std::int32_t>{};
    if (has_uv_faces) {
        mesh.uv_faces = std::move(uv_faces);
    } else {
        mesh.uv_faces.clear();
    }
    remove_unreferenced_vertices(mesh);
    return removed;
}

std::size_t remove_components_below(Mesh& mesh, std::size_t min_faces) {
    if (mesh.faces.empty()) {
        return 0;
    }
    const std::vector<std::size_t> root = label_faces(mesh, edge_uses(mesh), false);
    std::unordered_map<std::size_t, std::size_t> sizes;
    for (const std::size_t r : root) {
        ++sizes[r];
    }
    std::size_t components = 0;
    for (const auto& entry : sizes) {
        if (entry.second < min_faces) {
            ++components;
        }
    }
    if (components == 0) {
        return 0;
    }
    std::vector<char> keep(mesh.faces.size(), 1);
    for (std::size_t f = 0; f < keep.size(); ++f) {
        keep[f] = sizes[root[f]] >= min_faces ? 1 : 0;
    }
    keep_faces(mesh, keep);
    return components;
}

double face_quality(const Mesh& mesh, std::size_t face) {
    const Eigen::Vector3i& f = mesh.faces[face];
    if (!valid_face(mesh, f)) {
        return 0.0;
    }
    const Eigen::Vector3d& a = mesh.vertices[static_cast<std::size_t>(f[0])];
    const Eigen::Vector3d& b = mesh.vertices[static_cast<std::size_t>(f[1])];
    const Eigen::Vector3d& c = mesh.vertices[static_cast<std::size_t>(f[2])];
    const double mean_sq = ((b - a).squaredNorm() + (c - b).squaredNorm() + (a - c).squaredNorm()) / 3.0;
    if (!(mean_sq > 0.0)) {
        return 0.0;
    }
    const double area = 0.5 * (b - a).cross(c - a).norm();
    return std::min(1.0, 4.0 * area / (std::sqrt(3.0) * mean_sq));
}

FixTopologyReport fix_topology(Mesh& mesh, const FixTopologyOptions& options) {
    FixTopologyReport report;
    if (mesh.faces.empty()) {
        return report;
    }
    double tolerance = options.weld_tolerance;
    if (tolerance < 0.0) {
        Eigen::Vector3d lo = mesh.vertices.front();
        Eigen::Vector3d hi = lo;
        for (const Eigen::Vector3d& v : mesh.vertices) {
            lo = lo.cwiseMin(v);
            hi = hi.cwiseMax(v);
        }
        tolerance = 1e-6 * (hi - lo).norm();
    }
    report.welded_vertices = weld_vertices(mesh, tolerance);
    report.removed_faces = drop_degenerate_and_duplicate(mesh);
    // Welding can leave vertices no face uses even when no face was dropped.
    remove_unreferenced_vertices(mesh);
    if (mesh.faces.empty()) {
        return report;
    }

    std::vector<char> touched;
    report.split_vertices = split_sheets(mesh, touched);
    report.flipped_faces = orient_faces(mesh);
    if (options.fix_and_fill && report.split_vertices > 0) {
        report.filled_holes = close_holes(mesh, options.fill_max_hole_size, &touched,
                                         &report.filled_faces);
    }
    return report;
}

}  // namespace alphashape
