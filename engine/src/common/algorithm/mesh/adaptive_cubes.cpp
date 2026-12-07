#include "common/algorithm/mesh/adaptive_cubes.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>

#include <Eigen/Core>

#include "base/utils/error.hpp"

namespace alphashape::meshing {
namespace {

constexpr int kMaxLevel = 12;
constexpr int kMaxBlockCubes = 1024;

// -- the case table ---------------------------------------------------------

/// Cube corner i sits at (i & 1, (i >> 1) & 1, (i >> 2) & 1).
constexpr int corner_bit(int corner, int axis) { return (corner >> axis) & 1; }

struct EdgeInfo {
    int a = 0;  ///< lower corner (bit 0 on `axis`)
    int b = 0;  ///< upper corner
    int axis = 0;
};

struct FaceInfo {
    std::array<int, 3> normal{};  ///< outward normal
    std::array<int, 4> corners{};
    std::array<int, 4> edges{};
};

/// One closed loop of edge crossings, in an order whose right-hand normal points
/// toward the outside (higher-valued) side.
struct Loop {
    std::array<std::uint8_t, 12> edges{};
    int count = 0;
    int apex = 0;  ///< fan apex used when count == 4
};

using Vec3i = std::array<long, 3>;

Vec3i cross3(const Vec3i& u, const Vec3i& v) {
    return {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
}

long dot3(const Vec3i& u, const Vec3i& v) { return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]; }

Vec3i sub3(const Vec3i& u, const Vec3i& v) { return {u[0] - v[0], u[1] - v[1], u[2] - v[2]}; }

struct CaseTable {
    std::array<EdgeInfo, 12> edges{};
    std::array<std::vector<Loop>, 256> cases;

    /// Edge midpoint in doubled coordinates (each component 0, 1 or 2).
    Vec3i mid2(int edge) const {
        const EdgeInfo& e = edges[static_cast<std::size_t>(edge)];
        return {corner_bit(e.a, 0) + corner_bit(e.b, 0), corner_bit(e.a, 1) + corner_bit(e.b, 1),
                corner_bit(e.a, 2) + corner_bit(e.b, 2)};
    }

    CaseTable() {
        std::size_t count = 0;
        for (int a = 0; a < 8; ++a) {
            for (int axis = 0; axis < 3; ++axis) {
                if (corner_bit(a, axis) == 0) {
                    edges[count++] = EdgeInfo{a, a | (1 << axis), axis};
                }
            }
        }
        std::array<FaceInfo, 6> faces{};
        std::size_t face_index = 0;
        for (int axis = 0; axis < 3; ++axis) {
            for (int side = 0; side < 2; ++side) {
                FaceInfo& face = faces[face_index++];
                face.normal = {0, 0, 0};
                face.normal[static_cast<std::size_t>(axis)] = 2 * side - 1;
                std::size_t nc = 0;
                for (int c = 0; c < 8; ++c) {
                    if (corner_bit(c, axis) == side) {
                        face.corners[nc++] = c;
                    }
                }
                std::size_t ne = 0;
                for (int e = 0; e < 12; ++e) {
                    const EdgeInfo& info = edges[static_cast<std::size_t>(e)];
                    const bool has_a = corner_bit(info.a, axis) == side;
                    const bool has_b = corner_bit(info.b, axis) == side;
                    if (has_a && has_b) {
                        face.edges[ne++] = e;
                    }
                }
            }
        }
        for (int cfg = 1; cfg < 255; ++cfg) {
            build_case(cfg, faces);
        }
    }

    void build_case(int cfg, const std::array<FaceInfo, 6>& faces) {
        const auto positive = [cfg](int corner) { return ((cfg >> corner) & 1) != 0; };
        std::array<int, 12> next;
        next.fill(-1);
        for (const FaceInfo& face : faces) {
            std::vector<int> crossing;
            for (const int e : face.edges) {
                const EdgeInfo& info = edges[static_cast<std::size_t>(e)];
                if (positive(info.a) != positive(info.b)) {
                    crossing.push_back(e);
                }
            }
            std::vector<std::pair<int, int>> segments;
            if (crossing.size() == 2) {
                segments.emplace_back(crossing[0], crossing[1]);
            } else if (crossing.size() == 4) {
                // Ambiguous face: cut off each positive corner on its own.
                for (const int c : face.corners) {
                    if (!positive(c)) {
                        continue;
                    }
                    std::vector<int> incident;
                    for (const int e : face.edges) {
                        const EdgeInfo& info = edges[static_cast<std::size_t>(e)];
                        if (info.a == c || info.b == c) {
                            incident.push_back(e);
                        }
                    }
                    segments.emplace_back(incident[0], incident[1]);
                }
            }
            const Vec3i normal = {face.normal[0], face.normal[1], face.normal[2]};
            for (auto& [p, q] : segments) {
                const Vec3i pm = mid2(p);
                const Vec3i d = sub3(mid2(q), pm);
                // A positive corner on the segment's own side of the face.
                int ref = -1;
                for (const int c : face.corners) {
                    const EdgeInfo& ep = edges[static_cast<std::size_t>(p)];
                    const EdgeInfo& eq = edges[static_cast<std::size_t>(q)];
                    const bool shared = (c == ep.a || c == ep.b) && (c == eq.a || c == eq.b);
                    if (positive(c) && (shared || ref < 0)) {
                        ref = c;
                    }
                }
                const Vec3i c2 = {2 * corner_bit(ref, 0), 2 * corner_bit(ref, 1),
                                  2 * corner_bit(ref, 2)};
                // Keep the outside on the left of the travel direction as seen
                // from outside the face.
                if (dot3(cross3(normal, d), sub3(c2, pm)) < 0) {
                    std::swap(p, q);
                }
                next[static_cast<std::size_t>(p)] = q;
            }
        }
        std::array<bool, 12> seen;
        seen.fill(false);
        std::vector<Loop>& loops = cases[static_cast<std::size_t>(cfg)];
        for (int start = 0; start < 12; ++start) {
            if (next[static_cast<std::size_t>(start)] < 0 || seen[static_cast<std::size_t>(start)]) {
                continue;
            }
            Loop loop;
            int cur = start;
            while (cur >= 0 && !seen[static_cast<std::size_t>(cur)] && loop.count < 12) {
                seen[static_cast<std::size_t>(cur)] = true;
                loop.edges[static_cast<std::size_t>(loop.count++)] = static_cast<std::uint8_t>(cur);
                cur = next[static_cast<std::size_t>(cur)];
            }
            if (loop.count == 4) {
                loop.apex = best_apex(loop);
            }
            if (loop.count >= 3) {
                loops.push_back(loop);
            }
        }
    }

    /// The fan apex of a quadrilateral whose two triangles both face along the
    /// loop's Newell normal as strongly as possible.
    int best_apex(const Loop& loop) const {
        std::array<Vec3i, 12> pts;
        for (int i = 0; i < loop.count; ++i) {
            pts[static_cast<std::size_t>(i)] = mid2(loop.edges[static_cast<std::size_t>(i)]);
        }
        Vec3i newell = {0, 0, 0};
        for (int i = 0; i < loop.count; ++i) {
            const Vec3i& a = pts[static_cast<std::size_t>(i)];
            const Vec3i& b = pts[static_cast<std::size_t>((i + 1) % loop.count)];
            newell[0] += (a[1] - b[1]) * (a[2] + b[2]);
            newell[1] += (a[2] - b[2]) * (a[0] + b[0]);
            newell[2] += (a[0] - b[0]) * (a[1] + b[1]);
        }
        int best = 0;
        long best_value = -1000000;
        for (int apex = 0; apex < loop.count; ++apex) {
            long worst = 1000000;
            for (int i = 1; i + 1 < loop.count; ++i) {
                const Vec3i& p0 = pts[static_cast<std::size_t>(apex)];
                const Vec3i& p1 = pts[static_cast<std::size_t>((apex + i) % loop.count)];
                const Vec3i& p2 = pts[static_cast<std::size_t>((apex + i + 1) % loop.count)];
                worst = std::min(worst, dot3(cross3(sub3(p1, p0), sub3(p2, p0)), newell));
            }
            if (worst > best_value) {
                best_value = worst;
                best = apex;
            }
        }
        return best;
    }
};

const CaseTable& case_table() {
    static const CaseTable table;
    return table;
}

// -- extraction --------------------------------------------------------------

struct Builder {
    Builder(const GridSpec& g, const AdaptiveCubesOptions& o) : grid(g), options(o) {}

    const GridSpec& grid;
    const AdaptiveCubesOptions& options;
    int step = 1;
    std::uint64_t dim_x = 0;
    std::uint64_t dim_y = 0;
    std::unordered_map<std::uint64_t, int> vertex_of_edge;
    Mesh mesh;

    int edge_vertex(const EdgeInfo& edge, int gx, int gy, int gz, float value_a, float value_b) {
        const std::uint64_t key =
            ((static_cast<std::uint64_t>(gz) * dim_y + static_cast<std::uint64_t>(gy)) * dim_x +
             static_cast<std::uint64_t>(gx)) *
                3U +
            static_cast<std::uint64_t>(edge.axis);
        const auto found = vertex_of_edge.find(key);
        if (found != vertex_of_edge.end()) {
            return found->second;
        }
        const double a = static_cast<double>(value_a);
        const double b = static_cast<double>(value_b);
        double t = 0.5;
        if (b != a) {
            t = std::clamp((static_cast<double>(options.iso) - a) / (b - a), 0.0, 1.0);
        }
        Eigen::Vector3d position = grid.centre(gx * step, gy * step, gz * step);
        position[edge.axis] += t * static_cast<double>(step) * grid.voxel;
        const int id = static_cast<int>(mesh.vertices.size());
        mesh.vertices.push_back(position);
        vertex_of_edge.emplace(key, id);
        return id;
    }
};

}  // namespace

Mesh adaptive_cubes_extract(const GridSpec& grid, const FieldSampler& field,
                            const MaskSampler& mask, const AdaptiveCubesOptions& options,
                            AdaptiveCubesStats* stats) {
    if (options.level < 0 || options.level > kMaxLevel) {
        throw ValueError("adaptive cubes: level must be between 0 and " +
                         std::to_string(kMaxLevel));
    }
    if (options.block_cubes < 1 || options.block_cubes > kMaxBlockCubes) {
        throw ValueError("adaptive cubes: the block size must be between 1 and " +
                         std::to_string(kMaxBlockCubes) + " cubes");
    }
    if (!field) {
        throw ValueError("adaptive cubes: no field sampler");
    }
    AdaptiveCubesStats local_stats;
    AdaptiveCubesStats& st = stats != nullptr ? *stats : local_stats;
    st = AdaptiveCubesStats{};

    const CaseTable& table = case_table();
    Builder builder(grid, options);
    builder.step = 1 << options.level;
    const int step = builder.step;
    const int cubes_x = (grid.nx - 1) / step;
    const int cubes_y = (grid.ny - 1) / step;
    const int cubes_z = (grid.nz - 1) / step;
    if (grid.nx < 2 || grid.ny < 2 || grid.nz < 2 || cubes_x < 1 || cubes_y < 1 || cubes_z < 1) {
        throw ValueError("adaptive cubes: the grid is too small for level " +
                         std::to_string(options.level));
    }
    builder.dim_x = static_cast<std::uint64_t>(cubes_x) + 1U;
    builder.dim_y = static_cast<std::uint64_t>(cubes_y) + 1U;

    const int block = options.block_cubes;
    const int blocks_x = (cubes_x + block - 1) / block;
    const int blocks_y = (cubes_y + block - 1) / block;
    const int blocks_z = (cubes_z + block - 1) / block;
    st.blocks_total = static_cast<std::size_t>(blocks_x) * static_cast<std::size_t>(blocks_y) *
                      static_cast<std::size_t>(blocks_z);

    // Per-corner flags of the current block: bit 0 = outside, bit 1 = supported.
    std::vector<float> values;
    std::vector<std::uint8_t> flags;
    const bool has_mask = static_cast<bool>(mask);

    for (int bz = 0; bz < blocks_z; ++bz) {
        for (int by = 0; by < blocks_y; ++by) {
            for (int bx = 0; bx < blocks_x; ++bx) {
                const int x0 = bx * block;
                const int y0 = by * block;
                const int z0 = bz * block;
                const int nx = std::min(block, cubes_x - x0) + 1;  // corners per axis
                const int ny = std::min(block, cubes_y - y0) + 1;
                const int nz = std::min(block, cubes_z - z0) + 1;
                const std::size_t count = static_cast<std::size_t>(nx) *
                                          static_cast<std::size_t>(ny) *
                                          static_cast<std::size_t>(nz);
                values.resize(count);
                flags.resize(count);
                st.peak_block_bytes =
                    std::max(st.peak_block_bytes, count * (sizeof(float) + sizeof(std::uint8_t)));

                bool any_outside = false;
                bool any_inside = false;
                std::size_t at = 0;
                for (int lz = 0; lz < nz; ++lz) {
                    for (int ly = 0; ly < ny; ++ly) {
                        for (int lx = 0; lx < nx; ++lx) {
                            const int gx = (x0 + lx) * step;
                            const int gy = (y0 + ly) * step;
                            const int gz = (z0 + lz) * step;
                            const float value = field(gx, gy, gz);
                            const bool outside = value >= options.iso;
                            any_outside = any_outside || outside;
                            any_inside = any_inside || !outside;
                            std::uint8_t f = outside ? 1U : 0U;
                            if (!has_mask || mask(gx, gy, gz)) {
                                f = static_cast<std::uint8_t>(f | 2U);
                            }
                            values[at] = value;
                            flags[at] = f;
                            ++at;
                        }
                    }
                }
                if (!(any_outside && any_inside)) {
                    continue;
                }

                bool visited = false;
                const auto sample_index = [nx, ny](int lx, int ly, int lz) {
                    return (static_cast<std::size_t>(lz) * static_cast<std::size_t>(ny) +
                            static_cast<std::size_t>(ly)) *
                               static_cast<std::size_t>(nx) +
                           static_cast<std::size_t>(lx);
                };
                for (int cz = 0; cz + 1 < nz; ++cz) {
                    for (int cy = 0; cy + 1 < ny; ++cy) {
                        for (int cx = 0; cx + 1 < nx; ++cx) {
                            std::array<std::size_t, 8> idx;
                            int cfg = 0;
                            bool supported = true;
                            for (int i = 0; i < 8; ++i) {
                                idx[static_cast<std::size_t>(i)] = sample_index(
                                    cx + corner_bit(i, 0), cy + corner_bit(i, 1),
                                    cz + corner_bit(i, 2));
                                const std::uint8_t f = flags[idx[static_cast<std::size_t>(i)]];
                                if ((f & 1U) != 0U) {
                                    cfg |= 1 << i;
                                }
                                supported = supported && (f & 2U) != 0U;
                            }
                            if (cfg == 0 || cfg == 255 || !supported) {
                                continue;
                            }
                            visited = true;
                            ++st.cubes_visited;
                            for (const Loop& loop : table.cases[static_cast<std::size_t>(cfg)]) {
                                std::array<int, 12> ids;
                                for (int k = 0; k < loop.count; ++k) {
                                    const EdgeInfo& edge = table.edges[loop.edges[static_cast<std::size_t>(k)]];
                                    ids[static_cast<std::size_t>(k)] = builder.edge_vertex(
                                        edge, x0 + cx + corner_bit(edge.a, 0),
                                        y0 + cy + corner_bit(edge.a, 1),
                                        z0 + cz + corner_bit(edge.a, 2),
                                        values[idx[static_cast<std::size_t>(edge.a)]],
                                        values[idx[static_cast<std::size_t>(edge.b)]]);
                                }
                                if (loop.count == 3) {
                                    builder.mesh.faces.emplace_back(ids[0], ids[1], ids[2]);
                                } else if (loop.count == 4) {
                                    for (int i = 1; i + 1 < 4; ++i) {
                                        builder.mesh.faces.emplace_back(
                                            ids[static_cast<std::size_t>(loop.apex)],
                                            ids[static_cast<std::size_t>((loop.apex + i) % 4)],
                                            ids[static_cast<std::size_t>((loop.apex + i + 1) % 4)]);
                                    }
                                } else {
                                    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
                                    for (int k = 0; k < loop.count; ++k) {
                                        centre += builder.mesh.vertices[static_cast<std::size_t>(
                                            ids[static_cast<std::size_t>(k)])];
                                    }
                                    centre /= static_cast<double>(loop.count);
                                    const int centre_id =
                                        static_cast<int>(builder.mesh.vertices.size());
                                    builder.mesh.vertices.push_back(centre);
                                    for (int k = 0; k < loop.count; ++k) {
                                        builder.mesh.faces.emplace_back(
                                            ids[static_cast<std::size_t>(k)],
                                            ids[static_cast<std::size_t>((k + 1) % loop.count)],
                                            centre_id);
                                    }
                                }
                            }
                        }
                    }
                }
                if (visited) {
                    ++st.blocks_visited;
                }
            }
        }
    }
    return std::move(builder.mesh);
}

Mesh adaptive_cubes_extract(const VoxelGrid<float>& field,
                            const std::vector<std::uint8_t>* mask,
                            const AdaptiveCubesOptions& options, AdaptiveCubesStats* stats) {
    const GridSpec& spec = field.spec;
    const FieldSampler sampler = [&field](int x, int y, int z) { return field.at(x, y, z); };
    MaskSampler mask_sampler;
    if (mask != nullptr) {
        mask_sampler = [&spec, mask](int x, int y, int z) {
            return (*mask)[spec.index(x, y, z)] != 0U;
        };
    }
    return adaptive_cubes_extract(spec, sampler, mask_sampler, options, stats);
}

}  // namespace alphashape::meshing
