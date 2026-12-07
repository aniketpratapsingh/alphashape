#include "common/algorithm/mesh/block_model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <sstream>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "base/utils/error.hpp"
#include "common/core/chunk.hpp"

namespace alphashape::meshing {
namespace {

constexpr int kMaxCellsPerAxis = 4096;
constexpr int kSoftenSweeps = 4;

/// A polygon corner: position plus the per-vertex attributes (r, g, b,
/// confidence) that are interpolated where an edge is cut.
struct Corner {
    Eigen::Vector3d p;
    Eigen::Vector4d a = Eigen::Vector4d::Zero();
};
using Polygon = std::vector<Corner>;

bool lexicographically_less(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    for (int k = 0; k < 3; ++k) {
        if (a[k] != b[k]) {
            return a[k] < b[k];
        }
    }
    return false;
}

/// Point where segment ab crosses the plane coord[axis] == c. The endpoints are
/// taken in a canonical order, so the two triangles sharing an edge (and the two
/// cells either side of a line) compute the very same point.
Corner cut_edge(const Corner& a, const Corner& b, int axis, double c) {
    const bool swap = lexicographically_less(b.p, a.p);
    const Corner& lo = swap ? b : a;
    const Corner& hi = swap ? a : b;
    const double t = (c - lo.p[axis]) / (hi.p[axis] - lo.p[axis]);
    Corner out;
    out.p = lo.p + t * (hi.p - lo.p);
    out.p[axis] = c;
    out.a = lo.a + t * (hi.a - lo.a);
    return out;
}

/// Keep the part of `poly` with coord[axis] >= c (keep_ge) or <= c. Vertices on
/// the plane count as inside.
Polygon clip_half(const Polygon& poly, int axis, double c, bool keep_ge) {
    Polygon out;
    const std::size_t n = poly.size();
    out.reserve(n + 1);
    for (std::size_t i = 0; i < n; ++i) {
        const Corner& a = poly[i];
        const Corner& b = poly[(i + 1) % n];
        const double da = a.p[axis] - c;
        const double db = b.p[axis] - c;
        const bool in_a = keep_ge ? da >= 0.0 : da <= 0.0;
        const bool in_b = keep_ge ? db >= 0.0 : db <= 0.0;
        if (in_a) {
            out.push_back(a);
        }
        if (in_a != in_b && da != 0.0 && db != 0.0) {
            out.push_back(cut_edge(a, b, axis, c));
        }
    }
    // Drop repeated corners (a vertex exactly on the plane can appear twice).
    Polygon cleaned;
    cleaned.reserve(out.size());
    for (const Corner& corner : out) {
        if (cleaned.empty() || cleaned.back().p != corner.p) {
            cleaned.push_back(corner);
        }
    }
    while (cleaned.size() > 1 && cleaned.front().p == cleaned.back().p) {
        cleaned.pop_back();
    }
    return cleaned;
}

void axis_range(const Polygon& poly, int axis, double& lo, double& hi) {
    lo = poly.front().p[axis];
    hi = lo;
    for (const Corner& corner : poly) {
        lo = std::min(lo, corner.p[axis]);
        hi = std::max(hi, corner.p[axis]);
    }
}

/// Hand `emit(cell_index, piece)` every piece of `poly` cut by the grid lines
/// `edges` along `axis`. Without overlap the polygon is split from one side to
/// the other, so both neighbours of a line receive the same cut. With overlap
/// each cell is clipped independently against its widened extent.
template <class Emit>
void split_along(const Polygon& poly, int axis, const std::vector<double>& edges,
                 double overlap, Emit&& emit) {
    const int cells = static_cast<int>(edges.size()) - 1;
    const auto edge = [&edges](int k) { return edges[static_cast<std::size_t>(k)]; };
    double lo = 0.0;
    double hi = 0.0;
    axis_range(poly, axis, lo, hi);
    if (overlap > 0.0) {
        for (int i = 0; i < cells; ++i) {
            if (edge(i + 1) + overlap < lo || edge(i) - overlap > hi) {
                continue;
            }
            Polygon piece = clip_half(poly, axis, edge(i) - overlap, true);
            if (piece.size() >= 3) {
                piece = clip_half(piece, axis, edge(i + 1) + overlap, false);
            }
            emit(i, piece);
        }
        return;
    }
    // First cell: the last line at or below `lo`; last cell: the last line
    // strictly below `hi` (a polygon that only touches a line stays on one side).
    int first = 0;
    while (first + 1 < cells && edge(first + 1) <= lo) {
        ++first;
    }
    int last = first;
    while (last + 1 < cells && edge(last + 1) < hi) {
        ++last;
    }
    Polygon rest = poly;
    for (int i = first; i < last; ++i) {
        const Polygon below = clip_half(rest, axis, edge(i + 1), false);
        rest = clip_half(rest, axis, edge(i + 1), true);
        emit(i, below);
        if (rest.size() < 3) {
            return;
        }
    }
    emit(last, rest);
}

struct VertexKey {
    std::uint64_t x = 0;
    std::uint64_t y = 0;
    std::uint64_t z = 0;
    bool operator==(const VertexKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct VertexKeyHash {
    std::size_t operator()(const VertexKey& k) const {
        std::uint64_t h = k.x * 0x9E3779B97F4A7C15ULL;
        h ^= (k.y + 0x7F4A7C15ULL + (h << 6) + (h >> 2));
        h ^= (k.z + 0x9E3779B9ULL + (h << 6) + (h >> 2));
        return static_cast<std::size_t>(h);
    }
};

std::uint64_t double_bits(double v) {
    v += 0.0;  // -0.0 -> +0.0
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

VertexKey key_of(const Eigen::Vector3d& p) {
    return VertexKey{double_bits(p.x()), double_bits(p.y()), double_bits(p.z())};
}

/// Accumulates one block's mesh, welding vertices that coincide exactly.
struct BlockBuilder {
    Mesh mesh;
    std::unordered_map<VertexKey, int, VertexKeyHash> index;

    int vertex(const Corner& corner, bool colours, bool confidence) {
        const auto [it, inserted] =
            index.emplace(key_of(corner.p), static_cast<int>(mesh.vertices.size()));
        if (inserted) {
            mesh.vertices.push_back(corner.p);
            if (colours) {
                for (int k = 0; k < 3; ++k) {
                    const double v = std::min(255.0, std::max(0.0, std::round(corner.a[k])));
                    mesh.colours.push_back(static_cast<std::uint8_t>(v));
                }
            }
            if (confidence) {
                mesh.confidence.push_back(static_cast<float>(corner.a[3]));
            }
        }
        return it->second;
    }
};

void emit_polygon(BlockBuilder& block, const Polygon& poly, bool colours, bool confidence) {
    if (poly.size() < 3) {
        return;
    }
    for (std::size_t k = 1; k + 1 < poly.size(); ++k) {
        const Eigen::Vector3d cross =
            (poly[k].p - poly[0].p).cross(poly[k + 1].p - poly[0].p);
        if (cross.squaredNorm() == 0.0) {
            continue;  // a sliver with no area has nothing to pair
        }
        const int a = block.vertex(poly[0], colours, confidence);
        const int b = block.vertex(poly[k], colours, confidence);
        const int c = block.vertex(poly[k + 1], colours, confidence);
        block.mesh.faces.emplace_back(a, b, c);
    }
}

int cells_for(int requested, double extent, double block_size, const char* axis) {
    int n = requested;
    if (n == 0) {
        n = std::max(1, static_cast<int>(std::ceil(extent / block_size - 1e-9)));
    }
    if (n > kMaxCellsPerAxis) {
        throw ValueError(std::string("BuildModel: the block grid has more than ") +
                         std::to_string(kMaxCellsPerAxis) + " cells along " + axis);
    }
    return n;
}

std::vector<double> grid_edges(double lo, double hi, int cells) {
    std::vector<double> edges(static_cast<std::size_t>(cells) + 1);
    for (int k = 0; k <= cells; ++k) {
        edges[static_cast<std::size_t>(k)] = lo + (hi - lo) * static_cast<double>(k) /
                                                      static_cast<double>(cells);
    }
    edges.front() = lo;
    edges.back() = hi;
    return edges;
}

}  // namespace

BlockSplit split_mesh_into_blocks(const Mesh& mesh, const BlockGridOptions& options) {
    if (options.blocks_width < 0 || options.blocks_height < 0) {
        throw ValueError("BuildModel: blocks_width and blocks_height must not be negative");
    }
    if (!(options.block_size > 0.0) || !std::isfinite(options.block_size)) {
        throw ValueError("BuildModel: block_size must be positive");
    }
    if (!(options.overlap >= 0.0) || !std::isfinite(options.overlap)) {
        throw ValueError("BuildModel: block_overlap must be zero or positive");
    }
    BlockSplit split;
    if (mesh.faces.empty()) {
        return split;
    }

    Eigen::Vector2d lo(mesh.vertices[0].x(), mesh.vertices[0].y());
    Eigen::Vector2d hi = lo;
    for (const Eigen::Vector3d& v : mesh.vertices) {
        lo.x() = std::min(lo.x(), v.x());
        lo.y() = std::min(lo.y(), v.y());
        hi.x() = std::max(hi.x(), v.x());
        hi.y() = std::max(hi.y(), v.y());
    }
    split.columns = cells_for(options.blocks_width, hi.x() - lo.x(), options.block_size, "X");
    split.rows = cells_for(options.blocks_height, hi.y() - lo.y(), options.block_size, "Y");

    if (split.columns == 1 && split.rows == 1 && options.overlap == 0.0) {
        MeshBlock block;
        block.x0 = lo.x();
        block.y0 = lo.y();
        block.x1 = hi.x();
        block.y1 = hi.y();
        block.mesh = mesh;
        split.blocks.push_back(std::move(block));
        return split;
    }

    const std::vector<double> x_edges = grid_edges(lo.x(), hi.x(), split.columns);
    const std::vector<double> y_edges = grid_edges(lo.y(), hi.y(), split.rows);
    const bool colours = mesh.colours.size() == mesh.vertices.size() * 3;
    const bool confidence = mesh.confidence.size() == mesh.vertices.size();

    std::map<std::pair<int, int>, BlockBuilder> cells;  // keyed (row, column)
    const auto corner = [&](int vertex) {
        Corner c;
        c.p = mesh.vertices[static_cast<std::size_t>(vertex)];
        if (colours) {
            for (int k = 0; k < 3; ++k) {
                c.a[k] = mesh.colours[static_cast<std::size_t>(vertex) * 3 +
                                      static_cast<std::size_t>(k)];
            }
        }
        if (confidence) {
            c.a[3] = static_cast<double>(mesh.confidence[static_cast<std::size_t>(vertex)]);
        }
        return c;
    };

    for (const Eigen::Vector3i& face : mesh.faces) {
        const Polygon triangle = {corner(face[0]), corner(face[1]), corner(face[2])};
        split_along(triangle, 0, x_edges, options.overlap, [&](int i, const Polygon& strip) {
            if (strip.size() < 3) {
                return;
            }
            split_along(strip, 1, y_edges, options.overlap,
                        [&](int j, const Polygon& piece) {
                            if (piece.size() >= 3) {
                                emit_polygon(cells[{j, i}], piece, colours, confidence);
                            }
                        });
        });
    }

    for (auto& [cell, builder] : cells) {
        if (builder.mesh.faces.empty()) {
            continue;
        }
        MeshBlock block;
        block.grid_j = cell.first;
        block.grid_i = cell.second;
        block.x0 = x_edges[static_cast<std::size_t>(cell.second)];
        block.x1 = x_edges[static_cast<std::size_t>(cell.second) + 1];
        block.y0 = y_edges[static_cast<std::size_t>(cell.first)];
        block.y1 = y_edges[static_cast<std::size_t>(cell.first) + 1];
        block.mesh = std::move(builder.mesh);
        split.blocks.push_back(std::move(block));
    }
    return split;
}

void soften_trim_boundary(Mesh& mesh, double softness) {
    if (!(softness > 0.0) || mesh.faces.empty()) {
        return;
    }
    const double weight = std::min(1.0, softness);
    // Boundary edges: those used by exactly one face.
    std::map<std::pair<int, int>, int> uses;
    for (const Eigen::Vector3i& f : mesh.faces) {
        for (int k = 0; k < 3; ++k) {
            const int a = f[k];
            const int b = f[(k + 1) % 3];
            ++uses[{std::min(a, b), std::max(a, b)}];
        }
    }
    std::unordered_map<int, std::vector<int>> neighbours;
    for (const auto& [edge, count] : uses) {
        if (count == 1) {
            neighbours[edge.first].push_back(edge.second);
            neighbours[edge.second].push_back(edge.first);
        }
    }
    std::vector<std::pair<int, std::array<int, 2>>> movers;
    for (const auto& [vertex, list] : neighbours) {
        if (list.size() == 2) {
            movers.push_back({vertex, {list[0], list[1]}});
        }
    }
    std::sort(movers.begin(), movers.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<Eigen::Vector3d> next(movers.size());
    for (int sweep = 0; sweep < kSoftenSweeps; ++sweep) {
        for (std::size_t m = 0; m < movers.size(); ++m) {
            const Eigen::Vector3d& p = mesh.vertices[static_cast<std::size_t>(movers[m].first)];
            const Eigen::Vector3d mid =
                0.5 * (mesh.vertices[static_cast<std::size_t>(movers[m].second[0])] +
                       mesh.vertices[static_cast<std::size_t>(movers[m].second[1])]);
            next[m] = p + weight * (mid - p);
        }
        for (std::size_t m = 0; m < movers.size(); ++m) {
            mesh.vertices[static_cast<std::size_t>(movers[m].first)] = next[m];
        }
    }
}

std::vector<std::int32_t> install_block_model(Chunk& chunk, BlockSplit&& split,
                                              const std::string& label) {
    const std::string base = label.empty() ? "Block Model" : label;
    std::string crs = "local";
    if (chunk.crs().epsg > 0) {
        crs = "EPSG:" + std::to_string(chunk.crs().epsg);
    } else if (!chunk.crs().wkt.empty()) {
        crs = chunk.crs().wkt;
    }

    ModelGroup group;
    group.id = chunk.allocate_id();
    group.label = base;

    std::vector<std::int32_t> ids;
    std::ostringstream manifest;
    manifest.precision(17);
    manifest << "columns=" << split.columns << ";rows=" << split.rows << ";crs=" << crs;
    for (MeshBlock& block : split.blocks) {
        ModelAsset& asset = chunk.add_model(base + " [" + std::to_string(block.grid_i) + "," +
                                            std::to_string(block.grid_j) + "]");
        asset.group_id = group.id;
        const auto number = [](double v) {
            std::ostringstream out;
            out.precision(17);
            out << v;
            return out.str();
        };
        asset.meta.set("block/grid_i", std::to_string(block.grid_i));
        asset.meta.set("block/grid_j", std::to_string(block.grid_j));
        asset.meta.set("block/columns", std::to_string(split.columns));
        asset.meta.set("block/rows", std::to_string(split.rows));
        asset.meta.set("block/extent", number(block.x0) + " " + number(block.y0) + " " +
                                           number(block.x1) + " " + number(block.y1));
        asset.meta.set("block/crs", crs);
        manifest << ";block=" << asset.id << ":" << block.grid_i << "," << block.grid_j << ":"
                 << block.mesh.faces.size();
        *asset.data = std::move(block.mesh);
        ids.push_back(asset.id);
        group.members.push_back(asset.id);
    }
    chunk.model_groups().push_back(std::move(group));
    chunk.meta().set("BuildModel/block_manifest", manifest.str());
    if (!ids.empty()) {
        chunk.set_active_model_id(ids.front());
    }
    return ids;
}

}  // namespace alphashape::meshing
