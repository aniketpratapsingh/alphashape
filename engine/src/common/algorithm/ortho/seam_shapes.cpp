#include "common/algorithm/ortho/seam_shapes.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <unordered_map>
#include <utility>

namespace alphashape::ortho {
namespace {

/// Distance from (px, py) to the segment a-b.
double distance_to_segment(double px, double py, const SeamPoint& a, const SeamPoint& b) {
    const double dx = b.x - a.x;
    const double dy = b.y - a.y;
    const double length_sq = dx * dx + dy * dy;
    double t = 0.0;
    if (length_sq > 0.0) {
        t = std::clamp(((px - a.x) * dx + (py - a.y) * dy) / length_sq, 0.0, 1.0);
    }
    const double cx = a.x + t * dx;
    const double cy = a.y + t * dy;
    return std::hypot(px - cx, py - cy);
}

/// A directed lattice edge with the labels on its two sides.
struct LatticeEdge {
    std::int64_t from = 0;
    std::int64_t to = 0;
    std::int32_t left = -1;
    std::int32_t right = -1;
};

/// The edges meeting at one lattice node (a node has at most four).
struct NodeEdges {
    int out[4] = {-1, -1, -1, -1};
    int in[4] = {-1, -1, -1, -1};
    int out_count = 0;
    int in_count = 0;
};

}  // namespace

std::vector<SeamPoint> simplify_polyline(const std::vector<SeamPoint>& points,
                                         double tolerance) {
    const std::size_t count = points.size();
    if (count < 3 || !(tolerance >= 0.0)) {
        return points;
    }
    std::vector<std::uint8_t> keep(count, 0);
    keep.front() = 1;
    keep.back() = 1;
    std::vector<std::pair<std::size_t, std::size_t>> stack;
    stack.emplace_back(0, count - 1);
    while (!stack.empty()) {
        const auto [first, last] = stack.back();
        stack.pop_back();
        if (last <= first + 1) {
            continue;
        }
        double worst = -1.0;
        std::size_t worst_index = first;
        for (std::size_t i = first + 1; i < last; ++i) {
            const double d =
                distance_to_segment(points[i].x, points[i].y, points[first], points[last]);
            if (d > worst) {
                worst = d;
                worst_index = i;
            }
        }
        if (worst > tolerance) {
            keep[worst_index] = 1;
            stack.emplace_back(first, worst_index);
            stack.emplace_back(worst_index, last);
        }
    }
    std::vector<SeamPoint> result;
    for (std::size_t i = 0; i < count; ++i) {
        if (keep[i] != 0) {
            result.push_back(points[i]);
        }
    }
    return result;
}

std::vector<SeamChain> extract_seam_chains(int width, int height,
                                           const std::vector<std::int32_t>& labels,
                                           double tolerance_cells, int downscale_level) {
    std::vector<SeamChain> chains;
    if (width <= 0 || height <= 0 ||
        labels.size() != static_cast<std::size_t>(width) * static_cast<std::size_t>(height)) {
        return chains;
    }
    const int level = std::clamp(downscale_level, 0, 16);
    if (level > 0) {
        const int factor = 1 << level;
        const int coarse_width = (width + factor - 1) / factor;
        const int coarse_height = (height + factor - 1) / factor;
        std::vector<std::int32_t> coarse(static_cast<std::size_t>(coarse_width) *
                                         static_cast<std::size_t>(coarse_height));
        for (int cr = 0; cr < coarse_height; ++cr) {
            const int row = std::min(height - 1, cr * factor + factor / 2);
            for (int cc = 0; cc < coarse_width; ++cc) {
                const int col = std::min(width - 1, cc * factor + factor / 2);
                coarse[static_cast<std::size_t>(cr) * static_cast<std::size_t>(coarse_width) +
                       static_cast<std::size_t>(cc)] =
                    labels[static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                           static_cast<std::size_t>(col)];
            }
        }
        chains = extract_seam_chains(coarse_width, coarse_height, coarse, tolerance_cells, 0);
        const double scale = static_cast<double>(factor);
        for (SeamChain& chain : chains) {
            for (SeamPoint& point : chain.points) {
                point.x = std::min(static_cast<double>(width), point.x * scale);
                point.y = std::min(static_cast<double>(height), point.y * scale);
            }
        }
        return chains;
    }

    const std::int64_t stride = static_cast<std::int64_t>(width) + 1;
    const auto node_at = [stride](int x, int y) {
        return static_cast<std::int64_t>(y) * stride + static_cast<std::int64_t>(x);
    };
    const auto label_at = [&](int col, int row) {
        return labels[static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                      static_cast<std::size_t>(col)];
    };

    // Every lattice edge between two differently labelled, labelled cells. Each is
    // directed so that the camera with the SMALLER id is on its left (on a
    // north-up map), which makes every boundary between one pair of cameras a
    // consistently oriented curve even where it staircases.
    std::vector<LatticeEdge> edges;
    for (int row = 0; row < height; ++row) {
        for (int col = 1; col < width; ++col) {
            const std::int32_t west = label_at(col - 1, row);
            const std::int32_t east = label_at(col, row);
            if (west == east || west < 0 || east < 0) {
                continue;
            }
            if (west < east) {
                // Walking north keeps the west cell on the left.
                edges.push_back({node_at(col, row + 1), node_at(col, row), west, east});
            } else {
                // Walking south keeps the east cell on the left.
                edges.push_back({node_at(col, row), node_at(col, row + 1), east, west});
            }
        }
    }
    for (int row = 1; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            const std::int32_t north = label_at(col, row - 1);
            const std::int32_t south = label_at(col, row);
            if (north == south || north < 0 || south < 0) {
                continue;
            }
            if (north < south) {
                // Walking east keeps the north cell on the left.
                edges.push_back({node_at(col, row), node_at(col + 1, row), north, south});
            } else {
                // Walking west keeps the south cell on the left.
                edges.push_back({node_at(col + 1, row), node_at(col, row), south, north});
            }
        }
    }
    if (edges.empty()) {
        return chains;
    }

    std::unordered_map<std::int64_t, NodeEdges> nodes;
    nodes.reserve(edges.size() * 2);
    for (std::size_t i = 0; i < edges.size(); ++i) {
        NodeEdges& from = nodes[edges[i].from];
        if (from.out_count < 4) {
            from.out[from.out_count++] = static_cast<int>(i);
        }
        NodeEdges& to = nodes[edges[i].to];
        if (to.in_count < 4) {
            to.in[to.in_count++] = static_cast<int>(i);
        }
    }
    // A node is passed straight through when exactly one edge arrives, exactly
    // one leaves, and both separate the same pair of regions.
    const auto pass_through = [&](std::int64_t node) {
        const NodeEdges& n = nodes.at(node);
        if (n.in_count != 1 || n.out_count != 1) {
            return false;
        }
        const LatticeEdge& a = edges[static_cast<std::size_t>(n.in[0])];
        const LatticeEdge& b = edges[static_cast<std::size_t>(n.out[0])];
        return a.left == b.left && a.right == b.right;
    };
    const auto point_of = [&](std::int64_t node) {
        return SeamPoint{static_cast<double>(node % stride), static_cast<double>(node / stride)};
    };

    // Visit in a deterministic order: by the raster position of the edge's start.
    std::vector<int> order(edges.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = static_cast<int>(i);
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const LatticeEdge& ea = edges[static_cast<std::size_t>(a)];
        const LatticeEdge& eb = edges[static_cast<std::size_t>(b)];
        return ea.from < eb.from;
    });

    std::vector<std::uint8_t> visited(edges.size(), 0);
    const auto trace = [&](int first_edge, bool closed) {
        SeamChain chain;
        chain.left = edges[static_cast<std::size_t>(first_edge)].left;
        chain.right = edges[static_cast<std::size_t>(first_edge)].right;
        chain.closed = closed;
        std::vector<SeamPoint> points;
        points.push_back(point_of(edges[static_cast<std::size_t>(first_edge)].from));
        int current = first_edge;
        while (true) {
            visited[static_cast<std::size_t>(current)] = 1;
            const std::int64_t end = edges[static_cast<std::size_t>(current)].to;
            points.push_back(point_of(end));
            if (!pass_through(end)) {
                break;
            }
            const int next = nodes.at(end).out[0];
            if (visited[static_cast<std::size_t>(next)] != 0) {
                break;  // back at the start of a ring
            }
            current = next;
        }
        chain.points = simplify_polyline(points, tolerance_cells);
        // A ring that was traced from a junction node returns to its start.
        if (chain.points.size() > 2 && chain.points.front().x == chain.points.back().x &&
            chain.points.front().y == chain.points.back().y) {
            chain.closed = true;
        }
        if (chain.closed && chain.points.size() > 1) {
            chain.points.pop_back();  // the ring's last vertex repeats the first
        }
        chains.push_back(std::move(chain));
    };
    // Open chains first: they start where a node is not passed through.
    for (const int index : order) {
        if (visited[static_cast<std::size_t>(index)] != 0) {
            continue;
        }
        if (!pass_through(edges[static_cast<std::size_t>(index)].from)) {
            trace(index, false);
        }
    }
    // What remains is rings.
    for (const int index : order) {
        if (visited[static_cast<std::size_t>(index)] == 0) {
            trace(index, true);
        }
    }
    return chains;
}

ConstraintStats rasterize_seam_constraints(const std::vector<SeamConstraint>& constraints,
                                           int width, int height, int col_offset,
                                           int row_offset, std::vector<std::int32_t>& labels,
                                           std::vector<std::uint8_t>& pinned) {
    ConstraintStats stats;
    if (width <= 0 || height <= 0) {
        return stats;
    }
    const std::size_t cells = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (labels.size() != cells || pinned.size() != cells) {
        labels.assign(cells, -1);
        pinned.assign(cells, 0);
    }
    const auto force = [&](std::size_t cell, std::int32_t camera) {
        if (pinned[cell] != 0) {
            if (labels[cell] != camera) {
                ++stats.conflicts;
            }
        } else {
            ++stats.forced;
        }
        labels[cell] = camera;
        pinned[cell] = 1;
    };

    struct Candidate {
        std::size_t cell;
        double distance;
        std::int32_t camera;
    };
    std::vector<Candidate> candidates;

    for (const SeamConstraint& constraint : constraints) {
        const std::vector<SeamPoint>& pts = constraint.points;
        if (constraint.kind == SeamConstraint::Kind::Polygon) {
            if (pts.size() < 3 || constraint.camera < 0) {
                continue;
            }
            double min_x = pts[0].x;
            double max_x = pts[0].x;
            double min_y = pts[0].y;
            double max_y = pts[0].y;
            for (const SeamPoint& p : pts) {
                min_x = std::min(min_x, p.x);
                max_x = std::max(max_x, p.x);
                min_y = std::min(min_y, p.y);
                max_y = std::max(max_y, p.y);
            }
            const int col_first = std::max(0, static_cast<int>(std::floor(min_x)) - col_offset);
            const int col_last =
                std::min(width - 1, static_cast<int>(std::ceil(max_x)) - col_offset);
            const int row_first = std::max(0, static_cast<int>(std::floor(min_y)) - row_offset);
            const int row_last =
                std::min(height - 1, static_cast<int>(std::ceil(max_y)) - row_offset);
            for (int row = row_first; row <= row_last; ++row) {
                const double cy = static_cast<double>(row + row_offset) + 0.5;
                for (int col = col_first; col <= col_last; ++col) {
                    const double cx = static_cast<double>(col + col_offset) + 0.5;
                    // Even-odd crossing test of the centre against the ring.
                    bool inside = false;
                    for (std::size_t i = 0, j = pts.size() - 1; i < pts.size(); j = i++) {
                        const bool straddles = (pts[i].y > cy) != (pts[j].y > cy);
                        if (straddles &&
                            cx < (pts[j].x - pts[i].x) * (cy - pts[i].y) /
                                         (pts[j].y - pts[i].y) +
                                     pts[i].x) {
                            inside = !inside;
                        }
                    }
                    if (inside) {
                        force(static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                                  static_cast<std::size_t>(col),
                              constraint.camera);
                    }
                }
            }
            continue;
        }

        // A seam polyline: the cells within one cell of it, on its left and right.
        if (pts.size() < 2 || (constraint.left < 0 && constraint.right < 0)) {
            continue;
        }
        constexpr double kBand = 1.0;  // cells
        candidates.clear();
        for (std::size_t s = 0; s + 1 < pts.size(); ++s) {
            const SeamPoint& a = pts[s];
            const SeamPoint& b = pts[s + 1];
            const double dx = b.x - a.x;
            const double dy = b.y - a.y;
            if (dx == 0.0 && dy == 0.0) {
                continue;
            }
            const int col_first = std::max(
                0, static_cast<int>(std::floor(std::min(a.x, b.x) - kBand)) - col_offset);
            const int col_last = std::min(
                width - 1, static_cast<int>(std::ceil(std::max(a.x, b.x) + kBand)) - col_offset);
            const int row_first = std::max(
                0, static_cast<int>(std::floor(std::min(a.y, b.y) - kBand)) - row_offset);
            const int row_last = std::min(
                height - 1, static_cast<int>(std::ceil(std::max(a.y, b.y) + kBand)) - row_offset);
            for (int row = row_first; row <= row_last; ++row) {
                const double cy = static_cast<double>(row + row_offset) + 0.5;
                for (int col = col_first; col <= col_last; ++col) {
                    const double cx = static_cast<double>(col + col_offset) + 0.5;
                    const double d = distance_to_segment(cx, cy, a, b);
                    if (d > kBand) {
                        continue;
                    }
                    // Pixel y grows southward, so the sign of this cross product is
                    // negative on the LEFT of the travel direction on a north-up map.
                    const double side = dx * (cy - a.y) - dy * (cx - a.x);
                    if (side == 0.0) {
                        continue;  // exactly on the line: neither side
                    }
                    const std::int32_t camera = side < 0.0 ? constraint.left : constraint.right;
                    if (camera < 0) {
                        continue;
                    }
                    candidates.push_back({static_cast<std::size_t>(row) *
                                                  static_cast<std::size_t>(width) +
                                              static_cast<std::size_t>(col),
                                          d, camera});
                }
            }
        }
        // A cell near a corner can be hit by two segments; the nearer one decides.
        std::stable_sort(candidates.begin(), candidates.end(),
                         [](const Candidate& a, const Candidate& b) {
                             if (a.cell != b.cell) {
                                 return a.cell < b.cell;
                             }
                             return a.distance < b.distance;
                         });
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            if (i > 0 && candidates[i].cell == candidates[i - 1].cell) {
                continue;
            }
            force(candidates[i].cell, candidates[i].camera);
        }
    }
    return stats;
}

std::vector<SeamConstraint> constraints_from_chains(const std::vector<SeamChain>& chains) {
    std::vector<SeamConstraint> result;
    for (const SeamChain& chain : chains) {
        SeamConstraint constraint;
        constraint.kind = SeamConstraint::Kind::Seam;
        constraint.points = chain.points;
        if (chain.closed && !chain.points.empty()) {
            constraint.points.push_back(chain.points.front());
        }
        constraint.left = chain.left;
        constraint.right = chain.right;
        result.push_back(std::move(constraint));
    }
    return result;
}

std::vector<std::int32_t> labels_from_seam_chains(int width, int height,
                                                  const std::vector<SeamChain>& chains) {
    std::vector<std::int32_t> labels;
    std::vector<std::uint8_t> pinned;
    rasterize_seam_constraints(constraints_from_chains(chains), width, height, 0, 0, labels,
                               pinned);
    if (width <= 0 || height <= 0) {
        return labels;
    }
    // Multi-source flood from every forced cell, in raster order, so the nearest
    // forced cell (4-neighbour distance) names a free cell's camera.
    std::deque<std::size_t> queue;
    for (std::size_t cell = 0; cell < labels.size(); ++cell) {
        if (pinned[cell] != 0) {
            queue.push_back(cell);
        }
    }
    std::vector<std::uint8_t> done = pinned;
    while (!queue.empty()) {
        const std::size_t cell = queue.front();
        queue.pop_front();
        const int col = static_cast<int>(cell % static_cast<std::size_t>(width));
        const int row = static_cast<int>(cell / static_cast<std::size_t>(width));
        const int dc[4] = {-1, 1, 0, 0};
        const int dr[4] = {0, 0, -1, 1};
        for (int n = 0; n < 4; ++n) {
            const int nc = col + dc[n];
            const int nr = row + dr[n];
            if (nc < 0 || nr < 0 || nc >= width || nr >= height) {
                continue;
            }
            const std::size_t next = static_cast<std::size_t>(nr) * static_cast<std::size_t>(width) +
                                     static_cast<std::size_t>(nc);
            if (done[next] != 0) {
                continue;
            }
            done[next] = 1;
            labels[next] = labels[cell];
            queue.push_back(next);
        }
    }
    return labels;
}

}  // namespace alphashape::ortho
