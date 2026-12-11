#include "apps/gui/match_graph_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace alphashape::gui {

namespace {

/// A fixed-seed 64-bit linear congruential generator. The standard library's distributions are
/// not portable across implementations, so the initial scatter is drawn from this instead: the
/// same graph lays out identically on every platform and every run.
class Lcg {
public:
    explicit Lcg(std::uint64_t seed) : state_(seed) {}

    std::uint64_t next() {
        state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
        return state_;
    }

    /// A double in [0, 1).
    double unit() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }

private:
    std::uint64_t state_;
};

double clamp01(double value) { return std::clamp(value, 0.0, 1.0); }

/// One edge with both endpoints resolved to node indices and its weight normalised to (0, 1].
struct ResolvedEdge {
    std::size_t a = 0;
    std::size_t b = 0;
    double weight = 1.0;
};

}  // namespace

MatchGraphLayout MatchGraphLayout::compute(const match::MatchGraph& graph, int iterations) {
    MatchGraphLayout layout;
    const std::vector<std::int32_t>& cameras = graph.cameras();
    const std::size_t n = cameras.size();
    if (n == 0) {
        return layout;
    }
    iterations = std::max(0, iterations);

    // Initial positions: a fixed-seed scatter over the unit square.
    std::vector<QPointF> pos(n);
    Lcg rng(0x9E3779B97F4A7C15ULL);
    for (std::size_t i = 0; i < n; ++i) {
        pos[i] = QPointF(rng.unit(), rng.unit());
    }

    // The Fruchterman-Reingold ideal distance for a unit square, and the heaviest edge so a
    // weight can be normalised.
    const double k = 1.0 / std::sqrt(static_cast<double>(n));
    const double k2 = k * k;
    std::size_t max_weight = 1;
    for (const match::MatchGraphEdge& edge : graph.edges()) {
        max_weight = std::max(max_weight, edge.matches);
    }

    // Resolve each edge's camera ids to node indices once. cameras() is ascending, so a binary
    // search finds the index.
    std::vector<ResolvedEdge> edges;
    edges.reserve(graph.edges().size());
    for (const match::MatchGraphEdge& edge : graph.edges()) {
        const auto a = std::lower_bound(cameras.begin(), cameras.end(), edge.camera_a);
        const auto b = std::lower_bound(cameras.begin(), cameras.end(), edge.camera_b);
        if (a == cameras.end() || *a != edge.camera_a || b == cameras.end() ||
            *b != edge.camera_b) {
            continue;
        }
        ResolvedEdge resolved;
        resolved.a = static_cast<std::size_t>(a - cameras.begin());
        resolved.b = static_cast<std::size_t>(b - cameras.begin());
        // A weak edge still pulls a little, so the graph does not fall apart into singletons.
        resolved.weight =
            0.25 + 0.75 * (static_cast<double>(edge.matches) / static_cast<double>(max_weight));
        edges.push_back(resolved);
    }

    // A uniform grid over the unit square accelerates the repulsion pass: each node only tests
    // the nodes in its own cell and the eight around it, so the cost is linear in the node count
    // rather than quadratic. The cell is two ideal distances wide, so the neighbourhood covers a
    // useful fraction of the square.
    const int cells_per_side =
        std::clamp(static_cast<int>(std::lround(std::sqrt(static_cast<double>(n) / 4.0))), 1, 64);
    const double cell_size = 1.0 / static_cast<double>(cells_per_side);
    std::vector<std::vector<std::size_t>> cells(
        static_cast<std::size_t>(cells_per_side) * static_cast<std::size_t>(cells_per_side));
    const auto cell_of = [cells_per_side, cell_size](const QPointF& p) {
        const int cx = std::clamp(static_cast<int>(p.x() / cell_size), 0, cells_per_side - 1);
        const int cy = std::clamp(static_cast<int>(p.y() / cell_size), 0, cells_per_side - 1);
        return std::make_pair(cx, cy);
    };

    const double t0 = 0.1;
    std::vector<QPointF> disp(n);
    for (int iter = 0; iter < iterations; ++iter) {
        // Bucket the nodes.
        for (std::vector<std::size_t>& cell : cells) {
            cell.clear();
        }
        for (std::size_t i = 0; i < n; ++i) {
            const auto [cx, cy] = cell_of(pos[i]);
            cells[static_cast<std::size_t>(cy) * static_cast<std::size_t>(cells_per_side) +
                  static_cast<std::size_t>(cx)]
                .push_back(i);
        }

        std::fill(disp.begin(), disp.end(), QPointF(0.0, 0.0));

        // Repulsion: every node pushes its neighbours away with force k^2 / d.
        for (std::size_t i = 0; i < n; ++i) {
            const auto [cx, cy] = cell_of(pos[i]);
            for (int dy = -1; dy <= 1; ++dy) {
                const int ny = cy + dy;
                if (ny < 0 || ny >= cells_per_side) {
                    continue;
                }
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = cx + dx;
                    if (nx < 0 || nx >= cells_per_side) {
                        continue;
                    }
                    const std::vector<std::size_t>& cell =
                        cells[static_cast<std::size_t>(ny) *
                                  static_cast<std::size_t>(cells_per_side) +
                              static_cast<std::size_t>(nx)];
                    for (const std::size_t j : cell) {
                        if (j == i) {
                            continue;
                        }
                        const QPointF delta = pos[i] - pos[j];
                        const double d2 =
                            std::max(delta.x() * delta.x() + delta.y() * delta.y(), 1e-6);
                        const double scale = k2 / d2;
                        disp[i] += delta * scale;
                    }
                }
            }
        }

        // Attraction: each edge pulls its endpoints together with force d^2 / k, scaled by the
        // edge weight.
        for (const ResolvedEdge& edge : edges) {
            const QPointF delta = pos[edge.b] - pos[edge.a];
            const double d = std::max(std::sqrt(delta.x() * delta.x() + delta.y() * delta.y()),
                                      1e-6);
            const double force = (d * d / k) * edge.weight;
            const QPointF unit = delta / d;
            disp[edge.a] += unit * force;
            disp[edge.b] -= unit * force;
        }

        // Integrate, capped by a temperature that cools to zero, and keep every node inside the
        // unit square so the grid stays valid.
        const double temp = t0 * (1.0 - static_cast<double>(iter) / static_cast<double>(iterations));
        for (std::size_t i = 0; i < n; ++i) {
            const double len =
                std::sqrt(disp[i].x() * disp[i].x() + disp[i].y() * disp[i].y());
            if (len <= 0.0) {
                continue;
            }
            const double step = std::min(len, temp);
            pos[i] += disp[i] * (step / len);
            pos[i].setX(clamp01(pos[i].x()));
            pos[i].setY(clamp01(pos[i].y()));
        }
    }

    // Normalise the result to fill the unit square, so the view always uses its whole area.
    double min_x = pos[0].x();
    double max_x = pos[0].x();
    double min_y = pos[0].y();
    double max_y = pos[0].y();
    for (const QPointF& p : pos) {
        min_x = std::min(min_x, p.x());
        max_x = std::max(max_x, p.x());
        min_y = std::min(min_y, p.y());
        max_y = std::max(max_y, p.y());
    }
    const double span_x = max_x - min_x;
    const double span_y = max_y - min_y;
    const auto normalise = [](double value, double lo, double span) {
        return span > 1e-9 ? (value - lo) / span : 0.5;
    };

    layout.nodes_.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        MatchGraphNode node;
        node.camera_id = cameras[i];
        node.position = QPointF(normalise(pos[i].x(), min_x, span_x),
                                normalise(pos[i].y(), min_y, span_y));
        layout.nodes_.push_back(node);
    }

    layout.links_.reserve(edges.size());
    for (const ResolvedEdge& edge : edges) {
        MatchGraphLink link;
        link.camera_a = cameras[edge.a];
        link.camera_b = cameras[edge.b];
        link.weight = graph.weight(link.camera_a, link.camera_b);
        link.a = layout.nodes_[edge.a].position;
        link.b = layout.nodes_[edge.b].position;
        layout.links_.push_back(link);
    }
    return layout;
}

QPointF MatchGraphLayout::position_of(std::int32_t camera_id) const {
    for (const MatchGraphNode& node : nodes_) {
        if (node.camera_id == camera_id) {
            return node.position;
        }
    }
    return QPointF();
}

}  // namespace alphashape::gui
