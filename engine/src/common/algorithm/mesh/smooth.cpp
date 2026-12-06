#include "common/algorithm/mesh/smooth.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "base/utils/error.hpp"

namespace alphashape {
namespace {

constexpr int kMaxPasses = 20;
/// A face corner's cotangent is clamped to +-1/tan(1 degree): slivers must not
/// make one edge dominate the operator.
constexpr double kMaxCot = 57.0;
/// Upper bound on one edge's summed weight, for the same reason.
constexpr double kMaxEdgeWeight = 50.0;
constexpr int kNormalFilterRounds = 2;
constexpr int kMaxSolverIterations = 300;
constexpr double kSolverTolerance = 1e-10;

/// One face side: the edge key and half the cotangent of the angle opposite it
/// in that face.
struct EdgeSide {
    std::uint64_t key = 0;
    double weight = 0.0;
};

/// A unique mesh edge with its cotangent weight summed over the faces on it.
struct Edge {
    std::uint32_t a = 0;
    std::uint32_t b = 0;
    double weight = 0.0;
    std::uint32_t sides = 0;
};

std::uint64_t edge_key(std::uint32_t a, std::uint32_t b) {
    const std::uint32_t lo = std::min(a, b);
    const std::uint32_t hi = std::max(a, b);
    return (static_cast<std::uint64_t>(lo) << 32U) | static_cast<std::uint64_t>(hi);
}

/// A face that names three distinct vertices (index range is checked up front).
bool face_usable(const Eigen::Vector3i& f) {
    return f[0] != f[1] && f[1] != f[2] && f[2] != f[0];
}

/// The operator for one pass, built from the current positions.
struct Operator {
    std::vector<double> area;            ///< vertex area (a third of each incident face)
    std::vector<std::uint8_t> fixed;     ///< 1: not moved (boundary, loose or degenerate)
    std::vector<std::size_t> row_start;  ///< CSR row offsets, size n + 1
    std::vector<std::uint32_t> column;   ///< CSR neighbour indices
    std::vector<double> weight;          ///< CSR edge weights (>= 0)
    std::vector<double> diagonal;        ///< system diagonal D_i + mu * sum_j w_ij
    double mean_edge = 0.0;
    bool closed = true;  ///< every edge has exactly two faces
};

/// Collect the unique edges with summed cotangent weights, and the vertex areas.
void collect_edges(const Mesh& mesh, std::vector<Edge>& edges, std::vector<double>& area) {
    const std::size_t n = mesh.vertices.size();
    area.assign(n, 0.0);
    std::vector<EdgeSide> sides;
    sides.reserve(mesh.faces.size() * 3);
    for (const Eigen::Vector3i& f : mesh.faces) {
        if (!face_usable(f)) {
            continue;
        }
        const std::uint32_t idx[3] = {static_cast<std::uint32_t>(f[0]),
                                      static_cast<std::uint32_t>(f[1]),
                                      static_cast<std::uint32_t>(f[2])};
        const Eigen::Vector3d p[3] = {mesh.vertices[idx[0]], mesh.vertices[idx[1]],
                                      mesh.vertices[idx[2]]};
        const double twice_area = (p[1] - p[0]).cross(p[2] - p[0]).norm();
        const bool usable = twice_area > 1e-300 && std::isfinite(twice_area);
        for (int k = 0; k < 3; ++k) {
            const int i = k;
            const int j = (k + 1) % 3;
            const int o = (k + 2) % 3;
            // The corner at vertex o is opposite the edge (i, j).
            double half_cot = 0.0;
            if (usable) {
                const double cot = (p[i] - p[o]).dot(p[j] - p[o]) / twice_area;
                half_cot = 0.5 * std::clamp(cot, -kMaxCot, kMaxCot);
            }
            sides.push_back({edge_key(idx[i], idx[j]), half_cot});
            if (usable) {
                area[idx[k]] += 0.5 * twice_area / 3.0;
            }
        }
    }
    std::sort(sides.begin(), sides.end(),
              [](const EdgeSide& l, const EdgeSide& r) { return l.key < r.key; });
    edges.clear();
    for (std::size_t s = 0; s < sides.size();) {
        std::size_t e = s;
        double sum = 0.0;
        while (e < sides.size() && sides[e].key == sides[s].key) {
            sum += sides[e].weight;
            ++e;
        }
        Edge edge;
        edge.a = static_cast<std::uint32_t>(sides[s].key >> 32U);
        edge.b = static_cast<std::uint32_t>(sides[s].key & 0xFFFFFFFFULL);
        edge.weight = std::clamp(sum, 0.0, kMaxEdgeWeight);
        edge.sides = static_cast<std::uint32_t>(e - s);
        edges.push_back(edge);
        s = e;
    }
}

void normalise_all(std::vector<Eigen::Vector3d>& v) {
    for (Eigen::Vector3d& x : v) {
        const double len = x.norm();
        if (len > 1e-300) {
            x /= len;
        } else {
            x.setZero();
        }
    }
}

/// Area-weighted vertex normals, averaged over the one-ring a couple of times
/// so scanner noise does not read as a crease.
std::vector<Eigen::Vector3d> filtered_normals(const Mesh& mesh, const std::vector<Edge>& edges) {
    const std::size_t n = mesh.vertices.size();
    std::vector<Eigen::Vector3d> normal(n, Eigen::Vector3d::Zero());
    for (const Eigen::Vector3i& f : mesh.faces) {
        if (!face_usable(f)) {
            continue;
        }
        const Eigen::Vector3d& p0 = mesh.vertices[static_cast<std::size_t>(f[0])];
        const Eigen::Vector3d& p1 = mesh.vertices[static_cast<std::size_t>(f[1])];
        const Eigen::Vector3d& p2 = mesh.vertices[static_cast<std::size_t>(f[2])];
        const Eigen::Vector3d fn = (p1 - p0).cross(p2 - p0);
        for (int k = 0; k < 3; ++k) {
            normal[static_cast<std::size_t>(f[k])] += fn;
        }
    }
    normalise_all(normal);
    std::vector<Eigen::Vector3d> next;
    for (int round = 0; round < kNormalFilterRounds; ++round) {
        next = normal;
        for (const Edge& e : edges) {
            next[e.a] += normal[e.b];
            next[e.b] += normal[e.a];
        }
        normalise_all(next);
        normal.swap(next);
    }
    return normal;
}

Operator build_operator(const Mesh& mesh, bool anisotropic) {
    const std::size_t n = mesh.vertices.size();
    Operator op;
    std::vector<Edge> edges;
    collect_edges(mesh, edges, op.area);

    op.fixed.assign(n, 0);
    std::vector<std::uint8_t> touched(n, 0);
    double length_sum = 0.0;
    for (const Edge& e : edges) {
        touched[e.a] = 1;
        touched[e.b] = 1;
        length_sum += (mesh.vertices[e.a] - mesh.vertices[e.b]).norm();
        if (e.sides != 2) {
            op.closed = false;
            op.fixed[e.a] = 1;
            op.fixed[e.b] = 1;
        }
    }
    op.mean_edge = edges.empty() ? 0.0 : length_sum / static_cast<double>(edges.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (touched[i] == 0 || !(op.area[i] > 0.0)) {
            op.fixed[i] = 1;
        }
    }

    if (anisotropic) {
        const std::vector<Eigen::Vector3d> normal = filtered_normals(mesh, edges);
        for (Edge& e : edges) {
            const double cosine = std::clamp(normal[e.a].dot(normal[e.b]), -1.0, 1.0);
            const double theta = std::acos(cosine);
            const double ratio = theta / kSmoothFeatureAngle;
            const double ratio2 = ratio * ratio;
            e.weight *= std::exp(-ratio2 * ratio2);
        }
    }

    std::vector<std::size_t> degree(n, 0);
    for (const Edge& e : edges) {
        ++degree[e.a];
        ++degree[e.b];
    }
    op.row_start.assign(n + 1, 0);
    for (std::size_t i = 0; i < n; ++i) {
        op.row_start[i + 1] = op.row_start[i] + degree[i];
    }
    op.column.assign(op.row_start[n], 0);
    op.weight.assign(op.row_start[n], 0.0);
    std::vector<std::size_t> cursor(op.row_start.begin(), op.row_start.end() - 1);
    for (const Edge& e : edges) {
        op.column[cursor[e.a]] = e.b;
        op.weight[cursor[e.a]] = e.weight;
        ++cursor[e.a];
        op.column[cursor[e.b]] = e.a;
        op.weight[cursor[e.b]] = e.weight;
        ++cursor[e.b];
    }
    return op;
}

/// y = A x on the free unknowns (rows and columns of fixed vertices are dropped).
void apply_system(const Operator& op, double mu, const std::vector<double>& x,
                  std::vector<double>& y) {
    const std::size_t n = op.area.size();
    for (std::size_t i = 0; i < n; ++i) {
        if (op.fixed[i] != 0) {
            y[i] = 0.0;
            continue;
        }
        double acc = op.diagonal[i] * x[i];
        for (std::size_t k = op.row_start[i]; k < op.row_start[i + 1]; ++k) {
            const std::size_t j = op.column[k];
            if (op.fixed[j] == 0) {
                acc -= mu * op.weight[k] * x[j];
            }
        }
        y[i] = acc;
    }
}

/// Jacobi-preconditioned conjugate gradients for A x = b on the free unknowns.
/// `x` holds the starting guess and the result; fixed entries are left alone.
void conjugate_gradient(const Operator& op, double mu, const std::vector<double>& b,
                        std::vector<double>& x) {
    const std::size_t n = op.area.size();
    std::vector<double> r(n, 0.0);
    std::vector<double> z(n, 0.0);
    std::vector<double> p(n, 0.0);
    std::vector<double> q(n, 0.0);
    std::vector<double> xs(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        xs[i] = op.fixed[i] != 0 ? 0.0 : x[i];
    }
    apply_system(op, mu, xs, q);
    double b_norm2 = 0.0;
    double rz = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (op.fixed[i] != 0) {
            continue;
        }
        r[i] = b[i] - q[i];
        b_norm2 += b[i] * b[i];
        z[i] = r[i] / op.diagonal[i];
        p[i] = z[i];
        rz += r[i] * z[i];
    }
    if (!(b_norm2 > 0.0)) {
        return;
    }
    const double stop = kSolverTolerance * kSolverTolerance * b_norm2;
    for (int iteration = 0; iteration < kMaxSolverIterations; ++iteration) {
        double r_norm2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            r_norm2 += r[i] * r[i];
        }
        if (r_norm2 <= stop) {
            break;
        }
        apply_system(op, mu, p, q);
        double pq = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            pq += p[i] * q[i];
        }
        if (!(pq > 0.0)) {
            break;
        }
        const double alpha = rz / pq;
        double rz_next = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            if (op.fixed[i] != 0) {
                continue;
            }
            xs[i] += alpha * p[i];
            r[i] -= alpha * q[i];
            z[i] = r[i] / op.diagonal[i];
            rz_next += r[i] * z[i];
        }
        const double beta = rz_next / rz;
        rz = rz_next;
        for (std::size_t i = 0; i < n; ++i) {
            p[i] = op.fixed[i] != 0 ? 0.0 : z[i] + beta * p[i];
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (op.fixed[i] == 0) {
            x[i] = xs[i];
        }
    }
}

double signed_volume(const std::vector<Eigen::Vector3d>& v,
                     const std::vector<Eigen::Vector3i>& faces, const Eigen::Vector3d& origin) {
    double volume = 0.0;
    for (const Eigen::Vector3i& f : faces) {
        const Eigen::Vector3d a = v[static_cast<std::size_t>(f[0])] - origin;
        const Eigen::Vector3d b = v[static_cast<std::size_t>(f[1])] - origin;
        const Eigen::Vector3d c = v[static_cast<std::size_t>(f[2])] - origin;
        volume += a.dot(b.cross(c)) / 6.0;
    }
    return volume;
}

void smooth_pass(Mesh& mesh, const SmoothOptions& options) {
    const std::size_t n = mesh.vertices.size();
    Operator op = build_operator(mesh, options.anisotropic);
    if (!(op.mean_edge > 0.0) || !std::isfinite(op.mean_edge)) {
        return;
    }
    const double mu = options.strength * op.mean_edge * op.mean_edge;

    op.diagonal.assign(n, 1.0);
    for (std::size_t i = 0; i < n; ++i) {
        if (op.fixed[i] != 0) {
            continue;
        }
        double sum = 0.0;
        for (std::size_t k = op.row_start[i]; k < op.row_start[i + 1]; ++k) {
            sum += op.weight[k];
        }
        op.diagonal[i] = op.area[i] + mu * sum;
    }

    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
    for (const Eigen::Vector3d& v : mesh.vertices) {
        centre += v;
    }
    centre /= static_cast<double>(n);

    const bool restore_volume = op.closed && options.preserve_volume;
    const double volume_before =
        restore_volume ? signed_volume(mesh.vertices, mesh.faces, centre) : 0.0;

    std::vector<double> rhs(n, 0.0);
    std::vector<double> x(n, 0.0);
    for (Eigen::Index axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = mesh.vertices[i][axis] - centre[axis];
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (op.fixed[i] != 0) {
                rhs[i] = 0.0;
                continue;
            }
            double acc = op.area[i] * x[i];
            for (std::size_t k = op.row_start[i]; k < op.row_start[i + 1]; ++k) {
                const std::size_t j = op.column[k];
                if (op.fixed[j] != 0) {
                    acc += mu * op.weight[k] * x[j];
                }
            }
            rhs[i] = acc;
        }
        conjugate_gradient(op, mu, rhs, x);
        for (std::size_t i = 0; i < n; ++i) {
            if (op.fixed[i] == 0 && std::isfinite(x[i])) {
                mesh.vertices[i][axis] = x[i] + centre[axis];
            }
        }
    }

    if (restore_volume) {
        const double volume_after = signed_volume(mesh.vertices, mesh.faces, centre);
        const double v0 = std::abs(volume_before);
        const double v1 = std::abs(volume_after);
        if (v0 > 1e-300 && v1 > 1e-300) {
            const double scale = std::cbrt(v0 / v1);
            Eigen::Vector3d mean = Eigen::Vector3d::Zero();
            for (const Eigen::Vector3d& v : mesh.vertices) {
                mean += v;
            }
            mean /= static_cast<double>(n);
            for (Eigen::Vector3d& v : mesh.vertices) {
                v = mean + scale * (v - mean);
            }
        }
    }
}

}  // namespace

void smooth_mesh(Mesh& mesh, const SmoothOptions& options) {
    if (!(options.strength >= 0.0 && options.strength <= 1.0)) {
        throw ValueError("smooth_mesh: strength must be within 0..1");
    }
    if (options.passes < 1 || options.passes > kMaxPasses) {
        throw ValueError("smooth_mesh: passes must be within 1..20");
    }
    const std::size_t n = mesh.vertices.size();
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw ValueError("smooth_mesh: too many vertices");
    }
    for (const Eigen::Vector3i& f : mesh.faces) {
        for (int k = 0; k < 3; ++k) {
            if (f[k] < 0 || static_cast<std::size_t>(f[k]) >= n) {
                throw ValueError("smooth_mesh: face index outside the vertex array");
            }
        }
    }
    if (options.strength <= 0.0 || mesh.faces.empty()) {
        return;
    }
    for (int pass = 0; pass < options.passes; ++pass) {
        smooth_pass(mesh, options);
    }
}

}  // namespace alphashape
