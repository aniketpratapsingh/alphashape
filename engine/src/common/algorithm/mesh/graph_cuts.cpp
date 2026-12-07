// Graph-cuts surface reconstruction -- see graph_cuts.hpp.

#include "common/algorithm/mesh/graph_cuts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "base/algorithm/delaunay3d.hpp"
#include "base/algorithm/maxflow.hpp"
#include "base/algorithm/predicates.hpp"
#include "base/utils/error.hpp"
#include "base/utils/log.hpp"

namespace alphashape::meshing {
namespace {

using Tet = Delaunay3d::Tet;

/// Capacity of a link that must never be cut.
constexpr double kHard = 1e7;

class Labeller {
public:
    Labeller(const Delaunay3d& tri, double sigma, double weight)
        : tri_(tri),
          inv_two_sigma2_(0.5 / (sigma * sigma)),
          weight_(weight),
          facet_(tri.tets.size(), std::array<double, 4>{0.0, 0.0, 0.0, 0.0}),
          source_(tri.tets.size(), 0.0),
          sink_(tri.tets.size(), 0.0),
          observed_(tri.tets.size(), 0),
          visited_(tri.tets.size(), 0) {}

    void mark_camera(int tet) { sink_[static_cast<std::size_t>(tet)] = kHard; }

    /// Traces the ray from camera `c` (inside tet `start`) to vertex `v`.
    /// Returns false when the walk could not reach the vertex.
    bool trace(int start, const Eigen::Vector3d& c, int v) {
        const Eigen::Vector3d& q = pt(v);
        int cur = start;
        int prev = -1;
        const std::size_t limit = tri_.tets.size() + 8;
        int last = -1;
        for (std::size_t step = 0; step < limit; ++step) {
            const Tet& t = tri_.tets[static_cast<std::size_t>(cur)];
            observed_[static_cast<std::size_t>(cur)] = 1;
            if (t.v[0] == v || t.v[1] == v || t.v[2] == v || t.v[3] == v) {
                last = cur;
                break;
            }
            int exit_face = -1;
            int fallback = -1;
            for (int k = 0; k < 4; ++k) {
                const int nb = t.n[k];
                if (nb < 0 || nb == prev) {
                    continue;
                }
                int f[3];
                delaunay3d_face(t, k, f);
                if (orient3d(pt(f[0]), pt(f[1]), pt(f[2]), q) >= 0) {
                    continue;  // q is not beyond this face
                }
                if (fallback < 0) {
                    fallback = k;
                }
                const int s1 = orient3d(c, q, pt(f[0]), pt(f[1]));
                const int s2 = orient3d(c, q, pt(f[1]), pt(f[2]));
                const int s3 = orient3d(c, q, pt(f[2]), pt(f[0]));
                const bool has_pos = s1 > 0 || s2 > 0 || s3 > 0;
                const bool has_neg = s1 < 0 || s2 < 0 || s3 < 0;
                if (!(has_pos && has_neg)) {
                    exit_face = k;
                    break;
                }
            }
            if (exit_face < 0) {
                exit_face = fallback;
            }
            if (exit_face < 0) {
                return false;
            }
            const int nb = t.n[exit_face];
            add_crossing(cur, exit_face, nb, c, q);
            prev = cur;
            cur = nb;
        }
        if (last < 0) {
            return false;
        }
        // The first tetrahedron behind the vertex along the ray: of the fan
        // around v, the one whose cone best contains the ray direction.
        const Eigen::Vector3d dir = (q - c).normalized();
        ++stamp_;
        fan_.clear();
        fan_.push_back(last);
        visited_[static_cast<std::size_t>(last)] = stamp_;
        int best = -1;
        double best_score = -std::numeric_limits<double>::infinity();
        for (std::size_t head = 0; head < fan_.size(); ++head) {
            const int ti = fan_[head];
            const Tet& t = tri_.tets[static_cast<std::size_t>(ti)];
            Eigen::Vector3d e[3] = {Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                                    Eigen::Vector3d::Zero()};
            int count = 0;
            for (int k = 0; k < 4; ++k) {
                if (t.v[k] == v) {
                    continue;
                }
                if (count < 3) {
                    e[count] = (pt(t.v[k]) - q).normalized();
                }
                ++count;
                const int nb = t.n[k];
                if (nb >= 0 && visited_[static_cast<std::size_t>(nb)] != stamp_) {
                    visited_[static_cast<std::size_t>(nb)] = stamp_;
                    fan_.push_back(nb);
                }
            }
            if (count != 3) {
                continue;
            }
            const double det = e[0].dot(e[1].cross(e[2]));
            if (std::fabs(det) < 1e-12) {
                continue;
            }
            const double l0 = dir.dot(e[1].cross(e[2])) / det;
            const double l1 = e[0].dot(dir.cross(e[2])) / det;
            const double l2 = e[0].dot(e[1].cross(dir)) / det;
            const double score = std::min(l0, std::min(l1, l2));
            if (score > best_score) {
                best_score = score;
                best = ti;
            }
        }
        if (best >= 0 && !has_super(best)) {
            source_[static_cast<std::size_t>(best)] += weight_;
        }
        return true;
    }

    bool has_super(int t) const {
        const Tet& tt = tri_.tets[static_cast<std::size_t>(t)];
        return tri_.is_super(tt.v[0]) || tri_.is_super(tt.v[1]) || tri_.is_super(tt.v[2]) ||
               tri_.is_super(tt.v[3]);
    }

    std::vector<std::array<double, 4>>& facets() { return facet_; }
    std::vector<double>& source() { return source_; }
    std::vector<double>& sink() { return sink_; }
    const std::vector<char>& observed() const { return observed_; }

private:
    const Eigen::Vector3d& pt(int v) const { return tri_.vertices[static_cast<std::size_t>(v)]; }

    void add_crossing(int cur, int k, int nb, const Eigen::Vector3d& c, const Eigen::Vector3d& q) {
        const Tet& t = tri_.tets[static_cast<std::size_t>(cur)];
        int f[3];
        delaunay3d_face(t, k, f);
        const Eigen::Vector3d& p0 = pt(f[0]);
        const Eigen::Vector3d normal = (pt(f[1]) - p0).cross(pt(f[2]) - p0);
        const Eigen::Vector3d ray = q - c;
        const double denom = normal.dot(ray);
        double d = 0.0;
        if (std::fabs(denom) > 1e-300) {
            const double s = std::min(1.0, std::max(0.0, normal.dot(p0 - c) / denom));
            d = (1.0 - s) * ray.norm();
        } else {
            d = ((p0 + pt(f[1]) + pt(f[2])) / 3.0 - q).norm();
        }
        const double w = weight_ * (1.0 - std::exp(-d * d * inv_two_sigma2_));
        facet_[static_cast<std::size_t>(cur)][static_cast<std::size_t>(k)] += w;
        const Tet& other = tri_.tets[static_cast<std::size_t>(nb)];
        for (int j = 0; j < 4; ++j) {
            if (other.n[j] == cur) {
                facet_[static_cast<std::size_t>(nb)][static_cast<std::size_t>(j)] += w;
                break;
            }
        }
    }

    const Delaunay3d& tri_;
    double inv_two_sigma2_;
    double weight_;
    std::vector<std::array<double, 4>> facet_;
    std::vector<double> source_;
    std::vector<double> sink_;
    std::vector<char> observed_;
    std::vector<int> visited_;
    std::vector<int> fan_;
    int stamp_ = 0;
};

}  // namespace

GraphCutsResult graph_cuts_mesh(const GraphCutsInput& input, const GraphCutsOptions& options) {
    const std::size_t n = input.points.size();
    if (n < 4) {
        throw ValueError("GraphCuts: at least 4 points are needed");
    }
    if (input.normals.size() != n) {
        throw ValueError("GraphCuts: the points are not oriented (no normals); graph-cuts "
                         "reconstruction needs outward normals (run CalculatePointNormals or "
                         "BuildPointCloud first)");
    }
    if (input.camera_offsets.size() != n + 1 ||
        input.camera_offsets.back() != input.camera_indices.size()) {
        throw ValueError("GraphCuts: the per-point camera lists are inconsistent");
    }
    if (input.camera_centres.empty()) {
        throw ValueError("GraphCuts: no cameras observe the points");
    }
    if (!(options.visibility_weight > 0.0) || options.smoothness < 0.0 ||
        options.weak_support < 0.0 || !(options.sigma_factor > 0.0) ||
        options.max_rays_per_point < 1 || options.max_points < 4) {
        throw ValueError("GraphCuts: invalid options");
    }
    for (const Eigen::Vector3d& p : input.points) {
        if (!p.allFinite()) {
            throw ValueError("GraphCuts: the points must be finite");
        }
    }

    GraphCutsResult result;

    // -- uniform subsampling ---------------------------------------------------
    std::vector<std::size_t> selected;
    if (n > options.max_points) {
        selected.reserve(options.max_points);
        for (std::size_t i = 0; i < options.max_points; ++i) {
            selected.push_back(static_cast<std::size_t>(
                (static_cast<unsigned long long>(i) * static_cast<unsigned long long>(n)) /
                static_cast<unsigned long long>(options.max_points)));
        }
        result.subsample_factor = static_cast<double>(n) / static_cast<double>(options.max_points);
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "GraphCuts: " << n << " points exceed graph_cuts_max_points ("
                                << options.max_points << "); keeping every "
                                << result.subsample_factor << "-th point";
        }
    } else {
        selected.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            selected[i] = i;
        }
    }
    std::vector<Eigen::Vector3d> pts;
    pts.reserve(selected.size());
    Eigen::Vector3d lo = input.camera_centres[0];
    Eigen::Vector3d hi = lo;
    for (const std::size_t s : selected) {
        pts.push_back(input.points[s]);
        lo = lo.cwiseMin(input.points[s]);
        hi = hi.cwiseMax(input.points[s]);
    }
    for (const Eigen::Vector3d& c : input.camera_centres) {
        if (!c.allFinite()) {
            throw ValueError("GraphCuts: camera centres must be finite");
        }
        lo = lo.cwiseMin(c);
        hi = hi.cwiseMax(c);
    }

    // -- tetrahedralisation ------------------------------------------------------
    const Delaunay3d tri = delaunay3d(pts, lo, hi);
    const std::size_t cells = tri.tets.size();
    result.cell_count = cells;
    std::size_t used = 0;
    for (const char flag : tri.inserted) {
        used += flag != 0 ? 1u : 0u;
    }
    result.points_used = used;
    if (used < 4) {
        throw ValueError("GraphCuts: fewer than 4 distinct points");
    }

    // Mean spacing: the shortest edge at each vertex, averaged.
    std::vector<double> shortest(tri.point_count, std::numeric_limits<double>::infinity());
    for (const Tet& t : tri.tets) {
        for (int a = 0; a < 4; ++a) {
            for (int b = a + 1; b < 4; ++b) {
                const int va = t.v[a];
                const int vb = t.v[b];
                if (tri.is_super(va) || tri.is_super(vb)) {
                    continue;
                }
                const double len = (tri.vertices[static_cast<std::size_t>(va)] -
                                    tri.vertices[static_cast<std::size_t>(vb)])
                                       .norm();
                double& sa = shortest[static_cast<std::size_t>(va)];
                double& sb = shortest[static_cast<std::size_t>(vb)];
                sa = std::min(sa, len);
                sb = std::min(sb, len);
            }
        }
    }
    double spacing_sum = 0.0;
    std::size_t spacing_count = 0;
    for (const double s : shortest) {
        if (std::isfinite(s)) {
            spacing_sum += s;
            ++spacing_count;
        }
    }
    const double spacing =
        spacing_count > 0 ? spacing_sum / static_cast<double>(spacing_count) : 1.0;
    const double sigma = std::max(1e-12, options.sigma_factor * spacing);

    // -- vertex -> incident tet, camera -> containing tet ----------------------
    Labeller labeller(tri, sigma, options.visibility_weight);
    std::vector<int> camera_tet(input.camera_centres.size(), -1);
    {
        int hint = -1;
        for (std::size_t c = 0; c < camera_tet.size(); ++c) {
            const int t = tri.locate(input.camera_centres[c], hint);
            camera_tet[c] = t;
            if (t >= 0) {
                hint = t;
                labeller.mark_camera(t);
            }
        }
    }

    // -- visibility rays ---------------------------------------------------------
    std::vector<std::size_t> candidates;
    for (std::size_t i = 0; i < selected.size(); ++i) {
        if (tri.inserted[i] == 0) {
            continue;
        }
        const std::size_t original = selected[i];
        const Eigen::Vector3d& p = input.points[original];
        const Eigen::Vector3d normal = input.normals[original].cast<double>();
        candidates.clear();
        for (std::size_t j = input.camera_offsets[original];
             j < input.camera_offsets[original + 1]; ++j) {
            const std::int32_t cam = input.camera_indices[j];
            if (cam < 0 || static_cast<std::size_t>(cam) >= camera_tet.size() ||
                camera_tet[static_cast<std::size_t>(cam)] < 0) {
                continue;
            }
            // Only a camera in front of the sample can have seen it.
            if (normal.dot(input.camera_centres[static_cast<std::size_t>(cam)] - p) <= 0.0) {
                continue;
            }
            candidates.push_back(static_cast<std::size_t>(cam));
        }
        const std::size_t take =
            std::min(candidates.size(), static_cast<std::size_t>(options.max_rays_per_point));
        for (std::size_t r = 0; r < take; ++r) {
            const std::size_t cam = candidates[r * candidates.size() / take];
            if (labeller.trace(camera_tet[cam], input.camera_centres[cam], static_cast<int>(i))) {
                ++result.rays_traced;
            }
        }
    }

    // -- the graph -----------------------------------------------------------------
    std::vector<double>& source = labeller.source();
    std::vector<double>& sink = labeller.sink();
    const std::vector<char>& observed = labeller.observed();
    const double weak = options.weak_support * options.visibility_weight;
    for (std::size_t t = 0; t < cells; ++t) {
        if (labeller.has_super(static_cast<int>(t))) {
            sink[t] = kHard;
            source[t] = 0.0;
        } else if (observed[t] == 0) {
            source[t] += weak;
        }
    }
    const int source_node = static_cast<int>(cells);
    const int sink_node = source_node + 1;
    MaxFlow flow(static_cast<int>(cells) + 2);
    const double facet_cost = options.smoothness * options.visibility_weight;
    const std::vector<std::array<double, 4>>& facets = labeller.facets();
    for (std::size_t t = 0; t < cells; ++t) {
        for (int k = 0; k < 4; ++k) {
            const int nb = tri.tets[t].n[k];
            if (nb > static_cast<int>(t)) {
                flow.add_symmetric_edge(static_cast<int>(t), nb,
                                        facets[t][static_cast<std::size_t>(k)] + facet_cost);
            }
        }
        flow.add_edge(source_node, static_cast<int>(t), source[t]);
        flow.add_edge(static_cast<int>(t), sink_node, sink[t]);
    }
    flow.run(source_node, sink_node);
    const std::vector<char> side = flow.source_side(source_node);

    // -- boundary of the inside cells ---------------------------------------------
    std::vector<int> remap(tri.point_count, -1);
    Mesh& mesh = result.mesh;
    for (std::size_t t = 0; t < cells; ++t) {
        if (side[t] == 0) {
            continue;
        }
        ++result.inside_cells;
        const Tet& tet = tri.tets[t];
        for (int k = 0; k < 4; ++k) {
            const int nb = tet.n[k];
            if (nb >= 0 && side[static_cast<std::size_t>(nb)] != 0) {
                continue;
            }
            int f[3];
            delaunay3d_face(tet, k, f);
            Eigen::Vector3i face;
            for (int i = 0; i < 3; ++i) {
                int& slot = remap[static_cast<std::size_t>(f[i])];
                if (slot < 0) {
                    slot = static_cast<int>(mesh.vertices.size());
                    mesh.vertices.push_back(tri.vertices[static_cast<std::size_t>(f[i])]);
                }
                face[i] = slot;
            }
            mesh.faces.push_back(face);
        }
    }
    if (mesh.faces.empty()) {
        throw ValueError("GraphCuts: the visibility energy left no inside volume; check that "
                         "the cameras observe the points");
    }
    return result;
}

}  // namespace alphashape::meshing
