#include "common/algorithm/mesh/refine.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include <Eigen/Geometry>

#include "base/utils/error.hpp"
#include "common/algorithm/mesh/refine_cost.hpp"
#include "common/algorithm/texture/face_views.hpp"

namespace alphashape {
namespace {

constexpr int kMaxSearchSteps = 16;
constexpr std::size_t kBlock = 8192;  // vertices per cancellation block

/// Compressed vertex -> incident faces and vertex -> neighbouring vertices.
/// Connectivity is fixed during refinement, so this is built once.
struct Topology {
    std::vector<std::size_t> face_offsets;
    std::vector<int> face_list;
    std::vector<std::size_t> nbr_offsets;
    std::vector<int> nbr_list;
};

Topology build_topology(const Mesh& mesh) {
    const std::size_t nv = mesh.vertices.size();
    Topology topo;
    topo.face_offsets.assign(nv + 1, 0);
    for (const Eigen::Vector3i& f : mesh.faces) {
        for (int c = 0; c < 3; ++c) {
            ++topo.face_offsets[static_cast<std::size_t>(f[c]) + 1];
        }
    }
    for (std::size_t v = 0; v < nv; ++v) {
        topo.face_offsets[v + 1] += topo.face_offsets[v];
    }
    topo.face_list.assign(topo.face_offsets[nv], 0);
    std::vector<std::size_t> cursor(topo.face_offsets.begin(), topo.face_offsets.end() - 1);
    for (std::size_t fi = 0; fi < mesh.faces.size(); ++fi) {
        for (int c = 0; c < 3; ++c) {
            topo.face_list[cursor[static_cast<std::size_t>(mesh.faces[fi][c])]++] =
                static_cast<int>(fi);
        }
    }

    topo.nbr_offsets.assign(nv + 1, 0);
    std::vector<std::vector<int>> nbrs(nv);
    for (const Eigen::Vector3i& f : mesh.faces) {
        for (int c = 0; c < 3; ++c) {
            const int a = f[c];
            const int b = f[(c + 1) % 3];
            nbrs[static_cast<std::size_t>(a)].push_back(b);
            nbrs[static_cast<std::size_t>(b)].push_back(a);
        }
    }
    for (std::size_t v = 0; v < nv; ++v) {
        std::sort(nbrs[v].begin(), nbrs[v].end());
        nbrs[v].erase(std::unique(nbrs[v].begin(), nbrs[v].end()), nbrs[v].end());
        topo.nbr_offsets[v + 1] = topo.nbr_offsets[v] + nbrs[v].size();
    }
    topo.nbr_list.reserve(topo.nbr_offsets[nv]);
    for (std::size_t v = 0; v < nv; ++v) {
        topo.nbr_list.insert(topo.nbr_list.end(), nbrs[v].begin(), nbrs[v].end());
    }
    return topo;
}

/// Area-weighted vertex normals; zero for a vertex with no usable face.
std::vector<Eigen::Vector3d> vertex_normals(const Mesh& mesh) {
    std::vector<Eigen::Vector3d> normals(mesh.vertices.size(), Eigen::Vector3d::Zero());
    for (const Eigen::Vector3i& f : mesh.faces) {
        const Eigen::Vector3d& a = mesh.vertices[static_cast<std::size_t>(f[0])];
        const Eigen::Vector3d& b = mesh.vertices[static_cast<std::size_t>(f[1])];
        const Eigen::Vector3d& c = mesh.vertices[static_cast<std::size_t>(f[2])];
        const Eigen::Vector3d n = (b - a).cross(c - a);  // length = 2 * area
        for (int k = 0; k < 3; ++k) {
            normals[static_cast<std::size_t>(f[k])] += n;
        }
    }
    for (Eigen::Vector3d& n : normals) {
        const double len = n.norm();
        n = len > 1e-18 ? Eigen::Vector3d(n / len) : Eigen::Vector3d::Zero();
    }
    return normals;
}

double mean_edge_length(const Mesh& mesh) {
    double sum = 0.0;
    std::size_t count = 0;
    for (const Eigen::Vector3i& f : mesh.faces) {
        for (int c = 0; c < 3; ++c) {
            sum += (mesh.vertices[static_cast<std::size_t>(f[c])] -
                    mesh.vertices[static_cast<std::size_t>(f[(c + 1) % 3])])
                       .norm();
            ++count;
        }
    }
    return count > 0 ? sum / static_cast<double>(count) : 0.0;
}

void validate(const Mesh& mesh, const std::vector<RefineView>& views, const RefineOptions& o) {
    if (mesh.empty()) {
        throw ValueError("refine_mesh: the mesh has no faces");
    }
    if (views.empty()) {
        throw ValueError("refine_mesh: no views to refine against");
    }
    const int nv = static_cast<int>(mesh.vertices.size());
    for (const Eigen::Vector3i& f : mesh.faces) {
        for (int c = 0; c < 3; ++c) {
            if (f[c] < 0 || f[c] >= nv) {
                throw ValueError("refine_mesh: a face index is outside the vertex array");
            }
        }
    }
    if (o.iterations < 1 || o.iterations > 64) {
        throw ValueError("refine_mesh: iterations must be within 1..64");
    }
    if (!(o.lambda >= 0.0 && o.lambda <= 1.0)) {
        throw ValueError("refine_mesh: lambda must be within 0..1");
    }
    if (o.neighbourhood < 2) {
        throw ValueError("refine_mesh: neighbourhood must be at least 2");
    }
    if (o.min_visibility < 2) {
        throw ValueError("refine_mesh: min_visibility must be at least 2");
    }
    if (o.search_steps < 1 || o.search_steps > kMaxSearchSteps) {
        throw ValueError("refine_mesh: search_steps must be within 1.." +
                         std::to_string(kMaxSearchSteps));
    }
    if (!(o.search_range > 0.0) || !std::isfinite(o.search_range)) {
        throw ValueError("refine_mesh: search_range must be positive");
    }
    if (!(o.range_decay > 0.0 && o.range_decay <= 1.0)) {
        throw ValueError("refine_mesh: range_decay must be within (0, 1]");
    }
    if (o.patch_half < 1 || o.patch_half > 7) {
        throw ValueError("refine_mesh: patch_half must be within 1..7");
    }
}

/// The views a vertex is scored against, best first (reference at index 0):
/// those that see at least half of its incident faces, ordered by how many they
/// see, then by how squarely they face the vertex normal. Empty when fewer than
/// `min_visibility` views qualify.
std::vector<int> pick_views(std::size_t v, const Mesh& mesh, const Eigen::Vector3d& normal,
                            const Topology& topo, const texturing::FaceViews& face_views,
                            const std::vector<RefineView>& views, const RefineOptions& o) {
    const std::size_t f0 = topo.face_offsets[v];
    const std::size_t f1 = topo.face_offsets[v + 1];
    const std::size_t nfaces = f1 - f0;
    if (nfaces == 0) {
        return {};
    }
    std::vector<int> ids;
    for (std::size_t k = f0; k < f1; ++k) {
        const auto& vis = face_views.visible[static_cast<std::size_t>(topo.face_list[k])];
        ids.insert(ids.end(), vis.begin(), vis.end());
    }
    std::sort(ids.begin(), ids.end());

    struct Candidate {
        int id;
        std::size_t count;
        double cosine;
    };
    std::vector<Candidate> candidates;
    for (std::size_t a = 0; a < ids.size();) {
        std::size_t b = a;
        while (b < ids.size() && ids[b] == ids[a]) {
            ++b;
        }
        const std::size_t count = b - a;
        if (count * 2 >= nfaces) {
            const RefineView& view = views[static_cast<std::size_t>(ids[a])];
            const Eigen::Vector3d to_cam = view.centre - mesh.vertices[v];
            const double len = to_cam.norm();
            const double cosine = len > 0.0 ? normal.dot(to_cam) / len : 0.0;
            candidates.push_back({ids[a], count, cosine});
        }
        a = b;
    }
    if (static_cast<int>(candidates.size()) < o.min_visibility) {
        return {};
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& x, const Candidate& y) {
        if (x.count != y.count) {
            return x.count > y.count;
        }
        if (x.cosine != y.cosine) {
            return x.cosine > y.cosine;
        }
        return x.id < y.id;
    });
    const std::size_t keep = std::min(candidates.size(), static_cast<std::size_t>(o.neighbourhood));
    std::vector<int> selected;
    selected.reserve(keep);
    for (std::size_t i = 0; i < keep; ++i) {
        selected.push_back(candidates[i].id);
    }
    return selected;
}

/// Outcome of the line search at one vertex.
struct Shift {
    double value = 0.0;   ///< signed distance along the normal
    bool scored = false;  ///< the unmoved position could be evaluated
};

/// 1-D search along `normal`: 2K + 1 offsets within +-`range`, best by cost,
/// refined by a parabola through the minimum and its neighbours.
Shift search_vertex(const std::vector<RefineView>& views, const std::vector<int>& selected,
                    const Eigen::Vector3d& position, const Eigen::Vector3d& normal, double range,
                    const RefineOptions& o) {
    Shift shift;
    const int K = o.search_steps;
    const int count = 2 * K + 1;
    const double step = range / static_cast<double>(K);

    // Tangent frame from the axis least aligned with the normal.
    Eigen::Vector3d axis = Eigen::Vector3d::UnitX();
    if (std::abs(normal.y()) < std::abs(normal.x()) && std::abs(normal.y()) <= std::abs(normal.z())) {
        axis = Eigen::Vector3d::UnitY();
    } else if (std::abs(normal.z()) < std::abs(normal.x()) &&
               std::abs(normal.z()) < std::abs(normal.y())) {
        axis = Eigen::Vector3d::UnitZ();
    }
    const Eigen::Vector3d u = normal.cross(axis).normalized();
    const Eigen::Vector3d w = normal.cross(u);

    std::vector<PatchCost> costs(static_cast<std::size_t>(count));
    for (int k = 0; k < count; ++k) {
        const double offset = static_cast<double>(k - K) * step;
        costs[static_cast<std::size_t>(k)] = evaluate_patch_cost(
            views, selected, position + offset * normal, u, w, o.patch_half,
            std::max(1, o.min_visibility - 1));
    }
    if (!costs[static_cast<std::size_t>(K)].valid) {
        return shift;
    }
    shift.scored = true;
    const double centre_cost = costs[static_cast<std::size_t>(K)].cost;

    int best = K;
    for (int k = 0; k < count; ++k) {
        const PatchCost& c = costs[static_cast<std::size_t>(k)];
        if (c.valid && c.cost < costs[static_cast<std::size_t>(best)].cost) {
            best = k;
        }
    }
    if (best == K || centre_cost - costs[static_cast<std::size_t>(best)].cost < o.min_gain) {
        return shift;  // unmoved is as good as anything within the margin
    }
    double fractional = 0.0;
    if (best > 0 && best < count - 1 && costs[static_cast<std::size_t>(best - 1)].valid &&
        costs[static_cast<std::size_t>(best + 1)].valid) {
        const double cm = costs[static_cast<std::size_t>(best - 1)].cost;
        const double cb = costs[static_cast<std::size_t>(best)].cost;
        const double cp = costs[static_cast<std::size_t>(best + 1)].cost;
        const double denom = cm - 2.0 * cb + cp;
        if (denom > 1e-12) {
            fractional = std::clamp(0.5 * (cm - cp) / denom, -0.5, 0.5);
        }
    }
    shift.value = (static_cast<double>(best - K) + fractional) * step;
    return shift;
}

/// Blend each vertex's shift with the mean of its scored neighbours' shifts.
/// A vertex no view could score takes lambda times that mean, so unseen
/// patches follow their neighbours instead of staying behind.
std::vector<double> blend_shifts(const std::vector<Shift>& raw, const Topology& topo,
                                 double lambda) {
    const std::size_t nv = raw.size();
    std::vector<double> out(nv, 0.0);
    for (std::size_t v = 0; v < nv; ++v) {
        double sum = 0.0;
        int count = 0;
        for (std::size_t k = topo.nbr_offsets[v]; k < topo.nbr_offsets[v + 1]; ++k) {
            const Shift& s = raw[static_cast<std::size_t>(topo.nbr_list[k])];
            if (s.scored) {
                sum += s.value;
                ++count;
            }
        }
        const double mean = count > 0 ? sum / static_cast<double>(count) : 0.0;
        if (raw[v].scored) {
            out[v] = count > 0 ? (1.0 - lambda) * raw[v].value + lambda * mean : raw[v].value;
        } else {
            out[v] = lambda * mean;
        }
    }
    return out;
}

}  // namespace

RefineResult refine_mesh(Mesh& mesh, const std::vector<RefineView>& views,
                         const RefineOptions& options, const std::function<void(double)>& progress,
                         const std::function<bool()>& cancelled) {
    validate(mesh, views, options);
    RefineResult result;
    const auto report = [&](double f) {
        if (progress) {
            progress(f);
        }
    };
    const auto stop = [&]() { return cancelled && cancelled(); };

    // Face-view selection reads only each image's size, so a 1-channel stand-in
    // at the working resolution is enough; the pixels live in RefineView::gray.
    std::vector<Image> stand_ins;
    stand_ins.reserve(views.size());
    std::vector<texturing::TexView> tex_views(views.size());
    for (std::size_t i = 0; i < views.size(); ++i) {
        stand_ins.emplace_back(views[i].gray.width(), views[i].gray.height(), 1);
        tex_views[i].camera_id = static_cast<std::int32_t>(i);
        tex_views[i].image = &stand_ins[i];
        tex_views[i].calibration = views[i].calibration;
        tex_views[i].R = views[i].R;
        tex_views[i].t = views[i].t;
    }

    Mesh work = mesh;  // positions move here; `mesh` changes only on success
    const Topology topo = build_topology(work);
    const std::size_t nv = work.vertices.size();
    const double edge = mean_edge_length(work);
    if (!(edge > 0.0)) {
        throw ValueError("refine_mesh: the mesh has zero-length edges only");
    }
    std::vector<bool> ever_moved(nv, false);

    double range = options.search_range * edge;
    for (int it = 0; it < options.iterations; ++it) {
        const double base = static_cast<double>(it) / static_cast<double>(options.iterations);
        const double span = 1.0 / static_cast<double>(options.iterations);
        if (stop()) {
            return result;
        }
        const texturing::FaceViews face_views =
            texturing::select_face_views(work, tex_views, texturing::FaceViewOptions{});
        report(base + 0.2 * span);

        const std::vector<Eigen::Vector3d> normals = vertex_normals(work);
        std::vector<Shift> raw(nv);
        for (std::size_t b0 = 0; b0 < nv; b0 += kBlock) {
            if (stop()) {
                return result;
            }
            const std::size_t b1 = std::min(nv, b0 + kBlock);
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(dynamic, 64)
#endif
            for (std::int64_t i = static_cast<std::int64_t>(b0); i < static_cast<std::int64_t>(b1);
                 ++i) {
                const std::size_t v = static_cast<std::size_t>(i);
                if (normals[v].squaredNorm() < 0.5) {
                    continue;  // no usable normal
                }
                const std::vector<int> selected =
                    pick_views(v, work, normals[v], topo, face_views, views, options);
                if (selected.size() < 2) {
                    continue;
                }
                raw[v] = search_vertex(views, selected, work.vertices[v], normals[v], range,
                                       options);
            }
            report(base + span * (0.2 + 0.7 * static_cast<double>(b1) / static_cast<double>(nv)));
        }

        const std::vector<double> shifts = blend_shifts(raw, topo, options.lambda);
        for (std::size_t v = 0; v < nv; ++v) {
            if (it == 0 && raw[v].scored) {
                ++result.scored_vertices;
            }
            if (shifts[v] != 0.0 && normals[v].squaredNorm() >= 0.5) {
                work.vertices[v] += shifts[v] * normals[v];
                ever_moved[v] = true;
            }
        }
        range *= options.range_decay;
        report(base + span);
    }

    for (std::size_t v = 0; v < nv; ++v) {
        if (ever_moved[v]) {
            ++result.moved_vertices;
        }
    }
    mesh.vertices = std::move(work.vertices);
    result.completed = true;
    report(1.0);
    return result;
}

}  // namespace alphashape
