#include "common/algorithm/texture/uv_mapping_modes.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>

#include <Eigen/Geometry>

#include "base/utils/error.hpp"

namespace alphashape::texturing {
namespace {

constexpr double kPi = 3.14159265358979323846;

void require_faces(const Mesh& mesh, const char* who) {
    if (mesh.faces.empty()) {
        throw ValueError(std::string(who) + ": the mesh has no faces");
    }
}

Eigen::Vector3d face_normal(const Mesh& mesh, std::size_t f) {
    const Eigen::Vector3i& tri = mesh.faces[f];
    const Eigen::Vector3d& a = mesh.vertices[static_cast<std::size_t>(tri[0])];
    const Eigen::Vector3d& b = mesh.vertices[static_cast<std::size_t>(tri[1])];
    const Eigen::Vector3d& c = mesh.vertices[static_cast<std::size_t>(tri[2])];
    return (b - a).cross(c - a);  // length = 2 * area
}

void bounds(const Mesh& mesh, Eigen::Vector3d* lo, Eigen::Vector3d* hi) {
    *lo = mesh.vertices.front();
    *hi = mesh.vertices.front();
    for (const Eigen::Vector3d& v : mesh.vertices) {
        *lo = lo->cwiseMin(v);
        *hi = hi->cwiseMax(v);
    }
}

/// Pool keyed by (vertex, variant): returns the pool index, creating the entry
/// with `uv` on first use.
class UvPool {
public:
    explicit UvPool(Mesh& mesh) : mesh_(mesh) {
        mesh_.uvs.clear();
        mesh_.uv_faces.clear();
        mesh_.uv_page.clear();
    }
    int get(int vertex, int variant, const Eigen::Vector2d& uv) {
        const std::uint64_t key =
            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(vertex)) << 32) |
            static_cast<std::uint64_t>(static_cast<std::uint32_t>(variant));
        const auto it = index_.find(key);
        if (it != index_.end()) {
            return it->second;
        }
        const int id = static_cast<int>(mesh_.uvs.size());
        mesh_.uvs.emplace_back(static_cast<float>(uv.x()), static_cast<float>(uv.y()));
        index_.emplace(key, id);
        return id;
    }
    int add_unkeyed(const Eigen::Vector2d& uv) {
        const int id = static_cast<int>(mesh_.uvs.size());
        mesh_.uvs.emplace_back(static_cast<float>(uv.x()), static_cast<float>(uv.y()));
        return id;
    }

private:
    Mesh& mesh_;
    std::unordered_map<std::uint64_t, int> index_;
};

}  // namespace

void map_orthophoto(Mesh& mesh, int texture_size, int padding_px) {
    require_faces(mesh, "map_orthophoto");
    if (texture_size < 1) {
        throw ValueError("map_orthophoto: texture_size must be positive");
    }
    Eigen::Vector3d lo;
    Eigen::Vector3d hi;
    bounds(mesh, &lo, &hi);
    const double extent = std::max({hi.x() - lo.x(), hi.y() - lo.y(), 1e-12});
    const double pad = static_cast<double>(std::max(padding_px, 0)) /
                       static_cast<double>(texture_size);
    const double scale = std::max(1.0 - 2.0 * pad, 1e-6) / extent;

    mesh.uvs.clear();
    mesh.uvs.reserve(mesh.vertices.size());
    for (const Eigen::Vector3d& v : mesh.vertices) {
        const double u = pad + (v.x() - lo.x()) * scale;
        const double w = pad + (hi.y() - v.y()) * scale;  // v = -north
        mesh.uvs.emplace_back(static_cast<float>(u), static_cast<float>(w));
    }
    mesh.uv_faces = mesh.faces;
    mesh.uv_page.clear();
}

std::vector<Chart> build_adaptive_charts(const Mesh& mesh, const ChartOptions& options,
                                         ChartStats* stats) {
    require_faces(mesh, "build_adaptive_charts");
    std::vector<int> flat;
    std::vector<int> walls;
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        const Eigen::Vector3d n = face_normal(mesh, f);
        const double len = n.norm();
        if (len <= 1e-18 || n.z() >= kAdaptiveVerticalThreshold * len) {
            flat.push_back(static_cast<int>(f));
        } else {
            walls.push_back(static_cast<int>(f));
        }
    }

    std::vector<Chart> charts;
    if (!flat.empty()) {
        Chart ortho;
        ortho.faces = flat;
        ortho.corner_uv.reserve(flat.size() * 3);
        for (const int f : flat) {
            const Eigen::Vector3i& tri = mesh.faces[static_cast<std::size_t>(f)];
            for (int k = 0; k < 3; ++k) {
                const Eigen::Vector3d& v = mesh.vertices[static_cast<std::size_t>(tri[k])];
                ortho.corner_uv.emplace_back(v.x(), -v.y());
            }
        }
        charts.push_back(std::move(ortho));
    }
    if (!walls.empty()) {
        // The generic builder works on a mesh of the wall faces only; its face
        // ids are mapped back to the full mesh afterwards.
        Mesh sub;
        sub.vertices = mesh.vertices;
        sub.faces.reserve(walls.size());
        for (const int f : walls) {
            sub.faces.push_back(mesh.faces[static_cast<std::size_t>(f)]);
        }
        std::vector<Chart> wall_charts = build_charts(sub, options, stats);
        for (Chart& chart : wall_charts) {
            for (int& f : chart.faces) {
                f = walls[static_cast<std::size_t>(f)];
            }
            charts.push_back(std::move(chart));
        }
    }
    return charts;
}

std::size_t map_spherical(Mesh& mesh) {
    require_faces(mesh, "map_spherical");
    Eigen::Vector3d lo;
    Eigen::Vector3d hi;
    bounds(mesh, &lo, &hi);
    const Eigen::Vector3d centre = 0.5 * (lo + hi);

    const std::size_t vertex_count = mesh.vertices.size();
    std::vector<double> u_of(vertex_count, 0.0);
    std::vector<double> v_of(vertex_count, 0.0);
    std::vector<char> pole(vertex_count, 0);
    for (std::size_t i = 0; i < vertex_count; ++i) {
        const Eigen::Vector3d d = mesh.vertices[i] - centre;
        const double r = d.norm();
        if (r < 1e-15) {
            pole[i] = 1;  // at the centre: no direction
            v_of[i] = 0.5;
            continue;
        }
        v_of[i] = std::acos(std::max(-1.0, std::min(1.0, d.y() / r))) / kPi;
        if (std::hypot(d.x(), d.z()) < 1e-12 * r) {
            pole[i] = 1;  // on the polar axis: longitude undefined
            continue;
        }
        u_of[i] = std::atan2(d.x(), d.z()) / (2.0 * kPi) + 0.5;
    }

    UvPool pool(mesh);
    mesh.uv_faces.reserve(mesh.faces.size());
    std::size_t seam_faces = 0;
    for (const Eigen::Vector3i& tri : mesh.faces) {
        double u[3] = {0.0, 0.0, 0.0};
        int variant[3] = {0, 0, 0};
        int regular = -1;
        for (int k = 0; k < 3; ++k) {
            const auto vi = static_cast<std::size_t>(tri[k]);
            u[k] = u_of[vi];
            if (!pole[vi] && regular < 0) {
                regular = k;
            }
        }
        for (int k = 0; k < 3; ++k) {
            if (pole[static_cast<std::size_t>(tri[k])]) {
                u[k] = regular >= 0 ? u[regular] : 0.5;  // borrow a longitude
            }
        }
        double lo_u = 1.0;
        double hi_u = 0.0;
        int low_count = 0;
        for (int k = 0; k < 3; ++k) {
            lo_u = std::min(lo_u, u[k]);
            hi_u = std::max(hi_u, u[k]);
            low_count += u[k] < 0.5 ? 1 : 0;
        }
        if (hi_u - lo_u > 0.5) {
            ++seam_faces;
            // Pull the minority side to the opposite edge of the image.
            const bool low_is_minority = low_count < 2;
            for (int k = 0; k < 3; ++k) {
                if (low_is_minority && u[k] < 0.5) {
                    u[k] = 1.0;
                    variant[k] = 2;
                } else if (!low_is_minority && u[k] >= 0.5) {
                    u[k] = 0.0;
                    variant[k] = 1;
                }
            }
        }
        Eigen::Vector3i out;
        for (int k = 0; k < 3; ++k) {
            const int vi = tri[k];
            const auto vs = static_cast<std::size_t>(vi);
            // A pole vertex takes the longitude of its face, so its pool entry
            // cannot be shared between faces.
            if (pole[vs]) {
                out[k] = pool.add_unkeyed(Eigen::Vector2d(u[k], v_of[vs]));
            } else {
                out[k] = pool.get(vi, variant[k], Eigen::Vector2d(u[k], v_of[vs]));
            }
        }
        mesh.uv_faces.push_back(out);
    }
    return seam_faces;
}

CameraMappingStats map_camera(Mesh& mesh, const std::vector<MappingCamera>& cameras) {
    require_faces(mesh, "map_camera");
    if (cameras.empty()) {
        throw ValueError("map_camera: no camera to map through");
    }
    const int grid = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(cameras.size()))));
    const std::size_t vertex_count = mesh.vertices.size();

    // Per camera and vertex: the pixel, or "unusable" (behind / outside).
    struct Projected {
        Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
        bool inside = false;
    };
    std::vector<std::vector<Projected>> projected(cameras.size());
    std::vector<Eigen::Vector3d> centre(cameras.size());
    for (std::size_t c = 0; c < cameras.size(); ++c) {
        const MappingCamera& cam = cameras[c];
        centre[c] = -cam.R.transpose() * cam.t;
        projected[c].resize(vertex_count);
        for (std::size_t i = 0; i < vertex_count; ++i) {
            const Eigen::Vector3d p = cam.R * mesh.vertices[i] + cam.t;
            Eigen::Vector2d px;
            if (p.z() > 1e-12 && cam.calibration.try_project(p, &px)) {
                projected[c][i].pixel = px;
                projected[c][i].inside = px.x() >= 0.0 && px.y() >= 0.0 &&
                                         px.x() <= static_cast<double>(cam.calibration.width) &&
                                         px.y() <= static_cast<double>(cam.calibration.height);
            }
        }
    }

    UvPool pool(mesh);
    mesh.uv_faces.reserve(mesh.faces.size());
    CameraMappingStats stats;
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        const Eigen::Vector3i& tri = mesh.faces[f];
        const Eigen::Vector3d n = face_normal(mesh, f);
        const Eigen::Vector3d mid = (mesh.vertices[static_cast<std::size_t>(tri[0])] +
                                     mesh.vertices[static_cast<std::size_t>(tri[1])] +
                                     mesh.vertices[static_cast<std::size_t>(tri[2])]) /
                                    3.0;
        int chosen = -1;
        for (std::size_t c = 0; c < cameras.size() && chosen < 0; ++c) {
            bool ok = n.dot(centre[c] - mid) > 0.0;
            for (int k = 0; k < 3 && ok; ++k) {
                ok = projected[c][static_cast<std::size_t>(tri[k])].inside;
            }
            if (ok) {
                chosen = static_cast<int>(c);
            }
        }
        Eigen::Vector3i out;
        if (chosen < 0) {
            ++stats.faces_unmapped;
            const int collapsed = pool.get(-1, -1, Eigen::Vector2d(0.0, 0.0));
            out = Eigen::Vector3i(collapsed, collapsed, collapsed);
        } else {
            const auto c = static_cast<std::size_t>(chosen);
            if (chosen == 0) {
                ++stats.faces_primary;
            } else {
                ++stats.faces_fallback;
            }
            const int col = chosen % grid;
            const int row = chosen / grid;
            for (int k = 0; k < 3; ++k) {
                const auto vs = static_cast<std::size_t>(tri[k]);
                const Eigen::Vector2d& px = projected[c][vs].pixel;
                const double u = (static_cast<double>(col) +
                                  px.x() / static_cast<double>(cameras[c].calibration.width)) /
                                 static_cast<double>(grid);
                const double v = (static_cast<double>(row) +
                                  px.y() / static_cast<double>(cameras[c].calibration.height)) /
                                 static_cast<double>(grid);
                out[k] = pool.get(tri[k], chosen, Eigen::Vector2d(u, v));
            }
        }
        mesh.uv_faces.push_back(out);
    }
    return stats;
}

}  // namespace alphashape::texturing
