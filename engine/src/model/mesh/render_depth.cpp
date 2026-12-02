#include "model/mesh/render_depth.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include <Eigen/Geometry>

#include "base/utils/error.hpp"

namespace alphashape {
namespace {

constexpr int kTile = 128;
constexpr double kNear = 1e-6;

/// A triangle in pixel space with the reciprocal depth at each corner.
struct ScreenTri {
    double x[3];
    double y[3];
    double inv_z[3];
};

struct FaceSlot {
    int count = 0;
    ScreenTri tri[2];
};

bool project(const Calibration& calibration, double sx, double sy, const Eigen::Vector3d& p,
             double& u, double& v) {
    if (!(p.z() > 0.0)) {
        return false;
    }
    const Eigen::Vector2d pixel = calibration.project(p);
    u = pixel.x() * sx;
    v = pixel.y() * sy;
    return std::isfinite(u) && std::isfinite(v);
}

/// Clip the camera-space triangle against z = kNear; writes up to 4 vertices.
int clip_near(const Eigen::Vector3d (&in)[3], Eigen::Vector3d (&out)[4]) {
    int n = 0;
    for (int i = 0; i < 3; ++i) {
        const Eigen::Vector3d& a = in[i];
        const Eigen::Vector3d& b = in[(i + 1) % 3];
        const bool a_in = a.z() > kNear;
        const bool b_in = b.z() > kNear;
        if (a_in) {
            out[n++] = a;
        }
        if (a_in != b_in) {
            const double s = (kNear - a.z()) / (b.z() - a.z());
            Eigen::Vector3d cut = a + s * (b - a);
            cut.z() = kNear;
            out[n++] = cut;
        }
    }
    return n;
}

/// floor() of a screen coordinate clamped so the int conversion cannot overflow.
int floor_clamped(double v) {
    return static_cast<int>(std::floor(std::clamp(v, -1.0e6, 1.0e6)));
}
int ceil_clamped(double v) {
    return static_cast<int>(std::ceil(std::clamp(v, -1.0e6, 1.0e6)));
}

}  // namespace

GeoRaster<float> render_depth(const Mesh& mesh, const Calibration& calibration,
                              const Eigen::Matrix3d& R, const Eigen::Vector3d& t, int width,
                              int height) {
    if (width <= 0 || height <= 0) {
        throw ValueError("render_depth: the output size must be positive");
    }
    check_calibration_values(calibration, "render_depth");

    GeoRaster<float> out;
    out.grid.width = width;
    out.grid.height = height;
    out.grid.origin_x = 0.0;
    out.grid.origin_y = 0.0;
    out.grid.pixel_size_x = 1.0;
    out.grid.pixel_size_y = 1.0;
    out.channels = 1;
    out.data.assign(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), 0.0F);
    if (mesh.faces.empty()) {
        return out;
    }

    const double sx = static_cast<double>(width) / static_cast<double>(calibration.width);
    const double sy = static_cast<double>(height) / static_cast<double>(calibration.height);

    // Camera-space vertices, once.
    const std::size_t vertex_count = mesh.vertices.size();
    std::vector<Eigen::Vector3d> cam(vertex_count);
    std::vector<double> pu(vertex_count, 0.0);
    std::vector<double> pv(vertex_count, 0.0);
    std::vector<char> pvalid(vertex_count, 0);
    const auto vertex_total = static_cast<std::ptrdiff_t>(vertex_count);
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t i = 0; i < vertex_total; ++i) {
        const auto k = static_cast<std::size_t>(i);
        cam[k] = R * mesh.vertices[k] + t;
        double u = 0.0;
        double v = 0.0;
        if (project(calibration, sx, sy, cam[k], u, v)) {
            pu[k] = u;
            pv[k] = v;
            pvalid[k] = 1;
        }
    }

    // Per face: cull, clip and project into up to two screen triangles.
    const std::size_t face_count = mesh.faces.size();
    std::vector<FaceSlot> slots(face_count);
    const auto face_total = static_cast<std::ptrdiff_t>(face_count);
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t fi = 0; fi < face_total; ++fi) {
        const Eigen::Vector3i& f = mesh.faces[static_cast<std::size_t>(fi)];
        const auto i0 = static_cast<std::size_t>(f[0]);
        const auto i1 = static_cast<std::size_t>(f[1]);
        const auto i2 = static_cast<std::size_t>(f[2]);
        if (i0 >= vertex_count || i1 >= vertex_count || i2 >= vertex_count) {
            continue;
        }
        const Eigen::Vector3d& a = cam[i0];
        const Eigen::Vector3d& b = cam[i1];
        const Eigen::Vector3d& c = cam[i2];
        const Eigen::Vector3d edge1 = b - a;
        const Eigen::Vector3d edge2 = c - a;
        const Eigen::Vector3d normal = edge1.cross(edge2);
        // The normal points out of the surface; the camera sees the face when it
        // points toward the origin.
        if (normal.dot(a) >= 0.0) {
            continue;
        }
        FaceSlot& slot = slots[static_cast<std::size_t>(fi)];
        if (pvalid[i0] != 0 && pvalid[i1] != 0 && pvalid[i2] != 0) {
            ScreenTri& s = slot.tri[0];
            const std::size_t idx[3] = {i0, i1, i2};
            for (int k = 0; k < 3; ++k) {
                s.x[k] = pu[idx[k]];
                s.y[k] = pv[idx[k]];
                s.inv_z[k] = 1.0 / cam[idx[k]].z();
            }
            slot.count = 1;
            continue;
        }
        const Eigen::Vector3d tri[3] = {a, b, c};
        Eigen::Vector3d poly[4];
        const int n = clip_near(tri, poly);
        if (n < 3) {
            continue;
        }
        double u[4];
        double v[4];
        bool ok = true;
        for (int k = 0; k < n; ++k) {
            ok = ok && project(calibration, sx, sy, poly[k], u[k], v[k]);
        }
        if (!ok) {
            continue;
        }
        for (int part = 0; part < n - 2; ++part) {
            const int corner[3] = {0, part + 1, part + 2};
            ScreenTri& s = slot.tri[part];
            for (int k = 0; k < 3; ++k) {
                s.x[k] = u[corner[k]];
                s.y[k] = v[corner[k]];
                s.inv_z[k] = 1.0 / poly[corner[k]].z();
            }
            ++slot.count;
        }
    }

    // Bin the screen triangles per tile.
    const int tiles_x = (width + kTile - 1) / kTile;
    const int tiles_y = (height + kTile - 1) / kTile;
    const auto tile_count = static_cast<std::size_t>(tiles_x) * static_cast<std::size_t>(tiles_y);
    std::vector<ScreenTri> tris;
    tris.reserve(face_count);
    std::vector<std::vector<std::uint32_t>> bins(tile_count);
    for (const FaceSlot& slot : slots) {
        for (int part = 0; part < slot.count; ++part) {
            const ScreenTri& s = slot.tri[part];
            const double min_x = std::min({s.x[0], s.x[1], s.x[2]});
            const double max_x = std::max({s.x[0], s.x[1], s.x[2]});
            const double min_y = std::min({s.y[0], s.y[1], s.y[2]});
            const double max_y = std::max({s.y[0], s.y[1], s.y[2]});
            if (max_x < 0.0 || max_y < 0.0 || min_x > static_cast<double>(width) ||
                min_y > static_cast<double>(height)) {
                continue;
            }
            const int x0 = std::max(0, floor_clamped(min_x) / kTile);
            const int x1 =
                std::min(tiles_x - 1, floor_clamped(std::max(max_x, 0.0)) / kTile);
            const int y0 = std::max(0, floor_clamped(min_y) / kTile);
            const int y1 =
                std::min(tiles_y - 1, floor_clamped(std::max(max_y, 0.0)) / kTile);
            if (tris.size() >= std::numeric_limits<std::uint32_t>::max()) {
                break;
            }
            const auto id = static_cast<std::uint32_t>(tris.size());
            tris.push_back(s);
            for (int ty = y0; ty <= y1; ++ty) {
                for (int tx = x0; tx <= x1; ++tx) {
                    bins[static_cast<std::size_t>(ty) * static_cast<std::size_t>(tiles_x) +
                         static_cast<std::size_t>(tx)]
                        .push_back(id);
                }
            }
        }
    }

    // Rasterise each tile independently.
    const auto tiles_total = static_cast<std::ptrdiff_t>(tile_count);
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (std::ptrdiff_t ti = 0; ti < tiles_total; ++ti) {
        const auto tile = static_cast<std::size_t>(ti);
        const std::vector<std::uint32_t>& list = bins[tile];
        if (list.empty()) {
            continue;
        }
        const int tile_x = static_cast<int>(tile % static_cast<std::size_t>(tiles_x)) * kTile;
        const int tile_y = static_cast<int>(tile / static_cast<std::size_t>(tiles_x)) * kTile;
        const int tile_x1 = std::min(width, tile_x + kTile);
        const int tile_y1 = std::min(height, tile_y + kTile);
        for (const std::uint32_t id : list) {
            const ScreenTri& s = tris[id];
            const double area = (s.x[1] - s.x[0]) * (s.y[2] - s.y[0]) -
                                (s.x[2] - s.x[0]) * (s.y[1] - s.y[0]);
            if (!(std::fabs(area) > 1e-12)) {
                continue;
            }
            const double inv_area = 1.0 / area;
            const int px0 = std::max(
                tile_x, floor_clamped(std::min({s.x[0], s.x[1], s.x[2]}) - 0.5));
            const int px1 = std::min(
                tile_x1 - 1, ceil_clamped(std::max({s.x[0], s.x[1], s.x[2]}) - 0.5));
            const int py0 = std::max(
                tile_y, floor_clamped(std::min({s.y[0], s.y[1], s.y[2]}) - 0.5));
            const int py1 = std::min(
                tile_y1 - 1, ceil_clamped(std::max({s.y[0], s.y[1], s.y[2]}) - 0.5));
            for (int py = py0; py <= py1; ++py) {
                const double cy = static_cast<double>(py) + 0.5;
                for (int px = px0; px <= px1; ++px) {
                    const double cx = static_cast<double>(px) + 0.5;
                    // Barycentric weights from signed sub-areas (sign-normalised).
                    const double w0 = ((s.x[1] - cx) * (s.y[2] - cy) -
                                       (s.x[2] - cx) * (s.y[1] - cy)) * inv_area;
                    const double w1 = ((s.x[2] - cx) * (s.y[0] - cy) -
                                       (s.x[0] - cx) * (s.y[2] - cy)) * inv_area;
                    const double w2 = 1.0 - w0 - w1;
                    if (w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9) {
                        continue;
                    }
                    const double inv = w0 * s.inv_z[0] + w1 * s.inv_z[1] + w2 * s.inv_z[2];
                    if (!(inv > 0.0)) {
                        continue;
                    }
                    const auto depth = static_cast<float>(1.0 / inv);
                    float& slot = out.at(px, py);
                    if (slot == 0.0F || depth < slot) {
                        slot = depth;
                    }
                }
            }
        }
    }
    return out;
}

GeoRaster<std::uint8_t> render_mask(const Mesh& mesh, const Calibration& calibration,
                                    const Eigen::Matrix3d& R, const Eigen::Vector3d& t, int width,
                                    int height) {
    const GeoRaster<float> depth = render_depth(mesh, calibration, R, t, width, height);
    GeoRaster<std::uint8_t> mask;
    mask.grid = depth.grid;
    mask.channels = 1;
    mask.data.resize(depth.data.size());
    for (std::size_t i = 0; i < depth.data.size(); ++i) {
        mask.data[i] = depth.data[i] > 0.0F ? 255 : 0;
    }
    return mask;
}

}  // namespace alphashape
