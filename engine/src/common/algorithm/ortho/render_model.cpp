#include "common/algorithm/ortho/render_model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "model/camera/calibration.hpp"

namespace alphashape::ortho {

namespace {

/// A mesh vertex in the camera's buffer: buffer-pixel coordinates and depth.
struct ProjectedVertex {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    bool ok = false;
};

constexpr double kRelativeSlack = 0.01;

/// The calibration in the parameter order try_project_point() expects.
void pack_calibration(const Calibration& c, double* params) {
    params[0] = c.f;
    params[1] = c.cx;
    params[2] = c.cy;
    params[3] = c.b1;
    params[4] = c.b2;
    params[5] = c.k1;
    params[6] = c.k2;
    params[7] = c.k3;
    params[8] = c.k4;
    params[9] = c.p1;
    params[10] = c.p2;
    params[11] = c.p3;
    params[12] = c.p4;
}

}  // namespace

bool MeshDepthMap::occludes(double u, double v, double z, double tolerance) const {
    if (empty() || !(scale > 0.0)) {
        return false;
    }
    const int col = std::clamp(static_cast<int>(std::floor(u / scale)), 0, width - 1);
    const int row = std::clamp(static_cast<int>(std::floor(v / scale)), 0, height - 1);
    const float nearest = depth[static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                                static_cast<std::size_t>(col)];
    if (!std::isfinite(nearest)) {
        return false;
    }
    return static_cast<double>(nearest) < z - tolerance - kRelativeSlack * z;
}

MeshDepthMap render_mesh_depth(const Mesh& mesh, const OrthoCamera& camera, int max_side) {
    MeshDepthMap map;
    const double sensor_w = static_cast<double>(camera.calibration.width);
    const double sensor_h = static_cast<double>(camera.calibration.height);
    if (mesh.empty() || !(sensor_w > 0.0) || !(sensor_h > 0.0) || max_side <= 0) {
        return map;
    }
    map.scale = std::max(1.0, std::max(sensor_w, sensor_h) / static_cast<double>(max_side));
    map.width = std::max(1, static_cast<int>(std::ceil(sensor_w / map.scale)));
    map.height = std::max(1, static_cast<int>(std::ceil(sensor_h / map.scale)));
    map.depth.assign(static_cast<std::size_t>(map.width) * static_cast<std::size_t>(map.height),
                     std::numeric_limits<float>::infinity());

    double params[kCalibrationParamCount] = {};
    pack_calibration(camera.calibration, params);

    std::vector<ProjectedVertex> projected(mesh.vertices.size());
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        const Eigen::Vector3d p_cam = camera.R * mesh.vertices[i] + camera.t;
        if (!(p_cam.z() > 1e-6)) {
            continue;
        }
        const double arr[3] = {p_cam.x(), p_cam.y(), p_cam.z()};
        double pixel[2] = {0.0, 0.0};
        if (!try_project_point(camera.calibration.type, camera.calibration.width,
                               camera.calibration.height, params, arr, pixel)) {
            continue;
        }
        if (!std::isfinite(pixel[0]) || !std::isfinite(pixel[1])) {
            continue;
        }
        projected[i].x = pixel[0] / map.scale;
        projected[i].y = pixel[1] / map.scale;
        projected[i].z = p_cam.z();
        projected[i].ok = true;
    }

    constexpr double kEdgeSlack = 1e-9;
    for (const Eigen::Vector3i& face : mesh.faces) {
        const ProjectedVertex& a = projected[static_cast<std::size_t>(face[0])];
        const ProjectedVertex& b = projected[static_cast<std::size_t>(face[1])];
        const ProjectedVertex& c = projected[static_cast<std::size_t>(face[2])];
        if (!a.ok || !b.ok || !c.ok) {
            continue;
        }
        const double area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if (!(std::abs(area) > 1e-12)) {
            continue;  // edge-on: covers no pixel centre
        }
        const double min_x = std::min({a.x, b.x, c.x});
        const double max_x = std::max({a.x, b.x, c.x});
        const double min_y = std::min({a.y, b.y, c.y});
        const double max_y = std::max({a.y, b.y, c.y});
        // Pixel centres sit at (i + 0.5): the first and last pixel whose centre
        // can fall inside the bounding box.
        const int col0 = std::max(0, static_cast<int>(std::ceil(min_x - 0.5)));
        const int col1 = std::min(map.width - 1, static_cast<int>(std::floor(max_x - 0.5)));
        const int row0 = std::max(0, static_cast<int>(std::ceil(min_y - 0.5)));
        const int row1 = std::min(map.height - 1, static_cast<int>(std::floor(max_y - 0.5)));
        if (col0 > col1 || row0 > row1) {
            continue;
        }
        const double inv_a = 1.0 / a.z;
        const double inv_b = 1.0 / b.z;
        const double inv_c = 1.0 / c.z;
        for (int row = row0; row <= row1; ++row) {
            const double py = static_cast<double>(row) + 0.5;
            for (int col = col0; col <= col1; ++col) {
                const double px = static_cast<double>(col) + 0.5;
                // Barycentric weights, normalised by the signed area so the test
                // is orientation independent.
                const double w0 = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) / area;
                const double w1 = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) / area;
                const double w2 = 1.0 - w0 - w1;
                if (w0 < -kEdgeSlack || w1 < -kEdgeSlack || w2 < -kEdgeSlack) {
                    continue;
                }
                // 1/z is affine in screen space for a pinhole; it is the
                // perspective-correct interpolant.
                const double inv_z = w0 * inv_a + w1 * inv_b + w2 * inv_c;
                if (!(inv_z > 0.0)) {
                    continue;
                }
                const float z = static_cast<float>(1.0 / inv_z);
                float& slot = map.depth[static_cast<std::size_t>(row) *
                                            static_cast<std::size_t>(map.width) +
                                        static_cast<std::size_t>(col)];
                if (z < slot) {
                    slot = z;
                }
            }
        }
    }
    return map;
}

}  // namespace alphashape::ortho
