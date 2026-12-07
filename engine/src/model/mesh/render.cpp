#include "model/mesh/render.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include <Eigen/Geometry>

#include "base/utils/error.hpp"
#include "model/mesh/rasterize.hpp"

namespace alphashape {
namespace {

std::uint8_t to_byte(double value) {
    return static_cast<std::uint8_t>(std::clamp(std::lround(value), 0L, 255L));
}

/// Bilinear sample of a texture page at (u, v) in [0, 1]^2 (v down, texel
/// centres at (i + 0.5) / size), edge-clamped. Writes RGB.
void sample_texture(const Image& page, double u, double v, double (&rgb)[3]) {
    const double x = std::clamp(u * page.width() - 0.5, 0.0, static_cast<double>(page.width() - 1));
    const double y =
        std::clamp(v * page.height() - 0.5, 0.0, static_cast<double>(page.height() - 1));
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, page.width() - 1);
    const int y1 = std::min(y0 + 1, page.height() - 1);
    const double fx = x - static_cast<double>(x0);
    const double fy = y - static_cast<double>(y0);
    for (int c = 0; c < 3; ++c) {
        const int channel = page.channels() == 3 ? c : 0;
        const double top = static_cast<double>(page.at(x0, y0, channel)) * (1.0 - fx) +
                           static_cast<double>(page.at(x1, y0, channel)) * fx;
        const double bottom = static_cast<double>(page.at(x0, y1, channel)) * (1.0 - fx) +
                              static_cast<double>(page.at(x1, y1, channel)) * fx;
        rgb[c] = top * (1.0 - fy) + bottom * fy;
    }
}

/// Barycentric coordinates of the point `p` on the plane of triangle (a, b, c);
/// the centroid for a degenerate triangle. Clamped to the triangle.
Eigen::Vector3d barycentric(const Eigen::Vector3d& p, const Eigen::Vector3d& a,
                            const Eigen::Vector3d& b, const Eigen::Vector3d& c) {
    const Eigen::Vector3d e1 = b - a;
    const Eigen::Vector3d e2 = c - a;
    const Eigen::Vector3d w = p - a;
    const double d00 = e1.dot(e1);
    const double d01 = e1.dot(e2);
    const double d11 = e2.dot(e2);
    const double d20 = w.dot(e1);
    const double d21 = w.dot(e2);
    const double denom = d00 * d11 - d01 * d01;
    if (!(std::abs(denom) > 1e-300)) {
        return Eigen::Vector3d::Constant(1.0 / 3.0);
    }
    const double l1 = (d11 * d20 - d01 * d21) / denom;
    const double l2 = (d00 * d21 - d01 * d20) / denom;
    Eigen::Vector3d bary(1.0 - l1 - l2, l1, l2);
    bary = bary.cwiseMax(0.0);
    const double sum = bary.sum();
    return sum > 0.0 ? Eigen::Vector3d(bary / sum) : Eigen::Vector3d::Constant(1.0 / 3.0);
}

}  // namespace

Calibration scale_calibration(const Calibration& calibration, double scale) {
    if (!(scale > 0.0) || !std::isfinite(scale)) {
        throw ValueError("scale_calibration: the scale must be positive");
    }
    Calibration out = calibration;
    out.width = std::max(1, static_cast<int>(std::lround(calibration.width * scale)));
    out.height = std::max(1, static_cast<int>(std::lround(calibration.height * scale)));
    out.f = calibration.f * scale;
    out.cx = calibration.cx * scale;
    out.cy = calibration.cy * scale;
    out.b1 = calibration.b1 * scale;
    out.b2 = calibration.b2 * scale;
    out.covariance = Eigen::MatrixXd();
    out.covariance_params.clear();
    return out;
}

MeshRender render_mesh_image(const Mesh& mesh, const std::vector<Image>& textures,
                             const Calibration& calibration, const Eigen::Matrix3d& R,
                             const Eigen::Vector3d& t, const RenderOptions& options) {
    check_calibration_values(calibration, "render_mesh_image");
    const DepthBuffer zbuffer = render_depth(mesh, calibration, R, t);

    MeshRender out;
    out.image = Image(zbuffer.width, zbuffer.height, 3);
    out.coverage.assign(static_cast<std::size_t>(zbuffer.width) *
                            static_cast<std::size_t>(zbuffer.height),
                        0);

    const bool use_page = options.texture && !textures.empty() && !textures.front().empty() &&
                          !mesh.uvs.empty() &&
                          (mesh.uv_faces.size() == mesh.faces.size() ||
                           mesh.uvs.size() == mesh.vertices.size());
    const bool use_colours =
        options.texture && !use_page && mesh.colours.size() == mesh.vertices.size() * 3;
    const bool pooled_uv = mesh.uv_faces.size() == mesh.faces.size();

    for (int y = 0; y < zbuffer.height; ++y) {
        for (int x = 0; x < zbuffer.width; ++x) {
            const std::size_t index =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(zbuffer.width) +
                static_cast<std::size_t>(x);
            const std::int32_t face_id = zbuffer.face[index];
            if (face_id < 0) {
                for (int c = 0; c < 3; ++c) {
                    out.image.at(x, y, c) = options.background[static_cast<std::size_t>(c)];
                }
                continue;
            }
            out.coverage[index] = 255;

            const Eigen::Vector3i& corners = mesh.faces[static_cast<std::size_t>(face_id)];
            const Eigen::Vector3d xc[3] = {
                R * mesh.vertices[static_cast<std::size_t>(corners[0])] + t,
                R * mesh.vertices[static_cast<std::size_t>(corners[1])] + t,
                R * mesh.vertices[static_cast<std::size_t>(corners[2])] + t};
            const Eigen::Vector3d ray =
                calibration.unproject(Eigen::Vector2d(x + 0.5, y + 0.5));
            const Eigen::Vector3d point = static_cast<double>(zbuffer.depth[index]) * ray;
            const Eigen::Vector3d bary = barycentric(point, xc[0], xc[1], xc[2]);

            double rgb[3] = {0.0, 0.0, 0.0};
            if (use_page) {
                Eigen::Vector3i uv_index = corners;
                if (pooled_uv) {
                    uv_index = mesh.uv_faces[static_cast<std::size_t>(face_id)];
                }
                Eigen::Vector2d uv = Eigen::Vector2d::Zero();
                for (int k = 0; k < 3; ++k) {
                    const Eigen::Vector2f& coord = mesh.uvs[static_cast<std::size_t>(uv_index[k])];
                    uv += bary[k] * coord.cast<double>();
                }
                sample_texture(textures.front(), uv.x(), uv.y(), rgb);
            } else if (use_colours) {
                for (int k = 0; k < 3; ++k) {
                    const std::size_t base = static_cast<std::size_t>(corners[k]) * 3;
                    for (int c = 0; c < 3; ++c) {
                        rgb[c] += bary[k] * static_cast<double>(mesh.colours[base + static_cast<std::size_t>(c)]);
                    }
                }
            } else {
                const Eigen::Vector3d normal = (xc[1] - xc[0]).cross(xc[2] - xc[0]);
                const double length = normal.norm();
                const double facing = length > 0.0 ? std::abs(normal.dot(ray)) / length : 0.0;
                const double grey = 40.0 + 200.0 * facing;
                rgb[0] = rgb[1] = rgb[2] = grey;
            }
            for (int c = 0; c < 3; ++c) {
                out.image.at(x, y, c) = to_byte(rgb[c]);
            }
        }
    }
    return out;
}

std::vector<std::uint8_t> render_mesh_mask(const Mesh& mesh, const Calibration& calibration,
                                           const Eigen::Matrix3d& R, const Eigen::Vector3d& t) {
    check_calibration_values(calibration, "render_mesh_mask");
    const DepthBuffer zbuffer = render_depth(mesh, calibration, R, t);
    std::vector<std::uint8_t> mask(zbuffer.face.size(), 0);
    for (std::size_t k = 0; k < mask.size(); ++k) {
        mask[k] = zbuffer.face[k] >= 0 ? 1 : 0;
    }
    return mask;
}

MeshRender render_mesh_normal_map(const Mesh& mesh, const Calibration& calibration,
                                  const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                                  const RenderOptions& options) {
    check_calibration_values(calibration, "render_mesh_normal_map");
    const DepthBuffer zbuffer = render_depth(mesh, calibration, R, t);
    MeshRender out;
    out.image = Image(zbuffer.width, zbuffer.height, 3);
    out.coverage.assign(zbuffer.face.size(), 0);
    for (int y = 0; y < zbuffer.height; ++y) {
        for (int x = 0; x < zbuffer.width; ++x) {
            const std::size_t index =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(zbuffer.width) +
                static_cast<std::size_t>(x);
            const std::int32_t face_id = zbuffer.face[index];
            if (face_id < 0) {
                for (int c = 0; c < 3; ++c) {
                    out.image.at(x, y, c) = options.background[static_cast<std::size_t>(c)];
                }
                continue;
            }
            out.coverage[index] = 255;
            const Eigen::Vector3i& corners = mesh.faces[static_cast<std::size_t>(face_id)];
            const Eigen::Vector3d a = R * mesh.vertices[static_cast<std::size_t>(corners[0])];
            const Eigen::Vector3d b = R * mesh.vertices[static_cast<std::size_t>(corners[1])];
            const Eigen::Vector3d c2 = R * mesh.vertices[static_cast<std::size_t>(corners[2])];
            Eigen::Vector3d n = (b - a).cross(c2 - a);
            const double length = n.norm();
            if (length > 0.0) {
                n /= length;
            }
            const Eigen::Vector3d ray = calibration.unproject(Eigen::Vector2d(x + 0.5, y + 0.5));
            if (n.dot(ray) > 0.0) {
                n = -n;
            }
            for (int c = 0; c < 3; ++c) {
                out.image.at(x, y, c) = to_byte((n[c] + 1.0) * 0.5 * 255.0);
            }
        }
    }
    return out;
}

MeshRender render_mesh_preview(const Mesh& mesh, const std::vector<Image>& textures,
                               const Calibration& calibration, const Eigen::Matrix3d& R,
                               const Eigen::Vector3d& t, int max_size,
                               const RenderOptions& options) {
    if (max_size < 1) {
        throw ValueError("render_mesh_preview: max_size must be at least 1");
    }
    check_calibration_values(calibration, "render_mesh_preview");
    const double longer = static_cast<double>(std::max(calibration.width, calibration.height));
    const double scale = std::min(1.0, static_cast<double>(max_size) / longer);
    return render_mesh_image(mesh, textures, scale_calibration(calibration, scale), R, t, options);
}

}  // namespace alphashape
