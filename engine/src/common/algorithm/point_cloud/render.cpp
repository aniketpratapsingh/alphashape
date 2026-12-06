#include "common/algorithm/point_cloud/render.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#include "base/algorithm/kdtree.hpp"
#include "base/utils/error.hpp"

namespace alphashape::cloud {
namespace {

constexpr double kNearZ = 1e-6;
constexpr std::size_t kSpacingSample = 4096;

std::uint8_t to_byte(double value) {
    return static_cast<std::uint8_t>(std::clamp(std::lround(value), 0L, 255L));
}

std::size_t pixel_index(int x, int y, int width) {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
           static_cast<std::size_t>(x);
}

}  // namespace

double estimate_point_spacing(const PointCloud& cloud) {
    const std::size_t total = cloud.points.size();
    if (total < 2) {
        return 0.0;
    }
    const std::size_t take = std::min(total, kSpacingSample);
    std::vector<Eigen::Vector3d> sample;
    sample.reserve(take);
    for (std::size_t i = 0; i < take; ++i) {
        sample.push_back(cloud.points[i * total / take]);
    }
    const KdTree tree = KdTree::build(sample);
    std::vector<double> nearest;
    nearest.reserve(take);
    std::vector<std::size_t> idx;
    std::vector<double> d2;
    for (const Eigen::Vector3d& q : sample) {
        tree.knn(q, 2, &idx, &d2);
        if (d2.size() == 2) {
            nearest.push_back(std::sqrt(d2[1]));
        }
    }
    if (nearest.empty()) {
        return 0.0;
    }
    const std::size_t mid = nearest.size() / 2;
    std::nth_element(nearest.begin(), nearest.begin() + static_cast<std::ptrdiff_t>(mid),
                     nearest.end());
    // A subsample of a surface is sparser than the cloud by sqrt(total / take).
    const double scale = std::sqrt(static_cast<double>(take) / static_cast<double>(total));
    return nearest[mid] * scale;
}

DepthBuffer render_depth(const PointCloud& cloud, const Calibration& calibration,
                         const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                         const RenderOptions& options) {
    check_calibration_values(calibration, "cloud::render_depth");
    validate_attributes(cloud);
    DepthBuffer out;
    out.width = calibration.width;
    out.height = calibration.height;
    const std::size_t pixels =
        static_cast<std::size_t>(out.width) * static_cast<std::size_t>(out.height);
    out.depth.assign(pixels, std::numeric_limits<float>::infinity());
    out.face.assign(pixels, -1);

    const bool automatic = options.splat_radius < 0;
    double spacing = options.point_spacing;
    if (automatic && !(spacing > 0.0)) {
        spacing = estimate_point_spacing(cloud);
    }
    const int cap = std::max(0, options.max_splat_radius);

    for (std::size_t i = 0; i < cloud.points.size(); ++i) {
        const Eigen::Vector3d pc = R * cloud.points[i] + t;
        if (calibration.type == CameraType::Frame && !(pc.z() > kNearZ)) {
            continue;
        }
        Eigen::Vector2d pix;
        if (!calibration.try_project(pc, &pix) || !std::isfinite(pix.x()) ||
            !std::isfinite(pix.y())) {
            continue;
        }
        const double distance = pc.norm();
        if (!(distance > kNearZ)) {
            continue;
        }
        int radius = options.splat_radius;
        if (automatic) {
            const double projected = calibration.f * spacing / distance;
            radius = static_cast<int>(
                std::min(std::ceil(0.5 * projected), static_cast<double>(cap)));
            radius = std::max(radius, 0);
        }
        const double fu = std::floor(pix.x());
        const double fv = std::floor(pix.y());
        if (fu < -radius - 1.0 || fv < -radius - 1.0 || fu > out.width + radius ||
            fv > out.height + radius) {
            continue;
        }
        const int cx = static_cast<int>(fu);
        const int cy = static_cast<int>(fv);
        const float d = static_cast<float>(distance);
        for (int y = std::max(cy - radius, 0); y <= std::min(cy + radius, out.height - 1); ++y) {
            for (int x = std::max(cx - radius, 0); x <= std::min(cx + radius, out.width - 1);
                 ++x) {
                const std::size_t k = pixel_index(x, y, out.width);
                if (d < out.depth[k]) {
                    out.depth[k] = d;
                    out.face[k] = static_cast<std::int32_t>(i);
                }
            }
        }
    }
    return out;
}

MeshRender render_image(const PointCloud& cloud, const Calibration& calibration,
                        const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                        const RenderOptions& options) {
    const DepthBuffer zbuffer = render_depth(cloud, calibration, R, t, options);
    MeshRender out;
    out.image = Image(zbuffer.width, zbuffer.height, 3);
    out.coverage.assign(zbuffer.face.size(), 0);

    const bool coloured = options.use_colours && cloud.colours.size() == cloud.points.size() * 3;
    float near_depth = std::numeric_limits<float>::infinity();
    float far_depth = 0.0F;
    if (!coloured) {
        for (std::size_t k = 0; k < zbuffer.face.size(); ++k) {
            if (zbuffer.face[k] >= 0) {
                near_depth = std::min(near_depth, zbuffer.depth[k]);
                far_depth = std::max(far_depth, zbuffer.depth[k]);
            }
        }
    }
    for (int y = 0; y < zbuffer.height; ++y) {
        for (int x = 0; x < zbuffer.width; ++x) {
            const std::size_t k = pixel_index(x, y, zbuffer.width);
            const std::int32_t id = zbuffer.face[k];
            if (id < 0) {
                for (int c = 0; c < 3; ++c) {
                    out.image.at(x, y, c) = options.background[static_cast<std::size_t>(c)];
                }
                continue;
            }
            out.coverage[k] = 255;
            if (coloured) {
                const std::size_t base = static_cast<std::size_t>(id) * 3;
                for (int c = 0; c < 3; ++c) {
                    out.image.at(x, y, c) = cloud.colours[base + static_cast<std::size_t>(c)];
                }
            } else {
                const double span = static_cast<double>(far_depth - near_depth);
                const double u =
                    span > 0.0 ? static_cast<double>(zbuffer.depth[k] - near_depth) / span : 0.0;
                const std::uint8_t grey = to_byte(240.0 - 200.0 * u);
                for (int c = 0; c < 3; ++c) {
                    out.image.at(x, y, c) = grey;
                }
            }
        }
    }
    return out;
}

std::vector<std::uint8_t> render_mask(const PointCloud& cloud, const Calibration& calibration,
                                      const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                                      const RenderOptions& options) {
    const DepthBuffer zbuffer = render_depth(cloud, calibration, R, t, options);
    std::vector<std::uint8_t> mask(zbuffer.face.size(), 0);
    for (std::size_t k = 0; k < mask.size(); ++k) {
        mask[k] = zbuffer.face[k] >= 0 ? 1 : 0;
    }
    return mask;
}

MeshRender render_normal_map(const PointCloud& cloud, const Calibration& calibration,
                             const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                             const RenderOptions& options) {
    if (cloud.points.empty() || cloud.normals.size() != cloud.points.size()) {
        throw ValueError("cloud::render_normal_map: the cloud has no normals");
    }
    const DepthBuffer zbuffer = render_depth(cloud, calibration, R, t, options);
    MeshRender out;
    out.image = Image(zbuffer.width, zbuffer.height, 3);
    out.coverage.assign(zbuffer.face.size(), 0);
    for (int y = 0; y < zbuffer.height; ++y) {
        for (int x = 0; x < zbuffer.width; ++x) {
            const std::size_t k = pixel_index(x, y, zbuffer.width);
            const std::int32_t id = zbuffer.face[k];
            if (id < 0) {
                for (int c = 0; c < 3; ++c) {
                    out.image.at(x, y, c) = options.background[static_cast<std::size_t>(c)];
                }
                continue;
            }
            out.coverage[k] = 255;
            Eigen::Vector3d n = R * cloud.normals[static_cast<std::size_t>(id)].cast<double>();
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

MeshRender render_preview(const PointCloud& cloud, const Calibration& calibration,
                          const Eigen::Matrix3d& R, const Eigen::Vector3d& t, int max_size,
                          const RenderOptions& options) {
    if (max_size < 1) {
        throw ValueError("cloud::render_preview: max_size must be at least 1");
    }
    check_calibration_values(calibration, "cloud::render_preview");
    const double longer = static_cast<double>(std::max(calibration.width, calibration.height));
    const double scale = std::min(1.0, static_cast<double>(max_size) / longer);
    return render_image(cloud, scale_calibration(calibration, scale), R, t, options);
}

}  // namespace alphashape::cloud
