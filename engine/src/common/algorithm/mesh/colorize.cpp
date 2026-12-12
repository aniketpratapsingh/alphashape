#include "common/algorithm/mesh/colorize.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>

#include <Eigen/Geometry>

#include "base/algorithm/kdtree.hpp"
#include "base/utils/error.hpp"
#include "model/mesh/mesh_ops.hpp"
#include "model/mesh/render_depth.hpp"

namespace alphashape::colorize {
namespace {

constexpr int kMaxViews = 16;

std::uint8_t to_byte(double value) {
    return static_cast<std::uint8_t>(std::clamp(std::lround(value), 0L, 255L));
}

VertexColours make_result(const Mesh& mesh) {
    VertexColours result;
    result.colours.assign(mesh.vertices.size() * 3, 0);
    result.reached.assign(mesh.vertices.size(), 0);
    return result;
}

std::size_t count_reached(const std::vector<std::uint8_t>& reached) {
    return static_cast<std::size_t>(std::count_if(reached.begin(), reached.end(),
                                                  [](std::uint8_t r) { return r != 0; }));
}

/// RGB of `image` at the continuous pixel position (x, y), where the centre of
/// pixel (0, 0) is (0.5, 0.5); bilinear, edges clamped. One channel reads as grey.
void sample_rgb(const Image& image, double x, double y, double out[3]) {
    const double fx = x - 0.5;
    const double fy = y - 0.5;
    const int x0 = static_cast<int>(std::floor(fx));
    const int y0 = static_cast<int>(std::floor(fy));
    const double tx = fx - x0;
    const double ty = fy - y0;
    const int w = image.width();
    const int h = image.height();
    const int channels = image.channels();
    out[0] = out[1] = out[2] = 0.0;
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            const int xi = std::clamp(x0 + dx, 0, w - 1);
            const int yi = std::clamp(y0 + dy, 0, h - 1);
            const double weight = (dx != 0 ? tx : 1.0 - tx) * (dy != 0 ? ty : 1.0 - ty);
            for (int c = 0; c < 3; ++c) {
                const int channel = channels >= 3 ? c : 0;
                out[c] += weight * static_cast<double>(image.at(xi, yi, channel));
            }
        }
    }
}

struct Candidate {
    float score = 0.0F;
    float rgb[3] = {0.0F, 0.0F, 0.0F};
};

Eigen::Vector3d to_double(const Eigen::Vector3f& v) {
    return v.cast<double>();
}

}  // namespace

VertexColours colorize_from_images(const Mesh& mesh, const std::vector<ImageSource>& sources,
                                   int max_views) {
    if (max_views < 1 || max_views > kMaxViews) {
        throw ValueError("colorize: max_views must be within 1.." + std::to_string(kMaxViews));
    }
    VertexColours result = make_result(mesh);
    const std::size_t vertex_count = mesh.vertices.size();
    if (vertex_count == 0 || mesh.faces.empty() || sources.empty()) {
        return result;
    }
    const std::vector<Eigen::Vector3f> normals = vertex_normals(mesh);

    const auto slots = static_cast<std::size_t>(max_views);
    std::vector<Candidate> candidates(vertex_count * slots);
    std::vector<std::uint8_t> counts(vertex_count, 0);
    const auto vertex_total = static_cast<std::ptrdiff_t>(vertex_count);

    for (const ImageSource& source : sources) {
        Image loaded;
        const Image* image_ptr = source.image;
        if (image_ptr == nullptr && source.load) {
            loaded = source.load();
            image_ptr = &loaded;
        }
        if (image_ptr == nullptr || image_ptr->empty()) {
            throw ValueError("colorize: camera " + std::to_string(source.camera_id) +
                             " has no image");
        }
        const Calibration& cal = source.calibration;
        const int w = cal.width;
        const int h = cal.height;
        if (w <= 0 || h <= 0) {
            throw ValueError("colorize: camera " + std::to_string(source.camera_id) +
                             " has an invalid calibration");
        }
        const double reduce =
            std::min(1.0, static_cast<double>(kDepthMaxSide) / static_cast<double>(std::max(w, h)));
        const int dw = std::max(1, static_cast<int>(std::lround(w * reduce)));
        const int dh = std::max(1, static_cast<int>(std::lround(h * reduce)));
        const GeoRaster<float> depth = render_depth(mesh, cal, source.R, source.t, dw, dh);
        const double sx = static_cast<double>(dw) / static_cast<double>(w);
        const double sy = static_cast<double>(dh) / static_cast<double>(h);
        const double focal_depth_px = cal.f * sx;
        const Eigen::Vector3d centre = -source.R.transpose() * source.t;
        const Image& image = *image_ptr;
        const double ix_scale = static_cast<double>(image.width()) / static_cast<double>(w);
        const double iy_scale = static_cast<double>(image.height()) / static_cast<double>(h);

#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (std::ptrdiff_t i = 0; i < vertex_total; ++i) {
            const auto k = static_cast<std::size_t>(i);
            const Eigen::Vector3d cam = source.R * mesh.vertices[k] + source.t;
            if (!(cam.z() > 1e-9)) {
                continue;
            }
            Eigen::Vector2d pixel;
            if (!cal.try_project(cam, &pixel)) {
                continue;
            }
            if (pixel.x() < 0.0 || pixel.y() < 0.0 || pixel.x() >= w || pixel.y() >= h) {
                continue;
            }
            const Eigen::Vector3d to_camera = (centre - mesh.vertices[k]).normalized();
            const double facing = to_double(normals[k]).dot(to_camera);
            if (!(facing > kMinFacing)) {
                continue;
            }
            if (source.mask != nullptr && source.mask->is_valid()) {
                const Mask& mask = *source.mask;
                const int mx = static_cast<int>(pixel.x() * mask.width / w);
                const int my = static_cast<int>(pixel.y() * mask.height / h);
                if (!mask.uses_pixel(mx, my)) {
                    continue;
                }
            }

            // Occlusion: the nearest surface around the pixel must not be clearly
            // in front of the vertex. The allowance grows with the surface slope
            // because depth changes across a pixel by footprint * tan(incidence).
            const int dxi = static_cast<int>(std::floor(pixel.x() * sx));
            const int dyi = static_cast<int>(std::floor(pixel.y() * sy));
            double nearest = 0.0;
            for (int oy = -1; oy <= 1; ++oy) {
                for (int ox = -1; ox <= 1; ++ox) {
                    const int px = dxi + ox;
                    const int py = dyi + oy;
                    if (px < 0 || py < 0 || px >= dw || py >= dh) {
                        continue;
                    }
                    const double d = static_cast<double>(depth.at(px, py));
                    if (d > 0.0 && (nearest == 0.0 || d < nearest)) {
                        nearest = d;
                    }
                }
            }
            if (nearest == 0.0) {
                continue;  // no rendered face here: no evidence the vertex is visible
            }
            const double tan_incidence = std::sqrt(std::max(0.0, 1.0 - facing * facing)) / facing;
            const double tolerance = cam.z() * (0.01 + 2.5 * tan_incidence / focal_depth_px);
            if (nearest < cam.z() - tolerance) {
                continue;
            }

            const auto score = static_cast<float>(facing * cal.f / cam.z());
            Candidate* mine = &candidates[k * slots];
            std::uint8_t& count = counts[k];
            std::size_t target = 0;
            if (count < slots) {
                target = count;
                ++count;
            } else {
                for (std::size_t s = 1; s < slots; ++s) {
                    if (mine[s].score < mine[target].score) {
                        target = s;
                    }
                }
                if (!(score > mine[target].score)) {
                    continue;
                }
            }
            double rgb[3];
            sample_rgb(image, pixel.x() * ix_scale, pixel.y() * iy_scale, rgb);
            mine[target].score = score;
            for (int c = 0; c < 3; ++c) {
                mine[target].rgb[c] = static_cast<float>(rgb[c]);
            }
        }
    }

    for (std::size_t k = 0; k < vertex_count; ++k) {
        if (counts[k] == 0) {
            continue;
        }
        double total = 0.0;
        double sum[3] = {0.0, 0.0, 0.0};
        for (std::size_t s = 0; s < counts[k]; ++s) {
            const Candidate& cand = candidates[k * slots + s];
            const auto weight = static_cast<double>(cand.score);
            total += weight;
            for (int c = 0; c < 3; ++c) {
                sum[c] += weight * static_cast<double>(cand.rgb[c]);
            }
        }
        if (!(total > 0.0)) {
            continue;
        }
        for (std::size_t c = 0; c < 3; ++c) {
            result.colours[k * 3 + c] = to_byte(sum[c] / total);
        }
        result.reached[k] = 1;
    }
    result.reached_count = count_reached(result.reached);
    return result;
}

VertexColours colorize_from_point_cloud(const Mesh& mesh, const PointCloud& cloud) {
    if (cloud.points.empty() || cloud.colours.size() != cloud.points.size() * 3) {
        throw ValueError("colorize: the point cloud has no colours to copy");
    }
    VertexColours result = make_result(mesh);
    if (mesh.vertices.empty() || mesh.faces.empty()) {
        return result;
    }

    double edge_sum = 0.0;
    std::size_t edge_n = 0;
    for (const Eigen::Vector3i& face : mesh.faces) {
        for (int e = 0; e < 3; ++e) {
            const auto a = static_cast<std::size_t>(face[e]);
            const auto b = static_cast<std::size_t>(face[(e + 1) % 3]);
            if (a < mesh.vertices.size() && b < mesh.vertices.size()) {
                edge_sum += (mesh.vertices[a] - mesh.vertices[b]).norm();
                ++edge_n;
            }
        }
    }
    if (edge_n == 0) {
        return result;
    }
    const double radius = kCloudRadiusEdges * edge_sum / static_cast<double>(edge_n);
    const double r2 = radius * radius;
    const double eps = 0.01 * r2;

    const KdTree tree = KdTree::build(cloud.points);
    const auto vertex_total = static_cast<std::ptrdiff_t>(mesh.vertices.size());
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t i = 0; i < vertex_total; ++i) {
        const auto k = static_cast<std::size_t>(i);
        std::vector<std::size_t> idx;
        std::vector<double> d2;
        tree.knn(mesh.vertices[k], kCloudNeighbours, &idx, &d2);
        double total = 0.0;
        double sum[3] = {0.0, 0.0, 0.0};
        for (std::size_t n = 0; n < idx.size(); ++n) {
            if (d2[n] > r2) {
                continue;
            }
            const double weight = 1.0 / (d2[n] + eps);
            total += weight;
            for (std::size_t c = 0; c < 3; ++c) {
                sum[c] += weight * static_cast<double>(cloud.colours[idx[n] * 3 + c]);
            }
        }
        if (total > 0.0) {
            for (std::size_t c = 0; c < 3; ++c) {
                result.colours[k * 3 + c] = to_byte(sum[c] / total);
            }
            result.reached[k] = 1;
        }
    }
    result.reached_count = count_reached(result.reached);
    return result;
}

VertexColours colorize_from_orthomosaic(const Mesh& mesh, const Orthomosaic& ortho,
                                        const elevation::SurfaceFrame& frame) {
    if (ortho.empty()) {
        throw ValueError("colorize: the orthomosaic is empty");
    }
    const GeoRaster<std::uint8_t>& raster = ortho.full_raster();
    const int channels = raster.channels;
    if (channels != 1 && channels != 3 && channels != 4) {
        throw ValueError("colorize: the orthomosaic must have 1, 3 or 4 channels");
    }
    VertexColours result = make_result(mesh);
    if (mesh.vertices.empty() || mesh.faces.empty()) {
        return result;
    }
    const std::vector<Eigen::Vector3f> normals = vertex_normals(mesh);

    // The CRS's up direction, expressed in chunk-local coordinates at the mesh
    // centre (the local z axis for an unreferenced chunk).
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
    for (const Eigen::Vector3d& v : mesh.vertices) {
        centre += v;
    }
    centre /= static_cast<double>(mesh.vertices.size());
    const Eigen::Vector3d plane_centre = frame.to_plane(centre);
    const Eigen::Vector3d up =
        (frame.to_local(plane_centre + Eigen::Vector3d(0.0, 0.0, 1.0)) - centre).normalized();

    const auto valid = [&](int x, int y) { return channels != 4 || raster.at(x, y, 3) > 0; };
    const int colour_stride = channels == 1 ? 0 : 1;

    const auto vertex_total = static_cast<std::ptrdiff_t>(mesh.vertices.size());
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t i = 0; i < vertex_total; ++i) {
        const auto k = static_cast<std::size_t>(i);
        if (!(to_double(normals[k]).dot(up) > 0.0)) {
            continue;  // the ortho looks down: it cannot see a surface facing away
        }
        const Eigen::Vector3d plane = frame.to_plane(mesh.vertices[k]);
        const Eigen::Vector2d pixel = raster.grid.to_pixel(plane.x(), plane.y());
        if (!std::isfinite(pixel.x()) || !std::isfinite(pixel.y())) {
            continue;
        }
        const int cx = static_cast<int>(std::floor(pixel.x()));
        const int cy = static_cast<int>(std::floor(pixel.y()));
        if (!raster.grid.contains_pixel(cx, cy) || !valid(cx, cy)) {
            continue;
        }
        const double fx = pixel.x() - 0.5;
        const double fy = pixel.y() - 0.5;
        const int x0 = static_cast<int>(std::floor(fx));
        const int y0 = static_cast<int>(std::floor(fy));
        double total = 0.0;
        double sum[3] = {0.0, 0.0, 0.0};
        for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
                const int x = x0 + dx;
                const int y = y0 + dy;
                if (!raster.grid.contains_pixel(x, y) || !valid(x, y)) {
                    continue;
                }
                const double weight = ((dx != 0) ? (fx - x0) : 1.0 - (fx - x0)) *
                                      ((dy != 0) ? (fy - y0) : 1.0 - (fy - y0));
                total += weight;
                for (int c = 0; c < 3; ++c) {
                    sum[c] += weight * static_cast<double>(raster.at(x, y, c * colour_stride));
                }
            }
        }
        if (!(total > 1e-9)) {
            // Exactly on the corner of the sampling cell: take the containing pixel.
            total = 1.0;
            for (int c = 0; c < 3; ++c) {
                sum[c] = static_cast<double>(raster.at(cx, cy, c * colour_stride));
            }
        }
        for (std::size_t c = 0; c < 3; ++c) {
            result.colours[k * 3 + c] = to_byte(sum[c] / total);
        }
        result.reached[k] = 1;
    }
    result.reached_count = count_reached(result.reached);
    return result;
}

void apply_vertex_colours(Mesh& mesh, const VertexColours& result, bool keep_colors) {
    const std::size_t n = mesh.vertices.size();
    if (result.colours.size() != n * 3 || result.reached.size() != n) {
        throw ValueError("colorize: the colours do not match the mesh's vertices");
    }
    std::vector<std::uint8_t> out;
    if (keep_colors && mesh.colours.size() == n * 3) {
        out = mesh.colours;
    } else {
        out.assign(n * 3, 128);
    }
    for (std::size_t k = 0; k < n; ++k) {
        if (result.reached[k] != 0) {
            std::copy_n(result.colours.begin() + static_cast<std::ptrdiff_t>(k * 3), 3,
                        out.begin() + static_cast<std::ptrdiff_t>(k * 3));
        }
    }
    mesh.colours = std::move(out);
}

}  // namespace alphashape::colorize
