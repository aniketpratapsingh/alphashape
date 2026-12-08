#include "common/algorithm/texture/uv_stats.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "base/utils/error.hpp"
#include "common/algorithm/texture/page_layout.hpp"

namespace alphashape {
namespace texturing {
namespace {

constexpr double kDegenerateUvArea = 1e-12;

double triangle_area_3d(const Eigen::Vector3d& a, const Eigen::Vector3d& b, const Eigen::Vector3d& c) {
    return 0.5 * (b - a).cross(c - a).norm();
}

}  // namespace

UvStats compute_uv_stats(const Mesh& mesh, int texture_size, int raster_resolution) {
    if (texture_size <= 0 || raster_resolution <= 0) {
        throw ValueError("compute_uv_stats: texture_size and raster_resolution must be positive");
    }
    UvStats stats;
    if (mesh.uv_faces.empty() || mesh.uv_faces.size() != mesh.faces.size()) {
        stats.degenerate_faces = mesh.faces.size();
        return stats;
    }
    const int page_count = mesh_page_count(mesh);
    const bool paged = mesh.uv_page.size() == mesh.faces.size();
    stats.pages.resize(static_cast<std::size_t>(page_count));

    const std::size_t cells = static_cast<std::size_t>(raster_resolution) * static_cast<std::size_t>(raster_resolution);
    const double res = static_cast<double>(raster_resolution);
    const double side = static_cast<double>(texture_size);

    for (int page = 0; page < page_count; ++page) {
        PageUvStats& out = stats.pages[static_cast<std::size_t>(page)];
        std::vector<std::uint8_t> coverage(cells, 0);
        std::vector<double> densities;
        double area_sum = 0.0;

        for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
            const int face_page = paged ? mesh.uv_page[f] : 0;
            if (face_page != page) {
                continue;
            }
            ++out.face_count;
            const Eigen::Vector3i& uvi = mesh.uv_faces[f];
            Eigen::Vector2d p[3];
            bool valid = true;
            for (int k = 0; k < 3; ++k) {
                if (uvi[k] < 0 || static_cast<std::size_t>(uvi[k]) >= mesh.uvs.size()) {
                    valid = false;
                    break;
                }
                p[k] = mesh.uvs[static_cast<std::size_t>(uvi[k])].cast<double>();
            }
            if (!valid) {
                ++stats.degenerate_faces;
                continue;
            }
            const double signed_area =
                0.5 * ((p[1].x() - p[0].x()) * (p[2].y() - p[0].y()) -
                       (p[2].x() - p[0].x()) * (p[1].y() - p[0].y()));
            const double area = std::fabs(signed_area);
            if (area < kDegenerateUvArea) {
                ++stats.degenerate_faces;
                continue;
            }
            area_sum += area;

            const Eigen::Vector3i& fv = mesh.faces[f];
            const double world = triangle_area_3d(mesh.vertices[static_cast<std::size_t>(fv[0])],
                                                  mesh.vertices[static_cast<std::size_t>(fv[1])],
                                                  mesh.vertices[static_cast<std::size_t>(fv[2])]);
            if (world > 0.0) {
                densities.push_back(side * std::sqrt(area / world));
            }

            // Rasterise: cell centres strictly inside the triangle.
            const double min_u = std::min({p[0].x(), p[1].x(), p[2].x()});
            const double max_u = std::max({p[0].x(), p[1].x(), p[2].x()});
            const double min_v = std::min({p[0].y(), p[1].y(), p[2].y()});
            const double max_v = std::max({p[0].y(), p[1].y(), p[2].y()});
            const int x0 = std::max(0, static_cast<int>(std::floor(min_u * res - 0.5)));
            const int x1 = std::min(raster_resolution - 1, static_cast<int>(std::ceil(max_u * res - 0.5)));
            const int y0 = std::max(0, static_cast<int>(std::floor(min_v * res - 0.5)));
            const int y1 = std::min(raster_resolution - 1, static_cast<int>(std::ceil(max_v * res - 0.5)));
            const double inv_d = 1.0 / (2.0 * signed_area);
            constexpr double kInside = 1e-9;
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    const double u = (static_cast<double>(x) + 0.5) / res;
                    const double v = (static_cast<double>(y) + 0.5) / res;
                    const double b1 = ((u - p[0].x()) * (p[2].y() - p[0].y()) -
                                       (p[2].x() - p[0].x()) * (v - p[0].y())) * inv_d;
                    const double b2 = ((p[1].x() - p[0].x()) * (v - p[0].y()) -
                                       (u - p[0].x()) * (p[1].y() - p[0].y())) * inv_d;
                    const double b0 = 1.0 - b1 - b2;
                    if (b0 > kInside && b1 > kInside && b2 > kInside) {
                        std::uint8_t& c = coverage[static_cast<std::size_t>(y) * static_cast<std::size_t>(raster_resolution) +
                                                   static_cast<std::size_t>(x)];
                        if (c < 2) {
                            ++c;
                        }
                    }
                }
            }
        }

        out.fill_ratio = area_sum;
        std::size_t covered = 0;
        std::size_t doubled = 0;
        for (std::uint8_t c : coverage) {
            covered += c > 0 ? 1U : 0U;
            doubled += c > 1 ? 1U : 0U;
        }
        out.has_overlap = doubled > 0;
        out.overlap_ratio = covered > 0 ? static_cast<double>(doubled) / static_cast<double>(covered) : 0.0;
        if (!densities.empty()) {
            std::sort(densities.begin(), densities.end());
            out.density_min = densities.front();
            out.density_max = densities.back();
            out.density_median = densities[densities.size() / 2];
        }
    }
    return stats;
}

}  // namespace texturing
}  // namespace alphashape
