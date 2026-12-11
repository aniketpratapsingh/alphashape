#include "common/algorithm/texture/page_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include <Eigen/Core>

#include "base/utils/error.hpp"

namespace alphashape::texturing {
namespace {

/// Summed absolute triangle area of a chart's flattened corners, world units.
double chart_area(const Chart& chart) {
    double area = 0.0;
    for (std::size_t k = 0; k + 2 < chart.corner_uv.size(); k += 3) {
        const Eigen::Vector2d d1 = chart.corner_uv[k + 1] - chart.corner_uv[k];
        const Eigen::Vector2d d2 = chart.corner_uv[k + 2] - chart.corner_uv[k];
        area += 0.5 * std::abs(d1.x() * d2.y() - d1.y() * d2.x());
    }
    return area;
}

}  // namespace

PageLayout assign_pages(const std::vector<Chart>& charts, int page_count, int face_count) {
    if (page_count < 1 || page_count > kMaxTexturePages) {
        throw ValueError("assign_pages: page_count must be between 1 and " +
                         std::to_string(kMaxTexturePages));
    }
    PageLayout layout;
    layout.face_page.assign(static_cast<std::size_t>(std::max(face_count, 0)), 0);
    layout.chart_page.assign(charts.size(), -1);

    std::vector<std::size_t> order;
    std::vector<double> area(charts.size(), 0.0);
    for (std::size_t i = 0; i < charts.size(); ++i) {
        if (charts[i].faces.empty()) continue;
        area[i] = chart_area(charts[i]);
        order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&area](std::size_t a, std::size_t b) {
        if (area[a] != area[b]) return area[a] > area[b];
        return a < b;
    });

    const std::size_t pages =
        std::min<std::size_t>(static_cast<std::size_t>(page_count), order.size());
    std::vector<double> load(pages, 0.0);
    for (const std::size_t ci : order) {
        std::size_t best = 0;
        for (std::size_t p = 1; p < pages; ++p) {
            if (load[p] < load[best]) best = p;  // ties keep the lower page
        }
        load[best] += area[ci];
        layout.chart_page[ci] = static_cast<int>(best);
        for (const int f : charts[ci].faces) {
            if (f >= 0 && static_cast<std::size_t>(f) < layout.face_page.size()) {
                layout.face_page[static_cast<std::size_t>(f)] = static_cast<int>(best);
            }
        }
    }
    layout.page_count = static_cast<int>(pages);
    return layout;
}

PackResult pack_atlas_pages(Mesh& mesh, const std::vector<Chart>& charts,
                            const PackOptions& options, int page_count) {
    if (page_count < 1 || page_count > kMaxTexturePages) {
        throw ValueError("pack_atlas_pages: page_count must be between 1 and " +
                         std::to_string(kMaxTexturePages));
    }
    const int face_count = static_cast<int>(mesh.faces.size());

    // Every face must belong to exactly one chart, as the single-page packer
    // requires; checking here keeps the per-page sub-meshes well formed.
    std::vector<int> owner(mesh.faces.size(), -1);
    for (std::size_t ci = 0; ci < charts.size(); ++ci) {
        if (charts[ci].corner_uv.size() != 3 * charts[ci].faces.size()) {
            throw ValueError("pack_atlas_pages: chart " + std::to_string(ci) +
                             " has a corner coordinate count that does not match its faces");
        }
        for (const int f : charts[ci].faces) {
            if (f < 0 || f >= face_count) {
                throw ValueError("pack_atlas_pages: chart " + std::to_string(ci) +
                                 " references a face that is out of range");
            }
            if (owner[static_cast<std::size_t>(f)] >= 0) {
                throw ValueError("pack_atlas_pages: face " + std::to_string(f) +
                                 " appears in more than one chart");
            }
            owner[static_cast<std::size_t>(f)] = static_cast<int>(ci);
        }
    }
    for (int f = 0; f < face_count; ++f) {
        if (owner[static_cast<std::size_t>(f)] < 0) {
            throw ValueError("pack_atlas_pages: face " + std::to_string(f) +
                             " is not in any chart");
        }
    }

    const PageLayout layout = assign_pages(charts, page_count, face_count);
    if (layout.page_count <= 1) {
        mesh.uv_page.clear();
        return pack_atlas(mesh, charts, options);
    }

    std::vector<Eigen::Vector2f> pool;
    std::vector<Eigen::Vector3i> uv_faces(mesh.faces.size(), Eigen::Vector3i::Zero());
    std::vector<std::int32_t> uv_page(mesh.faces.size(), 0);
    double fill_sum = 0.0;
    double min_density = 0.0;
    bool have_density = false;

    for (int page = 0; page < layout.page_count; ++page) {
        // The page's own sub-mesh: the shared vertex array and just the faces of
        // the charts on this page, renumbered in chart order.
        Mesh sub;
        sub.vertices = mesh.vertices;
        std::vector<Chart> sub_charts;
        std::vector<int> original_face;
        for (std::size_t ci = 0; ci < charts.size(); ++ci) {
            if (layout.chart_page[ci] != page) continue;
            Chart chart;
            chart.corner_uv = charts[ci].corner_uv;
            for (const int f : charts[ci].faces) {
                chart.faces.push_back(static_cast<int>(sub.faces.size()));
                sub.faces.push_back(mesh.faces[static_cast<std::size_t>(f)]);
                original_face.push_back(f);
            }
            sub_charts.push_back(std::move(chart));
        }
        const PackResult result = pack_atlas(sub, sub_charts, options);
        fill_sum += result.fill_ratio;
        if (!have_density || result.texels_per_unit < min_density) {
            min_density = result.texels_per_unit;
            have_density = true;
        }
        const int offset = static_cast<int>(pool.size());
        pool.insert(pool.end(), sub.uvs.begin(), sub.uvs.end());
        for (std::size_t i = 0; i < original_face.size(); ++i) {
            const std::size_t f = static_cast<std::size_t>(original_face[i]);
            uv_faces[f] = sub.uv_faces[i] + Eigen::Vector3i::Constant(offset);
            uv_page[f] = static_cast<std::int32_t>(page);
        }
    }

    mesh.uvs = std::move(pool);
    mesh.uv_faces = std::move(uv_faces);
    mesh.uv_page = std::move(uv_page);
    PackResult total;
    total.texels_per_unit = min_density;
    total.fill_ratio = fill_sum / static_cast<double>(layout.page_count);
    return total;
}

int mesh_page_count(const Mesh& mesh) {
    if (mesh.uv_page.empty()) return 1;
    return static_cast<int>(*std::max_element(mesh.uv_page.begin(), mesh.uv_page.end())) + 1;
}

int udim_tile(int page) { return 1001 + (page % 10) + 10 * (page / 10); }

std::string udim_name(const std::string& stem, int page, const std::string& extension) {
    return stem + "." + std::to_string(udim_tile(page)) + "." + extension;
}

int multispectral_page_total(int band_count, int page_count) {
    if (band_count < 1 || band_count > kMaxTextureBands) {
        throw ValueError("multispectral_page_total: band_count must be between 1 and " +
                         std::to_string(kMaxTextureBands));
    }
    if (page_count < 1 || page_count > kMaxTexturePages) {
        throw ValueError("multispectral_page_total: page_count must be between 1 and " +
                         std::to_string(kMaxTexturePages));
    }
    return band_count * page_count;
}

int multispectral_page_id(int band, int page, int page_count) {
    if (page_count < 1 || page_count > kMaxTexturePages) {
        throw ValueError("multispectral_page_id: page_count must be between 1 and " +
                         std::to_string(kMaxTexturePages));
    }
    if (band < 0 || band >= kMaxTextureBands) {
        throw ValueError("multispectral_page_id: band must be between 0 and " +
                         std::to_string(kMaxTextureBands - 1));
    }
    if (page < 0 || page >= page_count) {
        throw ValueError("multispectral_page_id: page must be between 0 and " +
                         std::to_string(page_count - 1));
    }
    return band * page_count + page;
}

BandPage multispectral_page_split(int page_id, int page_count) {
    if (page_count < 1 || page_count > kMaxTexturePages) {
        throw ValueError("multispectral_page_split: page_count must be between 1 and " +
                         std::to_string(kMaxTexturePages));
    }
    if (page_id < 0 || page_id >= multispectral_page_total(kMaxTextureBands, page_count)) {
        throw ValueError("multispectral_page_split: page id " + std::to_string(page_id) +
                         " is out of range");
    }
    BandPage out;
    out.band = page_id / page_count;
    out.page = page_id % page_count;
    return out;
}

}  // namespace alphashape::texturing
