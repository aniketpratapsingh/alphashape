#pragma once

// Multi-page texture atlases.
//
// A mesh whose charts are spread over several texture pages. assign_pages()
// decides which page each chart goes to; pack_atlas_pages() then runs the
// ordinary single-page packer once per page and merges the results into one
// uv pool plus Mesh::uv_page.
//
// Pages are balanced by chart area (largest chart first, each into the
// currently emptiest page), so every page ends up about equally full and the
// per-page texel density stays similar. Pages that would receive no chart are
// dropped: the effective page count is min(requested, non-empty charts).
//
// UDIM naming follows the common convention: tile = 1001 + u + 10 * v, with
// pages numbered along u first, so page p lives in tile 1001 + p for p < 10 and
// wraps to the next row of tiles after that.

#include <string>
#include <vector>

#include "model/mesh/atlas_pack.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/uv_charts.hpp"

namespace alphashape::texturing {

/// Largest page count BuildUV accepts.
constexpr int kMaxTexturePages = 100;

/// Which page every chart (and so every face) is assigned to.
struct PageLayout {
    /// Per face: page index.
    std::vector<int> face_page;
    /// Number of pages actually used (0 only when there are no charts).
    int page_count = 0;
    /// Per chart: page index; -1 for an empty chart.
    std::vector<int> chart_page;
};

/// Assign charts to at most `page_count` pages, balancing the summed chart
/// area (world units) per page. `face_count` sizes PageLayout::face_page; a face
/// that no chart names keeps page 0. Deterministic.
PageLayout assign_pages(const std::vector<Chart>& charts, int page_count, int face_count);

/// Pack `charts` onto up to `page_count` pages. Writes mesh.uvs, mesh.uv_faces
/// and, when more than one page ends up used, mesh.uv_page (otherwise uv_page
/// is cleared). The returned result carries the smallest texel density over the
/// pages and the mean fill ratio. Throws ValueError for page_count outside
/// [1, kMaxTexturePages] or an inconsistent chart partition.
PackResult pack_atlas_pages(Mesh& mesh, const std::vector<Chart>& charts,
                            const PackOptions& options, int page_count);

/// Number of pages a mesh addresses: max(uv_page) + 1, or 1 when uv_page is
/// empty.
int mesh_page_count(const Mesh& mesh);

// -- multispectral band groups ----------------------------------------------
//
// A multispectral model carries one page group per band. The groups are laid
// out band-major: page id = band * page_count + page, so band 0 owns the first
// `page_count` ids, band 1 the next, and so on. Every band reuses the same UV
// layout and the same per-face view selection, so a band's page p covers
// exactly the faces page p covers in every other band.

/// Largest band count a multispectral texture accepts.
constexpr int kMaxTextureBands = 8;

/// Total pages of a multispectral layout: band_count * page_count.
int multispectral_page_total(int band_count, int page_count);

/// Page id of (band, page) in a multispectral layout.
int multispectral_page_id(int band, int page, int page_count);

/// The (band, page) a multispectral page id addresses.
struct BandPage {
    int band = 0;
    int page = 0;
};
BandPage multispectral_page_split(int page_id, int page_count);

/// UDIM tile number of a page (1001 for page 0).
int udim_tile(int page);

/// "<stem>.<tile>.<extension>", e.g. udim_name("model", 2, "png") ==
/// "model.1003.png". `extension` has no leading dot.
std::string udim_name(const std::string& stem, int page, const std::string& extension);

}  // namespace alphashape::texturing
