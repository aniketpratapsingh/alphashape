#pragma once

// UV layout statistics, the data behind the UV view: per page the fill ratio,
// whether charts overlap, and the texel density spread, plus a count of
// degenerate UV triangles.

#include <cstddef>
#include <vector>

#include "model/mesh/mesh.hpp"

namespace alphashape {
namespace texturing {

struct PageUvStats {
    /// Faces addressing this page.
    std::size_t face_count = 0;
    /// Summed UV triangle area as a fraction of the page: what the atlas packer
    /// reports as its fill ratio.
    double fill_ratio = 0.0;
    /// Fraction of the covered raster cells that more than one face covers.
    double overlap_ratio = 0.0;
    /// True when at least one raster cell is covered by two faces' interiors.
    bool has_overlap = false;
    /// Texel density in texels per world unit, over the page's non-degenerate faces.
    double density_min = 0.0;
    double density_median = 0.0;
    double density_max = 0.0;
};

struct UvStats {
    std::vector<PageUvStats> pages;
    /// Faces whose UV triangle has (almost) no area, or that have no UVs at all.
    std::size_t degenerate_faces = 0;
};

/// Statistics of `mesh`'s UV layout. `texture_size` is the page side in texels
/// used for the density figures. Overlap is found by rasterising every face
/// into a `raster_resolution` square grid per page and counting cells whose
/// centre lies strictly inside two faces; thin overlaps below the grid's
/// resolution can be missed. A mesh without uv_faces yields no pages and counts
/// every face as degenerate.
UvStats compute_uv_stats(const Mesh& mesh, int texture_size, int raster_resolution = 1024);

}  // namespace texturing
}  // namespace alphashape
