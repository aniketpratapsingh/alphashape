#include "common/algorithm/mesh/height_field.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/elevation/dem_builder.hpp"
#include "common/algorithm/elevation/surface_frame.hpp"

namespace alphashape::meshing {
namespace {

/// Largest grid an AUTOMATIC cell size may produce. Per cell the pipeline holds
/// the raster, the spread flag, a vertex index, a vertex with its normal and
/// colour and two triangles, roughly 100 bytes, so this is about 400 MB. A
/// larger block gets a coarser automatic cell; an explicit resolution is kept.
constexpr std::size_t kMaxAutoGridCells = 4'000'000;

/// More than this fraction of the occupied cells flagged as wide means the
/// source is mostly vertical or overhanging, which no height field can hold.
constexpr double kMaxFlaggedFraction = 0.5;

}  // namespace

HeightFieldResult build_height_field(const Chunk& chunk, const HeightFieldOptions& options) {
    if (options.source != "depth_maps" && options.source != "point_cloud" &&
        options.source != "tie_points") {
        throw ValueError("BuildModel: a height field needs source_data \"depth_maps\", "
                         "\"point_cloud\" or \"tie_points\" (got \"" +
                         options.source + "\")");
    }
    if (!(options.max_height_spread > 0.0) || !std::isfinite(options.max_height_spread)) {
        throw ValueError("BuildModel: max_height_spread must be a positive number");
    }

    // The DEM builder's rasteriser, with every post-process switched off: the
    // raw per-cell height (median, or maximum for a wide cell) is what the mesh
    // needs, holes stay holes.
    std::vector<std::uint8_t> spread_flags;
    elevation::DemOptions dem;
    dem.source = options.source;
    dem.interpolation = "disabled";
    dem.resolution = options.resolution;
    dem.max_auto_cells = kMaxAutoGridCells;
    dem.tgv = false;
    dem.cell_spread_max = options.max_height_spread;
    dem.spread_flags = &spread_flags;
    const Elevation grid = elevation::build_dem(chunk, dem);

    const int width = grid.full_raster().grid.width;
    const int height = grid.full_raster().grid.height;
    const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (grid.full_raster().data.size() != count || spread_flags.size() != count) {
        throw Error("BuildModel: the height-field raster has an unexpected size");
    }
    const elevation::SurfaceFrame frame = elevation::SurfaceFrame::for_chunk(chunk, 0);

    HeightFieldResult result;
    result.grid_width = static_cast<std::size_t>(width);
    result.grid_height = static_cast<std::size_t>(height);

    // One vertex per occupied cell centre.
    std::vector<std::int32_t> vertex_of(count, -1);
    for (std::size_t i = 0; i < count; ++i) {
        const float value = grid.full_raster().data[i];
        if (!std::isfinite(value) || value == grid.nodata) {
            continue;
        }
        const int col = static_cast<int>(i % static_cast<std::size_t>(width));
        const int row = static_cast<int>(i / static_cast<std::size_t>(width));
        const Eigen::Vector2d centre = grid.full_raster().grid.pixel_center(col, row);
        const Eigen::Vector3d plane(centre.x(), centre.y(), static_cast<double>(value));
        vertex_of[i] = static_cast<std::int32_t>(result.mesh.vertices.size());
        result.mesh.vertices.push_back(frame.to_local(plane));
        ++result.valid_cells;
        if (spread_flags[i] != 0U) {
            ++result.flagged_cells;
        }
    }

    // Two triangles per grid square on the fixed NW-SE diagonal, CCW seen from
    // above (row 0 is the northern row).
    for (int row = 0; row + 1 < height; ++row) {
        for (int col = 0; col + 1 < width; ++col) {
            const std::size_t base =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(col);
            const std::int32_t nw = vertex_of[base];
            const std::int32_t ne = vertex_of[base + 1];
            const std::int32_t sw = vertex_of[base + static_cast<std::size_t>(width)];
            const std::int32_t se = vertex_of[base + static_cast<std::size_t>(width) + 1];
            if (nw >= 0 && sw >= 0 && se >= 0) {
                result.mesh.faces.emplace_back(nw, sw, se);
            }
            if (nw >= 0 && se >= 0 && ne >= 0) {
                result.mesh.faces.emplace_back(nw, se, ne);
            }
        }
    }

    if (result.mesh.faces.empty()) {
        throw ValueError("BuildModel: the source covers no two-by-two block of grid cells, so no "
                         "height field can be built (a vertical-only scene has no top surface)");
    }
    if (static_cast<double>(result.flagged_cells) >
        kMaxFlaggedFraction * static_cast<double>(result.valid_cells)) {
        throw ValueError("BuildModel: most height-field cells hold samples spread over more than "
                         "max_height_spread; the scene is mostly vertical or overhanging and "
                         "needs surface_type \"arbitrary\"");
    }
    if (result.flagged_cells > 0 && Log::enabled(LogLevel::Warn)) {
        log(LogLevel::Warn) << "BuildModel: " << result.flagged_cells << " of "
                               << result.valid_cells
                               << " height-field cells hold samples spread over more than "
                                  "max_height_spread (overhangs or vertical surfaces); they "
                                  "keep their top surface";
    }
    return result;
}

}  // namespace alphashape::meshing
