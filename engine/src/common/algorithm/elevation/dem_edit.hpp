#pragma once

// DEM editing: patches (constant, plane, interpolated), erase, clip to polygons,
// update from a fresh source, and merge of two elevation models.
//
// Everything works in the DEM's plane frame (the coordinates of its grid) and on
// an Elevation value, so it is testable on bare synthetic rasters. Each edit
// writes through a DemEditRecorder (common/commands/dem_commands.hpp), which is
// what makes it undoable tile by tile; the make_*_command factories wrap an edit
// into such a command. Cells written by fill, erase and clip are flagged in
// Elevation::edited ("patch cells"); update leaves them alone unless asked.
//
// Nothing here runs unless a DEM edit task or command is invoked, so BuildDem's
// output is unaffected.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "common/algorithm/elevation/dem_sources.hpp"
#include "common/commands/command.hpp"
#include "common/commands/dem_commands.hpp"
#include "common/core/chunk.hpp"

namespace alphashape::elevation {

/// How a patch gets its heights.
enum class PatchFill {
    /// Every cell takes `value`.
    Constant,
    /// z = plane_a * x + plane_b * y + plane_c in plane coordinates, or, with
    /// `fit_plane`, the least-squares plane through the ring of valid cells that
    /// surround the patch.
    Plane,
    /// Natural-neighbour (Sibson) interpolation from the valid cells around the
    /// patch.
    Interpolate,
};

/// One patch: the polygon (plane units, closing edge implied) and its fill.
struct Patch {
    std::vector<Eigen::Vector2d> polygon;
    PatchFill fill = PatchFill::Constant;
    double value = 0.0;
    double plane_a = 0.0;
    double plane_b = 0.0;
    double plane_c = 0.0;
    /// Plane fill only: fit the plane to the boundary ring instead of using
    /// plane_a / plane_b / plane_c.
    bool fit_plane = false;
};

/// "constant", "plane" or "interpolate". Throws ValueError otherwise.
PatchFill parse_patch_fill(const std::string& name);

/// A plane z = a*x + b*y + c in plane coordinates and the cells it was fitted on.
struct PlaneFit {
    double a = 0.0;
    double b = 0.0;
    double c = 0.0;
    std::size_t samples = 0;
};

/// A cell is valid when it is finite and not the nodata sentinel.
bool is_valid_height(float value, float nodata);

/// One byte per cell, 1 inside the polygon (even-odd, cell centres). Throws
/// ValueError for a polygon with fewer than three finite vertices or one that
/// covers no cell of the grid.
std::vector<std::uint8_t> patch_cells(const RasterGrid& grid, const Ring& polygon);

/// Least-squares plane through the valid cells that touch (8-neighbourhood) but
/// do not belong to the cells flagged in `mask`. Throws ValueError when fewer
/// than three such cells exist or they are collinear.
PlaneFit fit_boundary_plane(const Elevation& dem, const std::vector<std::uint8_t>& mask);

/// Fill the patch cells; returns the number of cells written. Throws ValueError
/// for a patch outside the grid, a non-finite value, a plane fit without
/// enough ring cells, or an interpolation with no valid cell to interpolate from.
std::size_t fill_patch(DemEditRecorder& recorder, const Patch& patch);

/// Write nodata into the cells inside the polygon; returns the cells written.
std::size_t erase_polygon(DemEditRecorder& recorder, const Ring& polygon);

/// Write nodata into every cell outside the union of the rings (even-odd over
/// all rings); returns the cells written. Throws ValueError when the rings cover
/// no cell of the grid.
std::size_t clip_to_rings(DemEditRecorder& recorder, const std::vector<Ring>& rings);

/// Counters of one update.
struct UpdateReport {
    std::size_t replaced = 0;          ///< cells that took a value from the source
    std::size_t kept_patch_cells = 0;  ///< source cells ignored because a patch owns the cell
};

/// Re-rasterise `fresh` into the grid of the recorder's DEM: every cell whose
/// centre falls on a valid cell of `fresh` takes that value; cells where `fresh`
/// has no data keep theirs. Edited (patch) cells are skipped unless
/// `overwrite_patches`, in which case they take the new value and lose their
/// edited flag. `fresh` must be in the same CRS.
UpdateReport update_from_source(DemEditRecorder& recorder, const Elevation& fresh,
                                bool overwrite_patches);

/// How overlapping cells of two DEMs combine.
enum class MergeMethod { Highest, Lowest, Average, PreferNew };

/// "highest", "lowest", "average" or "prefer_new". Throws ValueError otherwise.
MergeMethod parse_merge_method(const std::string& name);

/// Merge `other` into `base` on the union of their grids. The two must share the
/// CRS and the cell size, and their grids must line up on whole cells (no
/// resampling is done). A cell with data in one DEM only takes that value; where
/// both have data `method` decides ("prefer_new" takes `other`). The result has
/// base's nodata sentinel; the edited and support masks are united. Throws
/// ValueError for mismatched CRS, cell size or alignment.
Elevation merge_dems(const Elevation& base, const Elevation& other, MergeMethod method);

// --- undoable forms -----------------------------------------------------------

/// Undoable "fill patches" edit of elevation asset `asset_id`.
std::unique_ptr<AbstractCommand> make_dem_fill_command(std::int32_t chunk_id,
                                                       std::int32_t asset_id,
                                                       std::vector<Patch> patches);

/// Undoable "erase polygons" edit.
std::unique_ptr<AbstractCommand> make_dem_erase_command(std::int32_t chunk_id,
                                                        std::int32_t asset_id,
                                                        std::vector<Ring> polygons);

/// Undoable "clip to polygons" edit.
std::unique_ptr<AbstractCommand> make_dem_clip_command(std::int32_t chunk_id,
                                                       std::int32_t asset_id,
                                                       std::vector<Ring> polygons);

/// Undoable "update from source" edit; `fresh` is the re-built DEM.
std::unique_ptr<AbstractCommand> make_dem_update_command(std::int32_t chunk_id,
                                                         std::int32_t asset_id, Elevation fresh,
                                                         bool overwrite_patches);

}  // namespace alphashape::elevation
