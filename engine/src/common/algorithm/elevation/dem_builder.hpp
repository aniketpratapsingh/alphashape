#pragma once

// BuildDem: rasterise the chunk's reconstruction into a georeferenced digital
// elevation model.
//
// The adapter between the chunk's data model and the elevation primitives
// (surface_frame.hpp, interpolate.hpp, tgv_denoise.hpp). Depending on
// `source_data` the samples are
//
//   * "point_cloud": every dense-cloud point mapped into the plane frame,
//   * "model":       the mesh triangles rasterised top-down onto the cell
//                    centres (MAX height per cell, i.e. a DSM),
//   * "depth_maps":  every valid depth pixel back-projected into chunk-local
//                    space (exactly as stereo/fusion.cpp documents) and mapped
//                    into the plane frame, carrying its confidence.
//
// Each cell then holds the median of the heights of the samples falling in it
// (the max height for the model) with the summed confidence, or, when
// `fusion` is "robust", a confidence-weighted Tukey biweight estimate over the
// cell's symmetrically trimmed observations (cell_fusion.hpp). Holes are filled
// per `interpolation` and an optional TGV^2 pass smooths the surface before it
// is written into Chunk::elevation().

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "common/algorithm/elevation/interpolate.hpp"
#include "common/algorithm/elevation/tgv_denoise.hpp"
#include "common/algorithm/elevation/dem_sources.hpp"
#include "common/core/chunk.hpp"

namespace alphashape::elevation {

/// The TGV^2 weights this builder uses by default.
///
/// The generic TgvOptions defaults (alpha1 = 1, alpha0 = 2) are calibrated for
/// images normalised to [0, 1]; a DEM carries metre-scale steps (an 8 m roof
/// over one cell) that those weights flatten. build_dem passes heights scaled by
/// 1/resolution, so one cell step is one unit and a typical stereo DEM's noise
/// sits at ~0.1 unit while a real building edge is ~an order of magnitude
/// larger. alpha1 = 0.2 (alpha0 = 0.4, ratio 2 for piecewise-affine plateaus and
/// ramps) removes sub-decimetre noise without touching genuine edges.
TgvOptions dem_smoothing_options();

/// The resolved inputs of one build_dem() call. Names of the string options
/// follow Metashape's public Python API (buildDem); the value sets
/// are ours.
struct DemOptions {
    /// "point_cloud", "model", "depth_maps" or "tie_points".
    std::string source = "depth_maps";
    /// "disabled", "enabled" (fill holes inside the cameras' ground footprints)
    /// or "extrapolated" (fill every hole).
    std::string interpolation = "enabled";
    /// Cell size in plane units. <= 0 selects an automatic resolution from the
    /// source's sample spacing.
    double resolution = 0.0;
    /// Requested CRS for the output grid, as the project DTO the
    /// task layer produces. Unset = auto UTM for a georeferenced chunk, or the
    /// chunk-local frame when unreferenced.
    CRS crs;
    /// Hole-filling method used for the cells interpolation fills.
    HoleFill fill = HoleFill::NaturalNeighbour;
    /// Holes bordered by at most this many data cells are filled with exact
    /// Sibson interpolation (natural_neighbour only); 0 = discrete everywhere.
    int sibson_exact_max_sites = 0;
    /// Maximum distance in METRES from an interpolated cell to the nearest
    /// measured cell; farther holes stay nodata. 0 = unlimited. The builder
    /// converts this to cells with the DEM's metres-per-cell before filling.
    double max_fill_distance = 0.0;
    /// Per-cell height fusion: "median" (default, the plain per-cell median) or
    /// "robust" (confidence-weighted Tukey biweight M-estimate over the cell's
    /// symmetrically trimmed observations; see cell_fusion.hpp).
    std::string fusion = "median";
    /// Run the TGV^2 smoothing / inpainting pass (never for the model source).
    bool tgv = true;
    TgvOptions tgv_options = dem_smoothing_options();
    /// Solve the TGV^2 pass in overlapping tiles with a coarse warm start so the
    /// solver's memory is bounded by one tile (tgv_tiled.hpp). Opt-in: a grid
    /// that fits in one tile gives the untiled result byte for byte, a larger
    /// grid gives a close but not identical surface. This is a CPU path; it
    /// takes precedence over `tgv_gpu` when both are set.
    bool tgv_tiled = false;
    /// Tile core edge and overlap, in cells, when `tgv_tiled`.
    int tgv_tile = 512;
    int tgv_overlap = 64;
    /// Run the TGV^2 pass on the GPU (tgv_gpu.hpp), falling back to the CPU when
    /// no device is usable. The device solver is float32 and does not reproduce
    /// the CPU's double-precision output bit for bit, so this is opt-in.
    bool tgv_gpu = false;
    /// Rebuild sharp height steps over roof/building outlines on the final
    /// surface, i.e. after hole filling and TGV smoothing (step_edges.hpp).
    /// Opt-in.
    bool refine_edges = false;
    /// Minimum height step, in metres, for a discontinuity to be refined.
    double step_min_height = 1.5;
    /// Minimum accepted segment length, in metres.
    double step_min_length = 3.0;
    /// When > 0 (and `spread_flags` is set), a cell of the "median" fusion whose
    /// measured heights span more than this many height units takes its MAXIMUM
    /// instead of the median, and is flagged. Opt-in: 0 leaves the plain median.
    double cell_spread_max = 0.0;
    /// Optional output: one byte per cell (row-major, same grid as the result),
    /// 1 where the spread rule above chose the maximum. Resized by build_dem.
    std::vector<std::uint8_t>* spread_flags = nullptr;
    /// When > 0 and `resolution` is automatic, the derived cell size is coarsened
    /// until the grid holds at most this many cells (an Info line says so). An
    /// explicit `resolution` is never changed. 0 = no cap (the DEM default).
    std::size_t max_auto_cells = 0;
    /// Point classes feeding the surface (point_cloud source only). Empty = all
    /// points. A cloud without class data counts every point as Created.
    std::vector<PointClass> classes;
    /// Restrict the DEM to this rectangle (plane units). The grid shrinks to it
    /// and cells whose centre lies outside stay nodata. Unset = no restriction.
    std::optional<PlaneRect> region;
    /// Mask cells whose centre lies outside the polygons of `boundary_layer`
    /// (even-odd rule); the grid shrinks to the polygons' bounding box.
    bool clip_to_boundary = false;
    /// Shape layer holding the boundary polygons.
    std::string boundary_layer = "boundary";
    /// Out-of-core build: "auto" (default), "off" or "on". "auto" selects the
    /// store-backed path only when the estimated whole-grid working set (the
    /// DEM, its weights and the TGV state) exceeds 25% of the active memory
    /// budget; otherwise the ordinary in-memory path runs unchanged and its
    /// output is byte-identical. "on" forces the store-backed path (aggregation,
    /// TGV and hole filling run tile by tile from a ScratchDir); "off" forces
    /// the in-memory path. The store-backed path is a close approximation, not
    /// byte-identical to the in-memory one.
    std::string out_of_core = "auto";
    /// Tile edge, in cells, for the store-backed path (a multiple of 16 in
    /// [16, 4096]). Ignored when the in-memory path runs.
    int out_of_core_tile = 512;
    /// Project path used to place the store's ScratchDir under the project's
    /// `.files/scratch`; empty uses the system temporary directory.
    std::string project_path;
    /// Bytes of plane-frame samples held in memory while collecting them; the
    /// rest spill to a scratch file and the store-backed path streams them back,
    /// so the peak does not grow with the point count. 0 derives it from the
    /// active memory limit (about 2%, 16 to 256 MiB; unlimited without a limit).
    std::uint64_t sample_memory_bytes = 0;
    /// Resume support for the store-backed path. When `resume` is set the store
    /// lives in a folder named after the project, the task and `params_hash`, with
    /// a progress file that records every aggregated tile and how many hole-fill
    /// tiles are done; `cancelled` is polled between tiles so a cancel keeps the
    /// finished ones. The in-memory path ignores both. Off by default, in which
    /// case no poll is made and no file is written.
    bool resume = false;
    /// Optional output for a resumable run: how many times the progress file was
    /// written, the total bytes written, and the steady-clock seconds spent on
    /// checkpoint work (the Checkpoint's own constructor, marks, flushes, hashing
    /// and finish, plus the resume-folder lookup and input hash on the build path),
    /// recorded at the end of the build. Untouched when `resume` is off.
    struct CheckpointWork {
        std::size_t writes = 0;
        std::uint64_t bytes = 0;
        double seconds = 0.0;
    };
    CheckpointWork* checkpoint_work = nullptr;
    std::uint64_t params_hash = 0;
    std::function<bool()> cancelled;
};

/// The smallest cell size >= `cell` for which a grid covering
/// `extent_x` x `extent_y` plane units holds at most `max_cells` cells (rows and
/// columns rounded up, as the DEM grid does). Returns `cell` unchanged when it
/// already fits, when `max_cells` is 0, or when an input is not a positive
/// finite number.
double cap_cell_size_for_budget(double extent_x, double extent_y, double cell,
                                std::size_t max_cells);

/// Build the DEM and return it (the caller commits it to the chunk). `progress`
/// receives fractions in [0, 1]. Throws ValueError for an unknown source or
/// interpolation, an empty source, or a source that cannot yield a resolution.
Elevation build_dem(const Chunk& chunk, const DemOptions& options,
                    const std::function<void(double)>& progress = {});

}  // namespace alphashape::elevation
