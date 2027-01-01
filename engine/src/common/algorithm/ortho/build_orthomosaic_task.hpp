#pragma once

// BuildOrthomosaic: build the chunk's true orthophoto.
//
// The task adapter over the ortho core (orthorectify.hpp, seamlines.hpp,
// blend.hpp). Every enabled camera is rectified onto one north-up grid in the
// OUTPUT projection plane -- the DEM's when no different CRS is requested, else
// the requested one -- the seamline labeller picks the source camera per cell,
// and the blender combines the tiles. The result is appended as a NEW
// orthomosaic asset (made active), with the chunk camera ids in its per-cell
// label field, so an earlier orthomosaic is never overwritten.
//
// Parameter names follow Metashape's public buildOrthomosaic()
// Python API; the implementation (true orthorectification with a DEM occlusion
// test) is ours.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

#include <Eigen/Core>

#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/algorithm/ortho/orthorectify.hpp"
#include "common/tasks/task.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape {
namespace ortho {

/// One camera's principal axis for the automatic-resolution rule, expressed in
/// a METRIC plane frame (x east, y north, z up, all metres).
struct FootprintCamera {
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();  ///< optical centre, metres
    Eigen::Vector3d direction = Eigen::Vector3d(0, 0, -1);  ///< principal axis
    double focal_px = 0.0;                             ///< focal length in pixels
};

/// Surface height in metres at a horizontal position in the same metric plane
/// frame as the cameras. MUST return NaN (not a finite nodata sentinel) where
/// the surface is unknown: the ray march treats every finite value as ground.
using SurfaceHeight = std::function<double(double x, double y)>;

/// The median ground sample distance (metres) the cameras see at their image
/// centres on the surface sampled by `height`.
///
/// For each camera the principal ray is intersected with the surface and the
/// footprint is taken as
///
///     gsd = slant_range / (focal_px * cos(incidence))
///
/// i.e. the pixel's size perpendicular to the optical axis (slant_range /
/// focal_px) projected onto the ground. The projection uses the VERTICAL
/// (|direction.z|, the plane frame's up), not the local surface normal: the
/// footprint therefore assumes level ground at the DEM's median height and does
/// not follow a slope. A nadir camera over level ground gives height / focal_px,
/// the classic formula; a 45-degree oblique over level ground gives
/// 2 * height / focal_px, because an image pixel spans `height / focal_px`
/// across the image and `height / (focal_px cos 45)` along the line of sight, so
/// the footprint grows by sec(incidence) on that axis.
///
/// `stride_metres` is the marching step; a surface cell (or one metre) is ample.
/// `lowest_surface_metres` is the smallest height the surface takes (pass NaN to
/// let the routine probe around the camera instead); it bounds the ray march, so
/// a camera on a ridge above a valley still finds the ground.
/// A camera whose principal axis does not reach the surface, or that looks
/// nearly horizontally along it (cos(incidence) < 0.15), contributes nothing.
/// Returns 0 when no camera contributes; the caller then falls back to the
/// surface's own cell.
double median_ground_sample_distance(const std::vector<FootprintCamera>& cameras,
                                     const SurfaceHeight& height, double stride_metres,
                                     double lowest_surface_metres = std::numeric_limits<
                                         double>::quiet_NaN());

/// The decode denominator a run uses: the largest power of two in {1,2,4,8} that
/// keeps a decoded pixel at most a QUARTER of an output cell, i.e.
/// 4 * d <= cell_metres / finest_ground_pixel. The margin matters because a
/// decoded pixel about the size of the output cell is blurred twice -- once by
/// the DCT downscale and again by the rectifier's bilinear read at an arbitrary
/// phase -- which softens the ortho; the quality benchmark showed a measurable
/// softening even at a half-cell pixel, so the margin is a quarter cell. A
/// native-resolution output (cell == the photo's own ground pixel) yields 1, so
/// the default run is unchanged; a 10 cm ortho over 2.4 cm photos yields 1, a
/// 20 cm ortho over 2.4 cm photos yields 2, and a 40 cm ortho over 2.4 cm photos
/// yields 4. Anything non-finite or non-positive yields 1 (full resolution), the
/// safe answer. Exposed so the selection rule can be unit-tested without a
/// flight.
int choose_decode_denominator(double cell_metres, double finest_ground_pixel);

/// A high percentile of a surface raster's valid samples, in the raster's own
/// units. `fraction` is in [0, 1] (0.99 = the 99th percentile). Nodata and NaN
/// samples are skipped. The samples are taken from a strided subsample of at
/// most ~1,000,000 cells, so the cost is bounded on a large DEM, and the
/// percentile is computed with std::nth_element on a copy (no full sort).
///
/// Returns NaN when the raster has no valid sample; the caller then falls back
/// to the surface's own highest sample. Exposed so the decode-scale estimate can
/// be unit-tested without a flight.
double surface_height_percentile(const GeoRaster<float>& surface, float nodata,
                                 double fraction);

}  // namespace ortho

/// Build the plane-frame -> chunk-local map the orthorectifier applies before
/// the chunk-local camera pose.
///
/// Returns an empty function (identity) for a Local frame. Otherwise the local
/// coordinates of the grid's corner NODES are precomputed once (each at the DEM
/// height sampled there) and the query is bilinearly interpolated, with the
/// vertical corrected exactly: the mapping is near-rigid, so the interpolation
/// error over one cell is far below a millimetre, while the exact projection
/// inverse costs a geodesy round trip per call.
///
/// `heights` must be the DEM whose grid `grid` follows; `nodata` marks missing
/// samples at the nodes (their height falls back to the first valid sample).
///
/// `fallback_height` overrides the nodata fallback: block-wise callers compute
/// the DEM's median valid height ONCE and pass it here, because recomputing the
/// median per block would rescan the whole DEM for every block. NaN (the
/// default) means "compute it from `heights`".
///
/// `lattice`, when given, makes a block's map reproduce the WHOLE grid's map bit
/// for bit inside the block: the node coordinates are evaluated on the global
/// lattice (not recomputed from the block's own origin, which differs in the
/// last bit) and the float offsets share the global anchor, which is what the
/// subtraction rounds against. Without it the map is self-consistent but its
/// values can differ from a whole-grid map in the last float bit, which would
/// make block-wise rectification differ from whole-grid rectification.
struct PlaneToLocalLattice {
    double origin_x = 0.0;   ///< global grid's outer top-left corner
    double origin_y = 0.0;
    int col_offset = 0;      ///< this block's first node, in global node columns
    int row_offset = 0;
    Eigen::Vector3d anchor = Eigen::Vector3d::Zero();  ///< global first-node local
};

/// The local position of a grid's first node at the height sampled there: the
/// anchor every map over that grid shares. Block-wise callers compute it once on
/// the WHOLE grid and put it in PlaneToLocalLattice.
Eigen::Vector3d plane_to_local_anchor(const elevation::SurfaceFrame& frame,
                                     const RasterGrid& grid,
                                     const GeoRaster<float>& heights, float nodata,
                                     double fallback_height);

std::function<Eigen::Vector3d(const Eigen::Vector3d&)> make_plane_to_local(
    const elevation::SurfaceFrame& frame, const RasterGrid& grid,
    const GeoRaster<float>& heights, float nodata,
    double fallback_height = std::numeric_limits<double>::quiet_NaN(),
    const PlaneToLocalLattice* lattice = nullptr);

// -- block plan --------------------------------------------------------------
//
// A full-resolution ortho over a large site does not fit in memory as one
// piece: the rectified tiles alone are "footprint x 8 B/cell", and a flight of
// fully overlapping obliques makes the footprint a large multiple of the grid.
// The task therefore processes the output grid in square blocks, each with a
// margin of cells that overlaps its neighbours, and keeps only one block's
// tiles, seam field and blend planes alive at a time. The assembled result
// (RGBA + seam labels, 8 B/cell) is the only grid-sized object.
//
// Small rasters take exactly the old path: when the whole grid already fits the
// budget the plan asks for ONE block, and the block loop degenerates to the
// previous whole-grid code (no margin, no re-indexing of cells).

/// What build_orthomosaic_task passes to plan_ortho_blocks().
struct OrthoBlockPlanInput {
    int grid_width = 0;
    int grid_height = 0;
    /// Summed area of every camera's tile crop box over the WHOLE grid (what
    /// predicted_footprint_cells() returns).
    double footprint_cells = 0.0;
    /// Grid-cell boxes of each camera's predicted footprint on the candidate
    /// grid (what predicted_footprint_boxes() returns). Empty = unknown, in
    /// which case the plan falls back to the old "every camera covers the whole
    /// window" bound. When present, a window's footprint is the sum over the
    /// cameras of the area of (box ∩ window), which is what the block loop
    /// actually rectifies.
    std::vector<ortho::TileBounds> camera_boxes;
    /// Pixels of the largest photograph (3 bytes each when decoded).
    double photo_cells = 0.0;
    int camera_count = 0;
    /// True when the chunk is georeferenced (the plane->local node map exists).
    bool has_node_map = false;
    /// True when the run will fill holes on the assembled raster. The fill stage
    /// is a real candidate for the blocked run's peak only when it runs, so the
    /// plan must know: estimating it for a fill_holes=false run would coarsen a
    /// grid that actually fits.
    bool fill_holes = true;
    /// True when those holes are completed by the exemplar texture pass. Only
    /// then does a per-component window stay resident, so only then is the
    /// texture window charged; the smooth default keeps the old estimate.
    bool texture_fill = false;
    /// True when a colour-correction pass (gain or affine) runs BEFORE the block
    /// loop. Its sampled points, per-camera colours and observations are a
    /// separate, earlier peak that the plan has to account for.
    bool colour_correction = false;
    /// Bytes of the surface raster and its max-height pyramid that stay resident
    /// for the whole run (a run that cannot read its DEM window by window holds
    /// both from the first block to the last). Charged on top of every stage's
    /// peak. 0 when the surface is streamed.
    double surface_resident_bytes = 0.0;
    /// Bytes of the whole-surface copy a streamed run materialises only while
    /// the colour model is estimated (it needs random access to the DEM) and
    /// frees before the first block. Added to the colour pass's peak, not to the
    /// block loop's. 0 without a colour model or without a streamed surface.
    double colour_surface_bytes = 0.0;
    /// True when the multi-view ghosting filter runs. Its per-tile deviant masks
    /// are 1 byte per tile footprint cell, resident through the seam and blend
    /// stages, so the estimate must include them.
    bool ghosting_filter = false;
    /// How the colour pass is charged. False (the default) assumes every camera
    /// sees every sampled point; true charges the deepest overlap of
    /// `camera_boxes` (colour_pass_overlap_depth), an upper bound on how many
    /// cameras can see one point. BuildOrthomosaic plans with false first and
    /// uses true only for a run that would otherwise coarsen or be refused, so
    /// the block layout of a run that fitted before never changes.
    bool bounded_colour_depth = false;
    /// How the rectified tiles are charged. False (the default) charges every
    /// camera's footprint within the window in full, the exhaustive path. True
    /// charges what the label-first path holds: the coarse (1/16 area) tiles of
    /// every camera plus a few layers of fine tiles over the window. Like
    /// `bounded_colour_depth`, BuildOrthomosaic uses true only for a run that
    /// would otherwise coarsen or be refused.
    bool label_first_tiles = false;
    /// True when the small-region seam merge runs. It reuses
    /// filter_label_speckles, whose scratch is 2 bytes per output cell, so the
    /// estimate must include it even without ghosting.
    bool seam_merge = false;
    /// True when the assembled RGBA output lives in an on-disk store
    /// (out_of_core), so the plan charges only the run-length labels for the
    /// assembled grid, and the fill stage runs window by window from the store.
    bool store_backed_output = false;
    /// The task's byte budget; 0 means "no limit" (one block).
    std::uint64_t budget_bytes = 0;
    /// Expert/test override: process in blocks of this side (0 = automatic).
    int forced_block_cells = 0;
};

/// The block layout a run will use, with the peak it is planned for.
struct OrthoBlockPlan {
    /// Side of a block in cells; 0 means "process the whole grid in one piece".
    int block_cells = 0;
    /// Overlap kept around every block, on each side, in cells.
    int margin_cells = 0;
    int columns = 1;
    int rows = 1;
    /// The mosaic blend's pyramid depth. Pinned to the WHOLE grid's depth (or
    /// as deep as the margin supports) and shared by every block, so all blocks
    /// apply the same operator; -1 would let each block pick its own.
    int levels = 0;
    /// LRU capacity for decoded photographs. A share of what the block plan
    /// leaves over, so the cache can never be the reason a run does not fit.
    std::uint64_t photo_cache_bytes = 0;
    /// The predicted peak of one block's window stages plus the assembled
    /// output raster, in bytes (the block loop's own high-water mark).
    double estimated_window_bytes = 0.0;
    /// The predicted peak of the assembled-grid fill_holes stage that runs after
    /// the last block, in bytes. fill_holes=true makes this a real candidate for
    /// the run's maximum; a run with it off never reaches it.
    double estimated_fill_bytes = 0.0;
    /// The predicted peak of the colour-correction pass that runs before the
    /// blocks (its own working set plus the temporary surface copy), 0 without
    /// a colour model. Reported so a run that has to coarsen can name the term
    /// that did not fit.
    double estimated_colour_bytes = 0.0;
    /// The surface bytes charged for the whole run (resident DEM and pyramid).
    double estimated_surface_bytes = 0.0;
    /// The predicted peak of the planned layout: whichever of the two above is
    /// larger, plus the photo cache, in bytes.
    double estimated_peak_bytes = 0.0;
    /// True when even the smallest block does not fit the budget: the caller
    /// then falls back to the last-resort resolution coarsening.
    bool coarsened = false;
};

/// The margin a block of `block_cells` cells is processed with, at the mosaic
/// pyramid depth `pyramid_levels` the plan pins. It is the blend's own support
/// (126 cells at the 6-level cap) plus a small slack, NOT a fraction of the
/// block: the margin is what makes a block's interior identical to the whole
/// grid's there, so it is set by the operators that read across cells. Returns 0
/// for a non-positive block side.
int block_margin_cells(int block_cells, int pyramid_levels);

/// The predicted peak of one block, in bytes:
/// max(window stages + assembled output raster/labels (8 B per OUTPUT cell),
///     assembled-grid fill_holes)
/// plus the photo cache. The window and the assembled raster are disjoint from
/// the fill stage in TIME (fill runs after the last block), so the two are a
/// maximum, not a sum; only the cache is alive through both.
double estimate_block_peak_bytes(std::uint64_t window_cells, double window_footprint_cells,
                                 bool has_node_map, double photo_cells,
                                 std::uint64_t output_cells,
                                 std::uint64_t photo_cache_bytes, bool fill_holes = true,
                                 bool ghosting = false, bool seam_merge = false,
                                 bool texture_fill = false);
/// The predicted peak of building the whole grid in one piece (no blocks): the
/// figure BuildOrthomosaic's "auto" out-of-core choice compares with a quarter of
/// the memory budget. Exposed so a front end can predict that choice.
double ortho_whole_grid_peak_bytes(std::uint64_t cells, double footprint_cells,
                                   bool has_node_map, double photo_cells,
                                   bool ghosting = false, bool seam_merge = false);

/// The peak of the assembled-grid fill_holes stage alone. A grid that fits one
/// (tile + 2*margin) window pays the old whole-grid figure (labels + RGBA + one
/// channel's float plane, validity mask, EDT and banded Sibson accumulators);
/// a larger one pays the assembled labels + RGBA, the bit-packed exterior mask,
/// one window's fill peak and the coarse fallback's fixed peak instead.
/// `texture_fill` adds the resident per-component texture window and the two
/// whole-grid u8 masks the texture path holds.
///
/// `store_backed` is the out-of-core variant: the assembled RGBA is on disk, so
/// only the labels stay charged for the assembled grid, and a grid larger than
/// one window never holds the RGBA in memory.
double estimate_fill_holes_peak_bytes(std::uint64_t output_cells, bool texture_fill = false,
                                      bool store_backed = false);

/// The peak of the colour-correction pass that runs BEFORE the block loop, in
/// bytes. It is a separate peak in time from the block stages (the pass returns
/// only one small model per camera), so the plan takes the maximum, not a sum.
double estimate_colour_pass_peak_bytes(int camera_count);

/// The same peak when each sampled point is seen by at most `overlap_depth`
/// cameras (clamped to [1, camera_count]). The pass holds one record per
/// (point, camera) sighting, so its memory follows the overlap of the flight,
/// not its size: a 214-photograph survey whose footprints overlap ten deep needs
/// a twentieth of what the all-cameras-see-everything bound charges.
double estimate_colour_pass_peak_bytes(int camera_count, double overlap_depth);

/// The deepest overlap of `camera_boxes` over a `grid_width` x `grid_height`
/// grid: an upper bound on how many cameras can see any one surface point. An
/// empty box list (footprints unknown) returns `camera_count`.
int colour_pass_overlap_depth(int grid_width, int grid_height,
                              const std::vector<ortho::TileBounds>& camera_boxes,
                              int camera_count);

/// Choose the block layout for a run. One block when the whole grid fits the
/// budget (identical behaviour for small rasters); otherwise the LARGEST block
/// side from 4096 down to 512 (256 for a store-backed run) whose estimate fits
/// the budget. The budget (the effective memory limit, core::default_limit_bytes)
/// already reserves headroom for the rest of the process, so there is no second
/// fraction on top: a machine with the RAM does fewer, bigger blocks, which
/// shrinks the margin overhead quadratically.
OrthoBlockPlan plan_ortho_blocks(const OrthoBlockPlanInput& input);

/// The largest per-window rectified-tile footprint, in cells, over every block
/// of a `columns` x `rows` layout of a `grid_width` x `grid_height` grid with
/// blocks of `block_cells` and `margin_cells` of overlap. A block's window is
/// the block grown by `margin_cells` on each side and clipped to the grid (the
/// same window the block loop forms); the window's footprint is the sum over
/// `camera_boxes` of the area of (box ∩ window). Returns 0 when `camera_boxes`
/// is empty or the layout is degenerate. This is the exact quantity
/// plan_ortho_blocks() charges a window when the boxes are known, exposed so a
/// test can check it against a hand-computed case.
double max_window_footprint_cells(int grid_width, int grid_height, int block_cells,
                                  int margin_cells, int columns, int rows,
                                  const std::vector<ortho::TileBounds>& camera_boxes);

/// The largest number of cameras whose predicted footprint box reaches any one
/// block's window, over the same layout max_window_footprint_cells() walks.
/// Returns 0 when `camera_boxes` is empty or the layout is degenerate.
int max_window_cameras(int grid_width, int grid_height, int block_cells, int margin_cells,
                       int columns, int rows, const std::vector<ortho::TileBounds>& camera_boxes);

/// Build the chunk's orthomosaic from its DEM (surface_data = "elevation") or
/// from a DSM derived from Chunk::model() (surface_data = "model").
///
/// `projection`/`crs` choose the output plane: unset or the DEM's own builds on
/// the DEM's grid; naming a DIFFERENT CRS reprojects the DEM surface once (for
/// surface_data = "elevation") or rasterises the DSM straight into that CRS
/// (for surface_data = "model"), and the stored orthomosaic is in the requested
/// CRS. `resolution` is in that CRS's own units: metres for a projected CRS,
/// DEGREES for a geographic one.
///
/// Throws ValueError when the required surface is missing, when the surface
/// reprojection cannot fit the memory budget, or for an unknown
/// surface/blending name. Commits with one move, so a failure leaves any
/// previous orthomosaic untouched.
class BuildOrthomosaicTask : public AbstractTask {
public:
    std::string name() const override { return "BuildOrthomosaic"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;

private:
    /// The body of apply(): apply() is the thin wrapper that turns an unexpected
    /// std::bad_alloc into the same actionable ValueError the memory guard
    /// raises.
    void run(Document& document, Params& params, const Progress& progress);
};

/// What the processing blocks of the most recent BuildOrthomosaic run did.
///
/// The orthomosaic is processed (and, on a local update, regenerated) in square
/// blocks of output cells; a block copied unchanged from the orthomosaic being
/// updated is "reused", every other block is "processed" (rectified, seamed and
/// blended, then written). A run on a grid that fits one piece has one block.
/// Exposed so a test -- or a front end that reports an update's cost -- can see
/// how many tiles an update really rewrote.
struct OrthoBlockRunStats {
    std::size_t blocks_total = 0;
    std::size_t blocks_processed = 0;
    std::size_t blocks_reused = 0;
    /// Of `blocks_reused`, the blocks an interrupted run had already finished
    /// and this resumed run skipped.
    std::size_t blocks_resumed = 0;
};

/// The stats of the last BuildOrthomosaic run to finish in this process (all
/// zero before the first run). Thread-safe.
OrthoBlockRunStats last_orthomosaic_block_stats();

/// Record the stats of a finished run (called by the task itself).
void record_block_run_stats(std::size_t total, std::size_t reused,
                            std::size_t resumed = 0);

}  // namespace alphashape
