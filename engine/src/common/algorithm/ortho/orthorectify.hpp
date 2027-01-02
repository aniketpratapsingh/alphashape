#pragma once

// True orthorectification of one photograph onto an output raster grid
// (the orthomosaic core).
//
// Everything in this package lives in ONE "plane frame": x east, y north, z up,
// the same metric units as the DEM. Callers convert from the chunk frame; the
// algorithms here never see a projection.
//
// Per output cell the routine
//   1. reads the ground height z from the DEM (bilinear, nodata-aware),
//   2. projects the ground point P = (x, y, z) into the camera,
//   3. keeps the cell only when the pixel is inside the image and P is in front
//      of the camera AND visible: a ray is marched from P toward the camera
//      centre in steps of half a DEM cell and the surface occludes P when the
//      DEM stands more than `occlusion_tolerance` above the ray (Amhar et al.
//      1998, "true orthophoto"). The march stops once the ray climbs above the
//      tallest DEM sample, where occlusion is geometrically impossible.
//   4. colours the cell by bilinear image sampling and scores it by the cosine
//      of the view angle against vertical times a taper that decays toward the
//      image border (border pixels are stretched, blurry and distortion-prone).
//
// The result is one OrthoTile per camera, all shares on the same grid, which
// the seamline and blending stages consume.
//
// MEMORY. A tile is CROPPED to the bounding box of the camera's ground
// footprint on that grid (OrthoTile::x0/y0/width/height) instead of carrying a
// full-grid buffer with a mostly-empty interior. Cell (col, row) of the tile
// grid is stored at (col - x0, row - y0); a cell outside the box is exactly
// equivalent to a cell the camera does not cover (`valid == 0`). On a large
// flight this turns "C x 8 bytes x every cell of the output" into "8 bytes x
// the area each camera actually sees", which for an overlapping block is a
// small multiple of the grid rather than C times it. Consumers must go through
// OrthoTile::contains()/index(); there is no full-grid buffer to index into.

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "base/platform/page_allocator.hpp"

#include <Eigen/Core>

#include "image/image.hpp"
#include "model/camera/calibration.hpp"
#include "model/raster/band_image.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape::ortho {

struct MeshDepthMap;

/// A camera expressed in the plane frame: X_cam = R X_plane + t.
///
/// The plane frame is not, in general, a rigid transform of the frame the pose
/// lives in: a DEM in UTM carries scale (~0.9996), meridian convergence and
/// Earth curvature (~d^2/2R, 8 cm at 1 km). Fitting an R,t through that is an
/// approximation with a position-dependent error. When `plane_to_local` is set
/// the routine instead maps every ground point it is about to project through
/// it and then applies the chunk-local pose. The occlusion march stays in the
/// plane frame (it compares against DEM heights); the march direction uses the
/// camera centre mapped into the plane frame.
///
/// With `plane_to_local` empty the camera is used exactly as before: R and t
/// are the plane-frame pose and `plane_to_local` is the identity.
struct OrthoCamera {
    Calibration calibration;                 ///< intrinsics (projection model)
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    const Image* image = nullptr;            ///< photograph (possibly scaled)

    /// Full-resolution pixels per decoded-image pixel: 1 when `image` is the
    /// full-resolution photograph, 2/4/8 when it was decoded at 1/2, 1/4, 1/8
    /// (see read_image_scaled). ALL geometry -- projection, footprint, taper,
    /// in-image tests -- stays in full-resolution sensor coordinates taken from
    /// `calibration`; only the pixel READ divides by this. A caller that decodes
    /// a reduced frame must set it, or the colour is sampled from the wrong
    /// place.
    double image_scale = 1.0;

    /// Origin of `image` inside the decoded frame, in DECODED pixels: the
    /// top-left pixel of `image` is decoded pixel (image_origin_x,
    /// image_origin_y). Zero when `image` is the whole decoded frame. A caller
    /// that hands the rectifier a CROP of the decoded photograph (a block reads
    /// only the part it needs from the disk spill) sets this so the pixel read
    /// lands at the right place. ALL geometry -- projection, footprint, taper,
    /// in-image tests -- still uses the full-resolution sensor frame, exactly as
    /// image_scale does; only the pixel READ subtracts this origin.
    int image_origin_x = 0;
    int image_origin_y = 0;

    /// True when `image` is a CROP of the decoded frame rather than the whole
    /// frame. A read that lands outside a crop is clamped to the crop's edge (a
    /// silent wrong colour), so it is counted in out_of_crop_read_count(); a
    /// read at the edge of the WHOLE frame is not a miss and is never counted.
    /// The origin alone cannot tell the two apart (a crop can start at 0,0), so
    /// the caller states it explicitly.
    bool image_is_crop = false;

    /// The decoded frame's full size, in decoded pixels, when `image` is a crop
    /// of it (0 when unknown or when `image` is the whole frame). The crop is
    /// clamped to this frame, so a read the crop clamps but the frame would not
    /// is a genuine crop miss; a read at the frame's own edge is not. The
    /// out-of-crop counter uses these to tell the two apart.
    int image_frame_width = 0;
    int image_frame_height = 0;

    /// Optional plane-frame -> chunk-local map (identity when empty).
    std::function<Eigen::Vector3d(const Eigen::Vector3d&)> plane_to_local;

    /// Optional chunk-local -> plane-frame map, the inverse of
    /// `plane_to_local` (identity when empty). Only used to place a tile crop
    /// box: the bounding routine works out the camera's footprint in the frame
    /// the pose acts in and has to express it on the output grid. Callers that
    /// set `plane_to_local` should set this too (it is normally the frame's own
    /// to_plane()).
    std::function<Eigen::Vector3d(const Eigen::Vector3d&)> local_to_plane;

    /// Optional optical centre expressed in the PLANE frame, used as the
    /// target of the occlusion march (which compares against DEM heights and
    /// therefore must stay in the plane frame). Only consulted when
    /// `plane_to_local` is set; otherwise the march target is `centre()`.
    std::optional<Eigen::Vector3d> plane_centre;

    /// Ground metres per plane unit on each horizontal axis of the plane frame
    /// (1, 1) for a metric plane, the per-degree arc lengths for a Geographic
    /// one). The occlusion march needs this: it compares a metric ray against
    /// DEM heights, so its geometry has to be solved in metres even when the
    /// grid's x/y are degrees. Only consulted together with `plane_centre`
    /// (otherwise the pose and the grid are already in the same units).
    Eigen::Vector2d plane_metres_per_unit = Eigen::Vector2d(1.0, 1.0);

    /// Optional mesh depth buffer for this camera (see render_model.hpp). When
    /// set, a surface point the mesh hides from the camera is left invalid, in
    /// addition to the DEM occlusion march. Null keeps the DEM-only visibility.
    std::shared_ptr<const MeshDepthMap> mesh_depth;
    /// Absolute depth tolerance for the mesh test, in metres.
    double mesh_depth_tolerance = 0.0;

    /// Optional multiband source (opt-in). When set, the rectifier also samples
    /// every band at the SAME (u, v) it samples the display colour, so the band
    /// tiles share the display tile's geometry, validity and score exactly. The
    /// planes are on the photograph's own pixel grid (one per band, chunky
    /// source widened to float); `band_bits` is the source bit depth (8 or 16),
    /// used to scale an 8-bit source 1:1 into the 16-bit output. Null keeps the
    /// historical single-image path untouched.
    const BandImage* bands = nullptr;
    int band_bits = 16;

    /// The optical centre in the frame R, t act in (chunk-local when
    /// plane_to_local is set, plane frame otherwise): X = -R^T t.
    Eigen::Vector3d centre() const { return -R.transpose() * t; }
};

/// One camera rectified onto the output grid, cropped to its footprint.
struct OrthoTile {
    int camera = -1;                        ///< caller's camera index
    int x0 = 0;                             ///< leftmost output-grid column held
    int y0 = 0;                             ///< topmost output-grid row held
    int width = 0;                          ///< 0 when the camera covers nothing
    int height = 0;
    // Page-backed: a block's tiles are allocated and freed once per block, and
    // their size is in the range where the macOS allocator keeps freed pages
    // mapped (see base/platform/page_allocator.hpp).
    platform::PageVector<std::uint8_t> rgb;    ///< 3 * width * height, row-major
    platform::PageVector<std::uint8_t> valid;  ///< width * height, 1 when visible
    platform::PageVector<float> score;         ///< width * height, (0, 1]; 0 invalid
    /// Optional per-band samples, one plane per band, each width*height in the
    /// tile's own cell order. Empty unless the camera carried a multiband
    /// source. A cell is valid here exactly where `valid` is 1.
    std::vector<std::vector<std::uint16_t>> bands;

    bool empty() const { return width <= 0 || height <= 0; }

    /// True when the tile holds output cell (col, row). A false answer means the
    /// camera does not cover that cell: consumers must treat it as `valid == 0`.
    bool contains(int col, int row) const {
        return col >= x0 && col < x0 + width && row >= y0 && row < y0 + height;
    }

    /// Offset of (col, row) inside the tile's buffers. The caller must have
    /// established contains(col, row) -- or bounds-checked it itself.
    std::size_t index(int col, int row) const {
        return static_cast<std::size_t>(row - y0) * static_cast<std::size_t>(width) +
               static_cast<std::size_t>(col - x0);
    }
};

/// A rectangle of output-grid cells: the tile crop box.
struct TileBounds {
    int x0 = 0;
    int y0 = 0;
    int width = 0;
    int height = 0;
};

/// The output-grid bounding box the camera's footprint can reach, clamped to
/// `out_grid` and padded by `margin_cells` on every side.
///
/// The footprint is bounded from the rays through the image border: a pinhole
/// camera sees a convex cone, and the ground lies between `lowest_height` and
/// `highest_height`, so the intersection of the cone with that slab is the
/// convex hull of the two border quads. Their border points (5 per edge, so a
/// distorted border's bow is bracketed too) bound it. The heights are in the
/// frame the pose acts in (chunk-local when `plane_to_local` is set, plane frame
/// otherwise); the bounds are mapped onto the grid through `local_to_plane`.
/// Returns a zero-width box when the camera has no image.
TileBounds camera_footprint_bounds(const RasterGrid& out_grid, const OrthoCamera& camera,
                                   double lowest_height, double highest_height,
                                   int margin_cells);

/// The parent grid's own cell lattice, for a grid that is a WINDOW on a larger
/// one (a block). Cell (col, row) of the window is cell
/// (col + col_offset, row + row_offset) of the parent, so its centre must be
/// evaluated as
///
///     (origin_x + (col + col_offset + 0.5) * pixel_size_x, ...)
///
/// rather than from the window's own origin. The two differ by up to one ulp of
/// the double: enough, over millions of cells, to flip a handful of bilinear
/// samples and make a blocked ortho differ from the whole-grid one by one grey
/// level. Evaluating on the parent lattice makes the window reproduce the global
/// result bit for bit.
struct OrthoCellLattice {
    double origin_x = 0.0;  ///< the PARENT grid's outer top-left corner
    double origin_y = 0.0;
    int col_offset = 0;     ///< the window's first cell, in parent columns
    int row_offset = 0;
};

/// A rectangle of DECODED-image pixels: the part of a photograph a block reads.
struct ImageCropBox {
    int x0 = 0;
    int y0 = 0;
    int x1 = 0;  ///< exclusive
    int y1 = 0;  ///< exclusive
    bool empty() const { return x1 <= x0 || y1 <= y0; }
};

/// The decoded-pixel rectangle of `camera`'s photograph that the block window
/// `out_grid` can read, padded by `pad_pixels` on every side and clamped to the
/// decoded frame.
///
/// The box is the bounding box of the projections of the window's ground
/// footprint, sampled on a `samples` x `samples` grid over the window at BOTH
/// `lowest_height` and `highest_height` (the DEM's valid range, in the PLANE
/// frame -- the same frame as the grid's x/y; the function maps each point
/// through plane_to_local itself, exactly as the rectifier does). It uses the
/// SAME projection the rectifier does (the camera's calibration and distortion,
/// plane_to_local, try_project_point), so a pixel the rectifier reads is inside
/// the box. The result is divided by `image_scale` to decoded pixels.
///
/// `decoded_width`/`decoded_height` are the size of the decoded frame the box is
/// clamped to; the caller knows them (it is about to fetch that frame) and the
/// camera's `image` pointer is not set yet at this point. Returns an empty box
/// when the frame is empty, the window is empty, or nothing projects; the caller
/// then falls back to the whole frame.
ImageCropBox camera_image_crop_box(const RasterGrid& out_grid, const OrthoCamera& camera,
                                   int decoded_width, int decoded_height, double lowest_height,
                                   double highest_height, int samples, int pad_pixels);

/// The valid height range of the DEM, so a caller rectifying many cameras over
/// the same surface does not rescan it once per camera (a block-wise run would
/// otherwise walk the whole DEM, blocks x cameras times). Compute it with
/// surface_height_range() and pass it to orthorectify().
struct OrthoSurfaceRange {
    double lowest = 0.0;
    double highest = 0.0;
};

/// A max-height pyramid of the DEM: the occlusion march's skip index.
///
/// sample_dem returns a convex combination of the VALID heights among the four
/// nodes around a query point, so its value never exceeds the tallest valid
/// node there. Level 0 stores exactly that four-node maximum for each node
/// position (c0, r0) -- `-inf` where none of the four is valid -- and level L
/// stores the max of its 2x2 children, so block (c, r) at level L covers every
/// floor()-ed node column in [c*2^L, (c+1)*2^L) and row likewise. A march
/// sample whose `pz + tolerance` is at least a block's maximum plus a rounding
/// margin is therefore guaranteed unblocked, and so is every later sample that
/// stays inside that block (the ray's height only rises when it climbs).
///
/// Build it ONCE per DEM with build_occlusion_max_pyramid() and pass it to
/// every orthorectify()/project_surface_point() over that surface, exactly as
/// OrthoSurfaceRange is passed. A null pointer disables the skip and gives the
/// original per-sample march, which is the reference the skip is verified
/// against byte for byte.
struct OcclusionMaxPyramid {
    int width = 0;   ///< the DEM's width (level 0 width)
    int height = 0;  ///< the DEM's height

    bool empty() const { return levels.empty(); }
    int level_count() const { return static_cast<int>(levels.size()); }

    int level_width(int level) const {
        return level_widths[static_cast<std::size_t>(level)];
    }
    int level_height(int level) const {
        return level_heights[static_cast<std::size_t>(level)];
    }
    float at(int level, int col, int row) const {
        return levels[static_cast<std::size_t>(level)]
                     [static_cast<std::size_t>(row) *
                          static_cast<std::size_t>(level_width(level)) +
                      static_cast<std::size_t>(col)];
    }

    std::vector<int> level_widths;
    std::vector<int> level_heights;
    std::vector<std::vector<float>> levels;  ///< levels[L] row-major, wL*hL floats
};

/// Build the OcclusionMaxPyramid for `dem`. `nodata` is the DEM's missing-value
/// marker, the same one sample_dem() is given.
OcclusionMaxPyramid build_occlusion_max_pyramid(const GeoRaster<float>& dem, float nodata);

/// The DEM's per-cell SUPPORT mask, so the ortho is not produced over surface
/// that was extrapolated beyond the measured area rather than measured or
/// interpolated inside it.
///
/// A DEM built with `interpolation="enabled"` fills the holes inside the
/// cameras' ground footprints. A hole the measured surface surrounds (a roof,
/// water, a shadow) is interpolated INSIDE the measured area and is supported:
/// the ortho rectifies onto it normally. A cell beyond the measured area's
/// convex hull is a near-flat extrapolation of the terrain, and rectifying a
/// photograph onto it is what produces the wavy, unsupported border. The mask
/// says which cells are supported (1: measured, or interpolated inside the
/// measured area) and which are not (0: extrapolated beyond it); a cell with
/// support 0 is left invalid unless the DEM itself was built with extrapolation
/// enabled, where the user explicitly asked for the surface to be carried past
/// the last measurement.
struct OrthoSupport {
    /// width*height cells, 1 = measured or interpolated inside the measured
    /// area, 0 = extrapolated beyond it. Empty means every valid cell is
    /// supported (an old project, or a source with no fill), so nothing is
    /// gated.
    const std::vector<std::uint8_t>* mask = nullptr;
    /// True when the DEM was built with interpolation "extrapolated": an
    /// unsupported cell is still coloured.
    bool allow_unsupported = false;
};

/// Rectify `camera` over `out_grid`. `dem` is sampled at output cell centres;
/// `dem_nodata` marks missing samples. Cells whose ray is blocked by the DEM by
/// more than `occlusion_tolerance` metres are left invalid.
///
/// With `crop` (the default) the tile is allocated over its footprint only; see
/// camera_footprint_bounds(). `crop == false` allocates the full output grid and
/// is the reference behaviour the crop is verified against byte for byte.
///
/// `surface_range`, when given, is the DEM's own valid height range: the routine
/// uses it instead of scanning `dem` for the footprint clip and the occlusion
/// march's ceiling. The values must be the true min/max of the valid samples
/// (a narrower range clips the footprint or stops the march early).
///
/// `lattice`, when given, says `out_grid` is a window on a larger grid: cell
/// centres are then evaluated on the parent lattice (see OrthoCellLattice), which
/// is what makes a block reproduce the whole grid's cells bit for bit.
///
/// `support`, when given, gates the output on the DEM's support mask: a cell
/// whose DEM sample was extrapolated beyond the measured area is left invalid
/// unless `support->allow_unsupported` is set (see OrthoSupport).
///
/// `occlusion`, when given, is the DEM's max-height pyramid (see
/// OcclusionMaxPyramid): the march then skips over stretches of terrain the
/// climbing ray is already above instead of sampling every step. The output is
/// byte-identical to the null-pointer march; only the cost changes.
OrthoTile orthorectify(const GeoRaster<float>& dem, float dem_nodata,
                       const RasterGrid& out_grid, const OrthoCamera& camera,
                       int camera_index, double occlusion_tolerance, bool crop = true,
                       const OrthoSurfaceRange* surface_range = nullptr,
                       const OrthoCellLattice* lattice = nullptr,
                       const OrthoSupport* support = nullptr,
                       const OcclusionMaxPyramid* occlusion = nullptr);

// -- surface-point projection ------------------------------------------------
//
// The rectifier's visibility test, exposed so a caller that samples the SAME
// surface point in several cameras (the affine colour model) can reuse exactly
// the test the mosaic applies per cell instead of an approximation of it.

/// Where one 3-D surface point lands in one camera, with the rectifier's
/// visibility verdict.
struct SurfaceSample {
    double u = 0.0;      ///< continuous pixel coords; 0.5 = first pixel centre
    double v = 0.0;
    double score = 0.0;  ///< cos(view vs vertical) * border taper, in (0, 1]

    /// Colour of the photograph at (u, v), bilinear, edges clamped. `u`/`v` are
    /// full-resolution sensor coordinates; `scale` is the camera's
    /// OrthoCamera::image_scale (full-resolution pixels per decoded pixel), so
    /// a reduced-resolution decode is read at the right place.
    void sample_colour(const Image& image, double scale, std::uint8_t out[3]) const;
};

/// Project the plane-frame surface point `p` into `camera` and report where it
/// lands, WITHOUT reading colour. Returns false when the camera cannot see it:
/// behind the camera, outside the image, occluded by the DEM by more than
/// `occlusion_tolerance` metres (the same march orthorectify() runs), or seen
/// below the same surface-incidence stretch limit orthorectify() applies (the
/// view direction against the local DEM normal, cosine at least 1/4).
///
/// `surface_range` bounds the occlusion march; pass the DEM's own valid range
/// (the value orthorectify() would take from `surface_range`). `occlusion`, when
/// given, is the DEM's max-height pyramid and enables the same skip the
/// rectifier uses (see OcclusionMaxPyramid); the verdict is unchanged.
bool project_surface_point(const GeoRaster<float>& dem, float dem_nodata,
                           const OrthoCamera& camera, double occlusion_tolerance,
                           const Eigen::Vector3d& p, const OrthoSurfaceRange& surface_range,
                           SurfaceSample& out,
                           const OcclusionMaxPyramid* occlusion = nullptr);

// -- test-only cost accounting ----------------------------------------------
// The occlusion march's cost is invisible in a tile's contents: a 4x-finer
// output grid must not multiply the DEM samples per output cell, but the tile
// looks the same either way. These accessors expose a process-wide counter so
// a test can assert the bound. They are not part of the production contract.

/// DEM samples taken by occlusion marches since the last reset (all threads).
std::uint64_t occlusion_sample_count();

/// Zero the counter. Call before the run being measured.
void reset_occlusion_sample_count();

/// Where the cells of the tiles rectified since the last reset ended up (all
/// threads). Diagnostics for the per-block log line of BuildOrthomosaic: they say
/// which test dropped the cells a camera was asked to colour, i.e. where the
/// time of a rectification goes. Every cell of every tile is counted once, in
/// the first category that applies.
struct OrthoCellCounts {
    std::uint64_t cells = 0;        ///< cells evaluated (the tiles' areas)
    std::uint64_t no_ground = 0;    ///< no DEM height, or an unsupported DEM cell
    std::uint64_t grazing = 0;      ///< dropped by the direction-only incidence pre-filter
    std::uint64_t off_image = 0;    ///< projected outside the photograph (or not at all)
    std::uint64_t hidden = 0;       ///< hidden by the mesh
    std::uint64_t occluded = 0;     ///< blocked by the DEM along the ray
    std::uint64_t stretched = 0;    ///< dropped by the incidence against the surface normal
    std::uint64_t valid = 0;        ///< coloured
    std::uint64_t march_samples = 0;  ///< DEM samples the occlusion marches took
};

/// The counts since the last reset.
OrthoCellCounts ortho_cell_counts();

/// Test-only: true (the default) projects a cell into the photograph before the
/// occlusion march, false marches first as the rectifier used to. The two give
/// byte-identical tiles; only the number of marches differs.
void set_project_before_march_for_test(bool project_first);

/// Zero the counts.
void reset_ortho_cell_counts();

/// Colour reads that landed OUTSIDE the camera's image crop since the last
/// reset (all threads). A read outside the crop is clamped to the crop's edge,
/// exactly as a read outside the whole image is clamped to the image's edge, so
/// it is a silent wrong colour rather than a crash. With a correct crop box
/// (padded past every pixel the block can read) this stays 0; a non-zero value
/// means the box was too small. The full-image path (origin 0, whole frame)
/// never counts, because a read at the image edge is not a crop miss.
std::uint64_t out_of_crop_read_count();

/// Zero the out-of-crop counter. Call before the run being measured.
void reset_out_of_crop_read_count();

}  // namespace alphashape::ortho
