#pragma once

/// @file reproject.hpp
/// @brief Inverse-mapped raster reprojection between two coordinate systems.
///
///
/// The mapping is driven from the TARGET grid, never from the source: for every
/// target pixel centre the source coordinate is found by an inverse CRS
/// transform, and the source raster is resampled there. Driving from the source
/// would leave target pixels without a sample wherever the projection stretches.
///
/// Cost. A CRS transform is expensive, so the source coordinate is evaluated
/// exactly only on a COARSE LATTICE of target pixels and bilinearly interpolated
/// in between. The spacing starts at `kLatticeStep` (16 px) and is halved until
/// the interpolation error over the raster is at most `kMaxLatticeError` (0.1 px
/// in the source), measured at probe points against exact transforms.
///
/// Pixel-is-area. `RasterGrid::origin_*` is the outer CORNER of pixel (0, 0) and
/// a sample sits at the pixel CENTRE. The target extent is the transformed,
/// DENSIFIED source boundary (21 points per edge), not just its four corners.
///
/// Resampling. Floats (DEMs) are bilinear and nodata-aware: out-of-bounds,
/// `nodata_in` and non-finite taps carry no weight, the rest renormalise, and a
/// cell below `kMinValidWeight` is `nodata_out`. Every source CHANNEL is sampled
/// separately, so a multi-channel float raster keeps its channels. 8-bit rasters
/// are ALWAYS nearest: a blended colour was never photographed. An identical CRS
/// yields a bit-identical copy with no PROJ call and no arithmetic; a same-CRS
/// re-cell keeps the source corner (see `resample_grid`).
///
/// Domain limits. The lattice is a lattice of one plane: a source that STRADDLES
/// the antimeridian needs its `+over`-style handling in the transform, because
/// the extent is a single box and a wrap would fold far-east samples onto the
/// west edge (refused points become nodata rather than a wrong wrap). Near a
/// pole the inverse transform is singular at the pole itself; target cells whose
/// centres the transform refuses are written as nodata. Both are out of scope
/// for the aerial/regional rasters this engine produces, and are why the lattice
/// error probe measures the mapping rather than assuming a global affinity.

#include <cstdint>

#include <cstdint>
#include <functional>
#include <memory>

#include "model/crs/coordinate_system.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape {

/// How source samples are combined into a target cell.
enum class Resampling {
    Nearest,   ///< the nearest source pixel centre, no mixing (u8 imagery)
    Bilinear,  ///< nodata-aware bilinear (float DEMs)
    /// Catmull-Rom cubic over a 4x4 neighbourhood, clamped to the neighbourhood's
    /// own value range (no overshoot at a step edge). Wherever the full 4x4 is not
    /// available (raster border, nodata, transparent ortho cells) the cell falls
    /// back to nodata-aware bilinear.
    Cubic,
};

/// The lattice spacing the refinement starts from, in target pixels.
inline constexpr int kLatticeStep = 16;
/// The largest acceptable source-coordinate error of the lattice, in source
/// pixels, before the spacing is halved.
inline constexpr double kMaxLatticeError = 0.1;
/// Bilinear taps whose total weight falls below this leave the cell nodata.
inline constexpr double kMinValidWeight = 0.5;

struct ReprojectOptions {
    /// Target cell size in TARGET CRS units. 0 (default) derives it from the
    /// source GSD measured at the raster centre.
    double resolution = 0.0;
    /// Resampling for float rasters. 8-bit rasters always use nearest.
    Resampling resampling = Resampling::Bilinear;
    /// Source sentinel meaning "no measurement" (float rasters).
    float nodata_in = -32767.0F;
    /// Written where a target cell has no usable source sample.
    float nodata_out = -32767.0F;
    /// 0 (default) refines from `kLatticeStep`; 1 is the exact per-pixel
    /// mapping; any other positive value pins that spacing.
    int lattice_step = 0;
    /// Opt-in: let 8-bit rasters use `resampling` (bilinear / cubic) instead of
    /// the always-nearest default. A 4-channel raster is treated as RGBA and
    /// blended on PREMULTIPLIED alpha, so a transparent cell never bleeds its
    /// (meaningless) colour into an opaque neighbour. Off keeps the historical
    /// nearest-only behaviour byte for byte.
    bool blend_u8 = false;
};

/// The target grid for reprojecting `src` from `src_crs` into `dst_crs`: the
/// extent of the transformed, densified source boundary, its origin snapped
/// outward to a whole multiple of the cell, and a cell of `resolution`
/// (0 = the source GSD measured at the raster centre, so a geographic target
/// gets degrees and a projected one metres).
///
/// @throws ValueError when a CRS is unset/local (nothing to transform between),
///         when the transform does not cover the raster, or when no usable cell
///         size can be measured. @throws Error when PROJ is unavailable.
RasterGrid suggest_grid(const RasterGrid& src, const crs::CoordinateSystem& src_crs,
                        const crs::CoordinateSystem& dst_crs, double resolution = 0.0);

/// The target grid for a RE-CELL inside one coordinate system: the source's own
/// north-west corner is kept, and the grid is sized to cover the source extent
/// at `cell`. A same-CRS resample is a pure affine mapping, so snapping the
/// origin to a multiple of `cell` (as `suggest_grid` must for a reprojection)
/// would only shift a real georeference by up to one cell and leave a blank
/// border row or column. `cell <= 0` or a cell equal to the source's returns
/// the source grid itself.
///
/// @throws ValueError when the source grid is empty or has a non-positive cell.
RasterGrid resample_grid(const RasterGrid& src, double cell);

/// Reproject a float raster into `target` (a grid in `dst_crs`, normally from
/// `suggest_grid`) and resample it there. `src` must be non-empty and its data
/// must match the grid. An identical CRS with an identical grid returns a
/// bit-identical copy.
GeoRaster<float> reproject(const GeoRaster<float>& src, const crs::CoordinateSystem& src_crs,
                           const crs::CoordinateSystem& dst_crs, const RasterGrid& target,
                           const ReprojectOptions& options = {});

/// Reproject an 8-bit raster (an orthomosaic: 1, 3 or 4 channels) with nearest
/// resampling. Cells the source does not cover are written as zeroes, which for
/// the RGBA orthomosaic is exactly "no observation" (alpha 0).
GeoRaster<std::uint8_t> reproject(const GeoRaster<std::uint8_t>& src,
                                  const crs::CoordinateSystem& src_crs,
                                  const crs::CoordinateSystem& dst_crs,
                                  const RasterGrid& target,
                                  const ReprojectOptions& options = {});

/// Reads a window of an 8-bit source raster: fills `out` with `w` x `h` pixels of
/// `channels` samples whose top-left source pixel is (x0, y0); pixels outside the
/// source grid read as zero. A TiledRasterStore's `read_window` is one.
using U8WindowReader = std::function<void(int x0, int y0, int w, int h, std::uint8_t* out)>;

/// The 8-bit nearest-neighbour `reproject` above, produced a band of target rows
/// at a time from a windowed source instead of from a whole in-memory raster.
/// Every target pixel gets the same source pixel the whole-raster function gives
/// it: the bands are the same 256-row bands, each with its own lattice of exact
/// transforms, and the same per-pixel fallback; only the source reads differ.
/// Memory is one band of output plus the bookkeeping for one band's pixels (and
/// 512 x 512-pixel source blocks), whatever the size of the grids.
///
/// Rows should be requested in ascending order for the cheapest access (a band is
/// computed once and kept until a row beyond it is asked for), but any order is
/// correct. `options` is read for `lattice_step` only: 8-bit output is always
/// nearest here.
class ReprojectU8Stream {
public:
    /// @throws ValueError for an empty source or target grid or a CRS pair that
    ///         cannot be related; Error without PROJ.
    ReprojectU8Stream(const RasterGrid& src_grid, int channels, U8WindowReader read_source,
                      const crs::CoordinateSystem& src_crs, const crs::CoordinateSystem& dst_crs,
                      const RasterGrid& target, const ReprojectOptions& options = {});
    ~ReprojectU8Stream();
    ReprojectU8Stream(const ReprojectU8Stream&) = delete;
    ReprojectU8Stream& operator=(const ReprojectU8Stream&) = delete;

    const RasterGrid& target() const;

    /// Fills `out` with target rows [row0, row0 + rows): `rows` x target width x
    /// channels samples, full-width rows. The range must lie inside the target.
    void read_rows(int row0, int rows, std::uint8_t* out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace alphashape
