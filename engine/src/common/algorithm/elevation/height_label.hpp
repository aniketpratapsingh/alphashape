#pragma once

// Vertical reference of a DEM / point-cloud export: how the file is labelled
// (ellipsoidal or a named vertical datum) and the opt-in conversion from
// ellipsoidal to orthometric heights through a geoid model.
//
// Heights the engine builds are ellipsoidal (see model/crs/height_reference.hpp).
// Labelling is metadata only. Conversion changes the written heights: each
// height h becomes H = h - N, with N the geoid undulation at the point. The
// geoid comes from either
//   * an EPSG vertical CRS (`vertical_crs` = "EPSG:5773", "EGM96", ...), through
//     PROJ's own compound pipeline, so the grid is found exactly as every other
//     PROJ transformation finds it (PROJ_DATA / proj-data), or
//   * a geoid grid file (`geoid_grid` = path of a single-band float32 GeoTIFF of
//     undulations, the format model/crs/geoid.hpp reads).
// A grid that cannot be found, or a point outside a grid's coverage, is an
// error; N = 0 is never assumed.

#include <memory>
#include <optional>
#include <string>

#include <Eigen/Core>

#include "common/core/types.hpp"
#include "model/crs/coordinate_system.hpp"
#include "model/crs/height_reference.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape::elevation {

using crs::HeightLabel;

/// The label for heights written in `written`, the CRS the file declares.
///
/// * a horizontal CRS (projected, geographic): ellipsoidal heights (WGS 84
///   gets GeoTIFF's own "WGS 84 ellipsoid" vertical CS, any other datum a
///   user-defined one named in the citation);
/// * a compound CRS: its own vertical CRS, with the EPSG code when it has one;
/// * the local frame or an unset CRS: no label (nothing to refer heights to);
/// * `converted`, when set, wins: the heights were converted to that datum.
///
/// A vertical datum attached to a chunk CRS is deliberately ignored: it applies
/// to reference data, not to the heights the pipeline produces.
HeightLabel label_heights(const CRS& written, const crs::VerticalCrs* converted = nullptr);

#if defined(ALPHASHAPE_USE_PROJ)
/// Same, for a CRS already in engine form.
HeightLabel label_heights(const crs::CoordinateSystem& written,
                          const crs::VerticalCrs* converted = nullptr);
#endif

/// What the user asked for: both empty means "no conversion".
struct HeightConversionRequest {
    /// "EPSG:5773", "5773", "EGM96", "EGM2008", or any proj.db vertical CRS name.
    std::string vertical_crs;
    /// Path of a geoid grid (GeoTIFF of undulations N in metres). With
    /// `vertical_crs` empty the datum is named after the file.
    std::string geoid_grid;

    bool requested() const { return !vertical_crs.empty() || !geoid_grid.empty(); }
};

/// An opened geoid model: undulation N at a longitude / latitude.
class HeightConverter {
public:
    /// @param task  names the calling task in messages ("ExportDem").
    /// @throws ValueError for text that is not a vertical CRS.
    /// @throws Error when the geoid grid cannot be found or opened (message
    ///         names the grid and how to supply it) and in a build without PROJ.
    static HeightConverter create(const HeightConversionRequest& request, const char* task);

    /// The datum the converted heights are in.
    const crs::VerticalCrs& vertical() const;

    /// Undulation N in metres at (lon, lat) degrees; nullopt outside the
    /// model's coverage.
    std::optional<double> undulation(double lon_deg, double lat_deg) const;

private:
    struct Impl;
    explicit HeightConverter(std::shared_ptr<const Impl> impl);
    std::shared_ptr<const Impl> impl_;
};

#if defined(ALPHASHAPE_USE_PROJ)

/// Convert the heights of `raster` (in `raster_crs`) from ellipsoidal to
/// orthometric in place. Cells equal to `nodata` or not finite are untouched.
/// N is evaluated on a lattice of at most about 129 x 129 nodes over the grid
/// and interpolated bilinearly (the geoid is smooth at that scale); a grid of
/// up to 129 cells per side is evaluated exactly at every cell.
/// @throws ValueError when the CRS has no geographic meaning (local frame,
///         geocentric); Error when a valid cell lies outside the geoid's coverage.
void convert_dem_heights(GeoRaster<float>& raster, const crs::CoordinateSystem& raster_crs,
                         float nodata, const HeightConverter& converter, const char* task);

/// Converts the height of single points, e.g. the vertices of a LAS export.
class PointHeightConverter {
public:
    /// `plane_crs` is the CRS the point coordinates are in.
    /// @throws ValueError when it is the local frame, unset or geocentric.
    PointHeightConverter(const crs::CoordinateSystem& plane_crs, HeightConverter converter,
                         const char* task);
    ~PointHeightConverter();
    PointHeightConverter(PointHeightConverter&&) noexcept;
    PointHeightConverter& operator=(PointHeightConverter&&) noexcept;

    /// `p` with its z converted. @throws Error outside the geoid's coverage.
    Eigen::Vector3d operator()(const Eigen::Vector3d& p) const;

    const HeightConverter& converter() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif  // ALPHASHAPE_USE_PROJ

}  // namespace alphashape::elevation
