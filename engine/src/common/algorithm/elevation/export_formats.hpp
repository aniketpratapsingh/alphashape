#pragma once

// The non-GeoTIFF export formats of ExportDem / ExportOrthomosaic.
//
// `format` defaults to "geotiff", which leaves both tasks exactly as they were;
// any other value routes the (already reprojected) raster here instead:
//
//   orthomosaic: gpkg, mbtiles, tiles (an XYZ/TMS directory tree), kmz
//   elevation:   gpkg, mbtiles, tiles (terrain-RGB PNG tiles), asc, bil, xyz
//                (an "x y z" text file), contours (GeoJSON LineStrings)
//
// The tile formats share one pyramid generator (model/raster/writers).

#include <cstdint>
#include <string>

#include "common/core/types.hpp"
#include "common/tasks/params.hpp"
#include "model/raster/geo_raster.hpp"
#include "model/raster/reproject.hpp"

namespace alphashape::elevation {

/// Declares `format` and the tile / contour parameters on an export task.
void declare_format_params(Params& params, bool elevation);

/// The value of `format`, lower-cased ("geotiff" when empty). Throws ValueError
/// when it names no format the task offers.
std::string selected_format(const Params& params, bool elevation, const char* task);

/// Writes an RGBA orthomosaic in a non-GeoTIFF format. `crs` is the CRS of
/// `raster` (the stored one, or the export target when one was requested).
void export_orthomosaic_format(const std::string& format, const std::string& path,
                               const GeoRaster<std::uint8_t>& raster, const CRS& crs,
                               const Params& params, const char* task);

/// The same for an orthomosaic that is read through `read_source` window by window
/// (a store-backed one, possibly through a reprojection) instead of held whole:
/// the tiles are cut and written a row of tiles at a time. The files carry the same
/// tiles and metadata as `export_orthomosaic_format` does for the same pixels.
void export_orthomosaic_format_streaming(const std::string& format, const std::string& path,
                                         const RasterGrid& grid,
                                         const U8WindowReader& read_source, const CRS& crs,
                                         const Params& params, const char* task);

/// Writes an elevation raster in a non-GeoTIFF format.
void export_elevation_format(const std::string& format, const std::string& path,
                             const GeoRaster<float>& raster, const CRS& crs, float nodata,
                             const Params& params, const char* task);

}  // namespace alphashape::elevation
