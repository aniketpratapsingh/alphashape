#pragma once

/// @file grid_text.hpp
/// @brief Plain grid exports of an elevation raster: ESRI ASCII grid (.asc),
/// ESRI BIL float32 with a .hdr header, and an "x y z" point text file.
///
/// A cell is "no data" when it equals the nodata sentinel or is not finite; ASC
/// and BIL write the sentinel for it, the point file omits the row.

#include <string>

#include "model/raster/geo_raster.hpp"

namespace alphashape {

/// ESRI ASCII grid: ncols/nrows/xllcorner/yllcorner/cellsize/NODATA_value header
/// (dx/dy instead of cellsize when the cells are not square), then one text row
/// per raster row, north first. Values use `digits` significant digits (9
/// round-trips a float).
void write_asc_grid(const std::string& path, const GeoRaster<float>& raster, float nodata,
                    int digits = 9);

/// ESRI BIL: little-endian float32 rows north first at `path`, and the header
/// (BYTEORDER, LAYOUT, NROWS, NCOLS, ULXMAP/ULYMAP of the top-left cell CENTRE,
/// XDIM/YDIM, NODATA) at the same stem with the extension `.hdr`.
void write_bil_grid(const std::string& path, const GeoRaster<float>& raster, float nodata);

/// One "x y z" line per valid cell, x/y at the cell centre.
void write_xyz_points(const std::string& path, const GeoRaster<float>& raster, float nodata,
                      int digits = 9);

}  // namespace alphashape
