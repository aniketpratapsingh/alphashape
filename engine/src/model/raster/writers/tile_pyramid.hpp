#pragma once

/// @file tile_pyramid.hpp
/// @brief Tile pyramid generator shared by the GeoPackage, MBTiles, XYZ and KMZ
/// writers.
///
/// A pyramid is a set of zoom levels over one tile matrix. Zoom 0 is the coarsest
/// matrix (one tile for the global profiles and for a source-CRS pyramid, two for
/// the geodetic one) and every zoom doubles the matrix in both directions. The
/// highest zoom written is the one whose cell is no coarser than the source
/// raster (or `TileOptions::max_zoom`); the levels below it are built by a 2x2
/// area average of the level above, so a tile at zoom z is exactly the mean of its
/// four children. Tile rows count from the TOP of the matrix (the XYZ / GeoPackage
/// convention); writers that need TMS rows flip them.
///
/// Imagery is an 8-bit RGBA raster: colours are averaged weighted by alpha, and a
/// tile with no opaque pixel is not written. An elevation raster is written as
/// "terrain RGB" PNG tiles (height = -10000 + 0.1 * (R*65536 + G*256 + B), alpha 0
/// for no data) because a PNG tile cannot hold a float; lossy JPEG would corrupt
/// the heights, so it is refused for elevation.
///
/// The global profiles reproject the source into Web Mercator (EPSG:3857) or
/// plate carree (EPSG:4326) with the reprojection engine (a build without PROJ can
/// only write the Source profile).

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "model/crs/coordinate_system.hpp"
#include "model/raster/geo_raster.hpp"
#include "model/raster/reproject.hpp"

namespace alphashape {

/// Which tile matrix the pyramid is cut on.
enum class TileProfile {
    Mercator,  ///< Web Mercator, EPSG:3857, 1 x 1 tiles at zoom 0
    Geodetic,  ///< EPSG:4326, 2 x 1 tiles at zoom 0 (each tile 180 x 180 degrees)
    Source,    ///< the raster's own CRS, anchored on its north-west corner
};

/// Pixel codec of the written tiles.
enum class TileFormat { Png, Jpeg };

/// Parses "mercator", "geodetic" or "source" (case-insensitive); ValueError on
/// anything else.
TileProfile parse_tile_profile(const std::string& name);
/// Parses "png" or "jpeg"/"jpg"; ValueError on anything else.
TileFormat parse_tile_format(const std::string& name);
/// "png" / "jpg": the file extension of a tile.
const char* tile_extension(TileFormat format);
/// "image/png" / "image/jpeg".
const char* tile_mime_type(TileFormat format);

struct TileOptions {
    TileProfile profile = TileProfile::Mercator;
    int tile_size = 256;  ///< 16..4096
    /// How many zoom levels are written, counted down from the highest one (the
    /// native resolution); clamped at zoom 0. 6 by default.
    int levels = 6;
    /// Highest zoom to write; -1 picks the first zoom whose cell is no coarser than
    /// the source. A lower value than the native one writes a coarser pyramid.
    int max_zoom = -1;
    TileFormat format = TileFormat::Png;
    int jpeg_quality = 85;  ///< 1..100, Jpeg only
};

/// The tile matrix: where it starts, how big a tile is at zoom 0 and how many
/// tiles zoom 0 holds. Origin is the top-left CORNER of the matrix.
struct TileScheme {
    TileProfile profile = TileProfile::Mercator;
    int epsg = 3857;
    double origin_x = 0.0;
    double origin_y = 0.0;
    double span0 = 0.0;  ///< edge of one tile at zoom 0, in CRS units
    int tile_size = 256;
    int matrix_width0 = 1;
    int matrix_height0 = 1;

    std::int64_t matrix_width(int z) const {
        return static_cast<std::int64_t>(matrix_width0) << z;
    }
    std::int64_t matrix_height(int z) const {
        return static_cast<std::int64_t>(matrix_height0) << z;
    }
    /// Edge of one tile at zoom z, in CRS units.
    double tile_span(int z) const { return span0 / static_cast<double>(1LL << z); }
    /// Cell size at zoom z, in CRS units.
    double pixel_size(int z) const { return tile_span(z) / static_cast<double>(tile_size); }
};

/// An axis-aligned box in a pyramid's CRS.
struct TileBounds {
    double min_x = 0.0, min_y = 0.0, max_x = 0.0, max_y = 0.0;
};

/// The box one tile covers.
TileBounds tile_bounds(const TileScheme& scheme, int z, int x, int y);

/// A box in a Web Mercator or geodetic CRS converted to longitude/latitude
/// degrees (analytic, no PROJ). ValueError for a Source pyramid.
TileBounds to_lon_lat(const TileScheme& scheme, const TileBounds& bounds);

/// The tiles one zoom level holds (a rectangle of the matrix; empty tiles inside
/// it are simply not written).
struct ZoomInfo {
    int z = 0;
    int tile_x0 = 0, tile_y0 = 0;  ///< first column / row (from the top)
    int tiles_x = 0, tiles_y = 0;
    std::int64_t tiles_written = 0;
};

struct PyramidInfo {
    TileScheme scheme;
    TileFormat format = TileFormat::Png;
    bool elevation = false;
    int min_zoom = 0;
    int max_zoom = 0;
    std::vector<ZoomInfo> zooms;  ///< ascending zoom
    /// Extent of the source data in the pyramid's CRS.
    TileBounds data_bounds;
    std::int64_t tiles_written = 0;
};

/// Receives one encoded tile: zoom, column, row (from the top) and the PNG/JPEG
/// bytes. Tiles arrive from the highest zoom downwards.
using TileSink = std::function<void(int z, int x, int y, const std::vector<std::uint8_t>& bytes)>;

/// A deferred pyramid: runs the generator against a sink and returns its summary.
/// The container writers take one so they can stream tiles as they are produced.
using PyramidProducer = std::function<PyramidInfo(const TileSink&)>;

/// Cuts an RGBA orthomosaic (4 channels) into tiles and hands each to `sink`.
/// `src_crs` is the raster's CRS; it is required for the global profiles and
/// ignored for Source. `src_epsg` labels a Source pyramid (0 = local frame).
/// @throws ValueError for a bad option, a raster that is not RGBA/empty, a global
///         profile without a CRS, or a pyramid too large to build; Error when the
///         build has no PROJ and a global profile needs a reprojection.
PyramidInfo write_tile_pyramid(const GeoRaster<std::uint8_t>& ortho,
                               const std::optional<crs::CoordinateSystem>& src_crs, int src_epsg,
                               const TileOptions& options, const TileSink& sink);

/// The same pyramid as the in-memory `write_tile_pyramid` above (identical tiles in
/// the identical order) for an RGBA orthomosaic that is read through `read_source`
/// instead of held whole: the highest zoom is produced and cut a row of tiles at a
/// time, and each coarser zoom is built from the finer one through a scratch file,
/// so memory stays at a few rows of tiles whatever the size of the raster.
/// `read_source` fills a window of the source (zero outside the grid).
PyramidInfo write_tile_pyramid_streaming(const RasterGrid& grid, const U8WindowReader& read_source,
                                         const std::optional<crs::CoordinateSystem>& src_crs,
                                         int src_epsg, const TileOptions& options,
                                         const TileSink& sink);

/// Cuts an elevation raster into terrain-RGB PNG tiles. Cells equal to `nodata`
/// (or not finite) are transparent.
PyramidInfo write_tile_pyramid(const GeoRaster<float>& dem, float nodata,
                               const std::optional<crs::CoordinateSystem>& src_crs, int src_epsg,
                               const TileOptions& options, const TileSink& sink);

/// Terrain-RGB encoding of one height: the packed 24-bit integer, clamped.
std::uint32_t terrain_rgb_encode(float height);
/// Inverse of terrain_rgb_encode.
float terrain_rgb_decode(std::uint32_t packed);

}  // namespace alphashape
