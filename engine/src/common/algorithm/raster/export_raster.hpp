#pragma once

// Unified raster export and import.
//
// One entry point writes an elevation raster or an orthomosaic in any of the
// formats the engine's writers support, and one reads a raster file or tile
// container back into a chunk asset. The task adapters (ExportRaster /
// ImportRaster) are thin: they read parameters into the option structs below
// and call these functions.
//
// Export formats (inferred from the path extension when `format` is empty):
//   tif/tiff  GeoTIFF (float for elevation, RGBA/RGB for an orthomosaic)
//   cog       Cloud-Optimized GeoTIFF
//   gpkg      GeoPackage tile pyramid
//   mbtiles   MBTiles tile pyramid (Web Mercator only)
//   kmz       KMZ super-overlay (imagery only)
//   xyz/tms   an XYZ or TMS tile directory
//   asc/bil   ESRI ASCII grid / BIL float32 (elevation only)
//   contours  GeoJSON contour lines (elevation only)
//   png/jpg/bmp  a plain image (elevation is coloured through a palette)
//
// The export reuses the existing writers (model/raster/geotiff.hpp and
// model/raster/writers/*) and the reprojection/transform layer
// (elevation/transform_raster.hpp); it does not reimplement any of them.
//
// Split-in-blocks writes one file per block, named "<stem>_<row>_<col><ext>",
// and the blocks exactly partition the raster (no overlap, no gap). A region
// window and a boundary clip are applied through the transform layer before
// writing, so every format sees the same cropped raster.

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "common/algorithm/elevation/transform_raster.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape {

class Chunk;

namespace raster {

/// Which product an export or import concerns.
enum class RasterKind { Elevation, Orthomosaic };

/// Everything one export needs. The defaults reproduce the historical
/// GeoTIFF export of ExportDem / ExportOrthomosaic.
struct RasterExportOptions {
    std::string path;    ///< destination file or directory
    std::string format;  ///< empty = infer from the path extension

    // -- CRS / grid ---------------------------------------------------------
    int epsg = 0;              ///< target EPSG; 0 keeps the raster's own CRS
    double resolution = 0.0;   ///< target cell size; 0 keeps the source GSD
    /// Output window {min_x, min_y, max_x, max_y} in the target CRS.
    std::optional<std::array<double, 4>> region;
    /// Cut polygon rings in the target CRS; a cell is kept when its centre is
    /// inside any ring. Empty = no cut.
    std::vector<elevation::CutRing> boundary;

    // -- GeoTIFF layout -----------------------------------------------------
    bool tiled = true;
    int tile_size = 256;
    std::string compression;  ///< none, deflate, lzw, jpeg; empty = Deflate
    int jpeg_quality = 90;
    bool cog = false;
    int overview_levels = 0;
    bool bigtiff = false;
    int vertical_epsg = 0;
    bool world_file = false;
    bool kml = false;  ///< also write a sibling .kml GroundOverlay

    // -- Imagery ------------------------------------------------------------
    bool alpha = true;            ///< orthomosaic: RGBA (false = RGB, nodata black)
    bool white_background = false;  ///< transparent cells become opaque white

    // -- Elevation ----------------------------------------------------------
    float nodata = -32767.0F;       ///< sentinel written for unmeasured cells
    float source_nodata = -32767.0F;  ///< the source raster's own sentinel
    std::string palette;  ///< empty = none; a built-in name or "file:<path>"
    /// A raster transform in the text form Chunk.raster_transform stores (see
    /// raster_transform.hpp). Empty = none, which keeps the historical output.
    /// An `index`/`pseudocolour` transform turns an elevation export into an
    /// 8-bit image; `falsecolour` needs a multiband source and is rejected on
    /// the single-band elevation and RGBA orthomosaic rasters.
    std::string transform;

    // -- Split in blocks ----------------------------------------------------
    int block_width = 0;   ///< 0 = no split
    int block_height = 0;  ///< 0 = no split

    // -- Tile formats -------------------------------------------------------
    std::string global_profile;  ///< mercator, geodetic, source; empty = default
    int tile_levels = 6;
    int max_zoom = -1;
    std::string tile_format = "png";  ///< png or jpeg
    std::string tile_scheme = "xyz";  ///< xyz or tms
    bool save_scheme = true;          ///< write scheme.json / tilemapresource.xml
    std::string layer_name = "tiles";
    int folder_depth = 1;

    // -- Contours -----------------------------------------------------------
    double contour_interval = 10.0;
    double contour_base = 0.0;
    double contour_tolerance = 0.0;
    int text_digits = 9;
};

/// The format name an export resolves to: `format` lower-cased when set, else
/// inferred from the path extension. Throws ValueError for an unknown format.
std::string resolve_export_format(const std::string& path, const std::string& format);

/// True when `format` is a tile container (gpkg, mbtiles, kmz, xyz, tms).
bool is_tile_format(const std::string& format);

/// Writes `elevation` (single-band float) in `options.format`.
void export_elevation(const GeoRaster<float>& elevation, const CRS& crs,
                      const RasterExportOptions& options);

/// Writes `orthomosaic` (RGBA) in `options.format`.
void export_orthomosaic(const GeoRaster<std::uint8_t>& orthomosaic, const CRS& crs,
                        const RasterExportOptions& options);

// ---------------------------------------------------------------------------
// Import
// ---------------------------------------------------------------------------

struct RasterImportOptions {
    std::string path;
    std::string format;  ///< empty = infer from the path extension
    /// Which asset to create. Auto-detected from the file when the format is
    /// GeoTIFF (float = elevation, 8-bit = orthomosaic); a tile container
    /// carries its own kind.
    RasterKind kind = RasterKind::Elevation;
    bool kind_explicit = false;
    std::string label;
};

/// Reads a raster file or tile container into a new asset on `chunk` and
/// returns its id. GeoTIFF/COG read directly; a tile container is mosaicked at
/// its highest zoom level into a raster in the container's own CRS.
/// @throws ValueError for an unknown format or an unreadable file.
std::int32_t import_raster(Chunk& chunk, const RasterImportOptions& options);

}  // namespace raster
}  // namespace alphashape
