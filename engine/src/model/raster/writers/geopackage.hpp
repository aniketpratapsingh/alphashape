#pragma once

/// @file geopackage.hpp
/// @brief GeoPackage 1.3 tile writer: a raster tile pyramid in a `tiles` table
/// with the gpkg_spatial_ref_sys / gpkg_contents / gpkg_tile_matrix_set /
/// gpkg_tile_matrix metadata tables. Needs a build with SQLite3.

#include <string>

#include "model/raster/writers/tile_pyramid.hpp"

namespace alphashape {

/// True when this build can write SQLite containers (GeoPackage, MBTiles).
bool sqlite_tile_writers_available();

struct GeoPackageOptions {
    /// Name of the tile table and its gpkg_contents row.
    std::string table_name = "tiles";
    /// gpkg_contents.identifier (unique); the table name when empty.
    std::string identifier;
    std::string description;
    /// Definition written to gpkg_spatial_ref_sys for a Source pyramid's CRS
    /// (WKT, from the raster's coordinate system); "undefined" when empty. The
    /// global profiles carry their own standard definitions.
    std::string srs_wkt;
};

/// Runs `produce` and stores every tile in a new GeoPackage at `path` (an
/// existing file is replaced). tile_row counts from the top of the matrix.
/// @throws ValueError for a bad table name; Error without SQLite;
///         ProjectIOError when the database cannot be written.
PyramidInfo write_geopackage(const std::string& path, const PyramidProducer& produce,
                             const GeoPackageOptions& options = {});

}  // namespace alphashape
