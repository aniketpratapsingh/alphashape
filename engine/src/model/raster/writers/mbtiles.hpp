#pragma once

/// @file mbtiles.hpp
/// @brief MBTiles 1.3 tile writer: `metadata` and `tiles` tables with TMS rows
/// (row 0 at the bottom). Web Mercator pyramids only, as the specification
/// requires. Needs a build with SQLite3.

#include <string>

#include "model/raster/writers/tile_pyramid.hpp"

namespace alphashape {

struct MbtilesOptions {
    std::string name = "tiles";
    std::string description;
    std::string attribution;
    /// "baselayer" or "overlay".
    std::string type = "baselayer";
};

/// Runs `produce` and stores every tile in a new MBTiles file at `path` (an
/// existing file is replaced).
/// @throws ValueError for a pyramid that is not Web Mercator; Error without
///         SQLite; ProjectIOError when the database cannot be written.
PyramidInfo write_mbtiles(const std::string& path, const PyramidProducer& produce,
                          const MbtilesOptions& options = {});

}  // namespace alphashape
