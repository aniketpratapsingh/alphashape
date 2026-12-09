#pragma once

/// @file kmz.hpp
/// @brief KMZ super-overlay writer: a zip holding `doc.kml`, one `GroundOverlay`
/// per tile and `NetworkLink`s that load the next zoom level when a tile is
/// viewed closely (Region / Lod driven).

#include <string>

#include "model/raster/writers/tile_pyramid.hpp"

namespace alphashape {

struct KmzOptions {
    std::string name = "Orthomosaic";
    /// How many zoom levels one KML document carries inline before the next
    /// level is reached through NetworkLinks (>= 1). 1 gives one document per
    /// tile; a larger value trades fewer files for bigger documents.
    int folder_depth = 1;
};

/// Runs `produce` (a Mercator or geodetic imagery pyramid) and writes the KMZ at
/// `path`. The tile images live at `{z}/{x}/{y}.png|jpg`; documents that start a
/// NetworkLink chain at `{z}/{x}/{y}.kml`.
/// @throws ValueError for a Source pyramid, an elevation pyramid or a bad
///         folder_depth; ProjectIOError when the archive cannot be written.
PyramidInfo write_kmz(const std::string& path, const PyramidProducer& produce,
                      const KmzOptions& options = {});

}  // namespace alphashape
