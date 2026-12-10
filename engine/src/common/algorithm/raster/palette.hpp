#pragma once

// Colour palettes for elevation rasters.
//
// A palette maps a height to an RGBA colour by linear interpolation between
// ordered stops. It is how a DEM becomes a coloured image (a PNG/JPEG export,
// or a GeoTIFF of RGBA) without a raster calculator: the caller names a
// built-in palette or points at a stop file.
//
// Built-in palettes:
//   grayscale  black -> white
//   terrain    deep blue -> green -> yellow -> brown -> white
//   viridis    the perceptually uniform blue -> green -> yellow ramp
//
// A stop file is one stop per line, "value r g b [a]" (a defaults to 255),
// blank lines and '#' comments ignored. Stops are sorted by value; a height
// below the first stop takes its colour, above the last takes the last.

#include <cstdint>
#include <string>
#include <vector>

#include "model/raster/geo_raster.hpp"

namespace alphashape::raster {

struct PaletteStop {
    double value = 0.0;
    std::uint8_t r = 0;
    std::uint8_t g = 0;
    std::uint8_t b = 0;
    std::uint8_t a = 255;
};

struct Palette {
    std::vector<PaletteStop> stops;  ///< sorted by value, at least one
    /// True for the built-in palettes, whose stops span 0..1: the data is
    /// rescaled to its own [min, max] before the stops are applied. False for a
    /// stop file, whose values are in the raster's own units.
    bool normalize = false;

    bool empty() const { return stops.empty(); }
};

/// Parse a palette spec: a built-in name (case-insensitive) or "file:<path>".
/// @throws ValueError for an unknown name, an unreadable file, or a file with
///         no usable stop.
Palette parse_palette(const std::string& spec);

/// Map every cell of `dem` to RGBA through `palette`. A cell equal to `nodata`
/// or not finite becomes fully transparent (0, 0, 0, 0).
GeoRaster<std::uint8_t> apply_palette(const GeoRaster<float>& dem, const Palette& palette,
                                      float nodata);

}  // namespace alphashape::raster
