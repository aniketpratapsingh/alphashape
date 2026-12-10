#pragma once

// Multiband raster ingest: a TIFF with 1 to 8 samples per pixel, read into one
// float plane per band on a shared georeferenced grid.
//
// This is the input side of the raster calculator and the vegetation indices.
// It is deliberately narrower than a general TIFF reader:
//
//   * 1 to 8 bands, stored chunky (PLANARCONFIG_CONTIG). A planar-separate
//     file is rejected with an error that names the limitation, because
//     silently reading only the first plane would be worse than refusing.
//   * 8-, 16- or 32-bit integer samples, or 32-bit IEEE float. Every sample is
//     widened to float without rescaling, so a 16-bit DN keeps its DN value and
//     a float reflectance keeps its reflectance.
//   * The georeferencing tags (ModelPixelScale / ModelTiepoint) are read when
//     present; a file without them is treated as a unit-pixel grid at the
//     origin, which is what a plain image TIFF means.
//
// The planes share one RasterGrid and each has channels == 1, so a caller can
// index a band with the same (col, row) it uses for any other raster.

#include <string>
#include <vector>

#include "model/raster/geo_raster.hpp"

namespace alphashape {

/// A multiband raster: `bands` float planes on one grid.
struct BandImage {
    int bands = 1;
    /// Bits per stored sample (8, 16 or 32). Kept so a consumer can tell a DN
    /// raster from a reflectance raster without guessing.
    int bits = 8;
    /// One single-channel plane per band, all on the same grid.
    std::vector<GeoRaster<float>> planes;

    bool empty() const { return planes.empty() || planes.front().empty(); }
    int width() const { return planes.empty() ? 0 : planes.front().grid.width; }
    int height() const { return planes.empty() ? 0 : planes.front().grid.height; }
    const RasterGrid& grid() const { return planes.front().grid; }
};

/// The header of a multiband TIFF, without decoding any pixels. Used to decide
/// whether a camera's photograph is a multiband source before paying for a full
/// read.
struct BandImageInfo {
    int bands = 0;
    int bits = 0;
    int width = 0;
    int height = 0;
    bool is_float = false;
};

/// Reads the header of `path`. Throws ProjectIOError under the same conditions
/// as read_band_image (it validates the same layout).
BandImageInfo read_band_image_info(const std::string& path);

/// Reads `path` as a BandImage.
/// @throws ProjectIOError for a file that is not a readable TIFF, a
///         planar-separate layout, an unsupported sample type, or a band count
///         outside 1..8.
BandImage read_band_image(const std::string& path);

}  // namespace alphashape
