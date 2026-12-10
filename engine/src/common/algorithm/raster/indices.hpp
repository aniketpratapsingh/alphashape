#pragma once

// Vegetation and water indices as named presets over the raster calculator.
//
// Each preset is a documented expression over 1-based band references, so a
// caller can either evaluate the preset directly or read its expression and
// adapt it. The band arguments are the caller's choice: a multispectral TIFF
// stores its bands in whatever order the sensor wrote them, so the preset
// names the physical band (NIR, Red, ...) and the caller maps it to a band
// index.
//
//   NDVI   (NIR - Red) / (NIR + Red)
//   GNDVI  (NIR - Green) / (NIR + Green)
//   NDRE   (NIR - RedEdge) / (NIR + RedEdge)
//   EVI    G * (NIR - Red) / (NIR + C1*Red - C2*Blue + L)
//          with G = 2.5, C1 = 6, C2 = 7.5, L = 1 by default
//   SAVI   (1 + L) * (NIR - Red) / (NIR + Red + L) with L = 0.5 by default
//
// The EVI and SAVI constants are inputs, not baked in, because the published
// values are tuned per sensor and per scene.

#include <string>
#include <vector>

#include "model/raster/geo_raster.hpp"

namespace alphashape {

/// The names of the built-in indices, in documentation order.
std::vector<std::string> index_names();

/// The expression of a built-in index (case-insensitive name), with the
/// default constants substituted. Throws ValueError listing the valid names
/// for an unknown one.
std::string index_expression(const std::string& name);

/// The band arguments an index needs, in the order its expression expects
/// them: e.g. NDVI is {"NIR", "Red"}. Empty for an unknown name.
std::vector<std::string> index_bands(const std::string& name);

/// The EVI/SAVI constants, so a caller can override the published defaults.
struct IndexConstants {
    double g = 2.5;   ///< EVI gain
    double c1 = 6.0;  ///< EVI red coefficient
    double c2 = 7.5;  ///< EVI blue coefficient
    double l = 1.0;   ///< EVI/SAVI soil adjustment
};

/// The expression of `name` with `constants` substituted (EVI and SAVI only;
/// the others ignore them). Throws ValueError for an unknown name.
std::string index_expression(const std::string& name, const IndexConstants& constants);

/// Evaluates a built-in index over `bands`, which are the planes named by
/// index_bands(name) in that order. The result is on `grid`; a cell whose
/// denominator is zero is NaN (nodata).
GeoRaster<float> evaluate_index(const std::string& name,
                                const std::vector<const GeoRaster<float>*>& bands,
                                const RasterGrid& grid);

}  // namespace alphashape
