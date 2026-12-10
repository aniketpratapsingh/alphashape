#pragma once

// Raster transform types layered on the calculator: turn a multiband raster
// into a displayable or analysable product.
//
//   none          pass the source through unchanged (the default)
//   index         evaluate an expression (or a named index) and normalise the
//                 result to 0..1 over a value range
//   pseudocolour  apply a named palette (elevation/palette) to an index raster
//   falsecolour   NIR -> R, Red -> G, Green -> B, the standard CIR composite
//
// Every transform is opt-in: `none` returns the source untouched, so a caller
// that does not ask for a transform gets byte-identical output.

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "model/raster/band_image.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape {

enum class RasterTransformType { None, Index, Pseudocolour, FalseColour };

/// Parses a transform name ("none", "index", "pseudocolour", "falsecolour";
/// case-insensitive). Throws ValueError on anything else.
RasterTransformType parse_raster_transform(const std::string& name);

/// The name of a transform, for diagnostics.
const char* raster_transform_name(RasterTransformType type);

struct RasterTransformOptions {
    RasterTransformType type = RasterTransformType::None;
    /// The calculator expression for `index`/`pseudocolour`. Empty selects
    /// `index_name` instead.
    std::string expression;
    /// A built-in index name (see indices.hpp) when `expression` is empty.
    std::string index_name;
    /// The band each 1-based reference maps to in the source raster. Empty
    /// means identity (B1 = band 1). A reference past the end of this list, or
    /// past the source's band count, is an error.
    std::vector<int> band_map;
    /// The value range normalised to 0..1 for `index`. When `max <= min` the
    /// valid cells' own range is used.
    double min_value = 0.0;
    double max_value = 0.0;
    /// The palette for `pseudocolour` (a name from elevation/palette).
    std::string palette = "viridis";
    bool reverse_palette = false;
    /// The band indices (1-based) for `falsecolour`: NIR, Red, Green.
    int nir_band = 1;
    int red_band = 2;
    int green_band = 3;
};

/// The float index raster a transform produces (index/pseudocolour), or the
/// source's first plane for `none`. Throws ValueError for a bad expression, a
/// band reference outside the source, or an unknown index/palette.
GeoRaster<float> transform_to_index(const BandImage& source, const RasterTransformOptions& options);

/// The 8-bit RGBA raster a transform produces: `pseudocolour` maps the index
/// through the palette, `falsecolour` builds the CIR composite, `index`
/// normalises to grey, and `none` copies the first three bands as RGB.
GeoRaster<std::uint8_t> transform_to_rgba(const BandImage& source,
                                          const RasterTransformOptions& options);

/// The chunk-meta key that stores a chunk's default raster transform. A task
/// that leaves its own transform parameter at its default consults this key, so
/// a caller can set the transform once and have every export honour it. Absent
/// or empty means "no transform", which keeps the default outputs unchanged.
inline constexpr const char* kMetaRasterTransform = "raster/transform";

/// Serialises a transform to a compact single-line text form, the value stored
/// under kMetaRasterTransform. The calculator expression grammar cannot contain
/// ';' or '=', so those are safe field separators. The inverse is
/// parse_raster_transform_text.
std::string serialize_raster_transform(const RasterTransformOptions& options);

/// Parses the text form serialize_raster_transform writes. An empty string
/// yields the default (type none). Throws ValueError on a malformed field.
RasterTransformOptions parse_raster_transform_text(const std::string& text);

}  // namespace alphashape
