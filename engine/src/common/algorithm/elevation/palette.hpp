#pragma once

// DEM palettes: named colour ramps (and user-supplied lookup tables) that turn
// heights into RGB, optionally modulated by an analytical hillshade, for display
// and export.
//
// The ramps are our own control-point tables, interpolated linearly in RGB:
//   terrain   deep green -> green -> sand -> brown -> grey -> white
//   grey      black -> white
//   viridis   a perceptually ordered dark-purple -> blue -> green -> yellow ramp
//   spectral  a diverging red -> orange -> yellow -> green -> blue ramp
//   elevation blue -> cyan -> green -> yellow -> orange -> red -> white
// Hillshade follows Horn (1981), "Hill shading and the reflectance map",
// Proc. IEEE 69(1): the cosine of the angle between the surface normal and the
// light direction, from the Horn 3x3 gradient.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "common/core/chunk.hpp"

namespace alphashape::elevation {

using Rgb = std::array<std::uint8_t, 3>;

/// One control point of a ramp: position t in [0, 1] and its colour.
struct RampStop {
    double t = 0.0;
    Rgb colour{};
};

/// The names of the built-in ramps, in documentation order.
std::vector<std::string> palette_names();

/// The control points of a built-in ramp (case-insensitive name). Throws
/// ValueError listing the valid names for an unknown one.
std::vector<RampStop> palette_stops(const std::string& name);

/// Colour of a ramp at t (clamped to [0, 1]), linearly interpolated.
Rgb ramp_colour(const std::vector<RampStop>& stops, double t);

/// A lookup table of `entries` (>= 2) colours sampled evenly over [0, 1].
std::vector<Rgb> build_lut(const std::vector<RampStop>& stops, int entries = 256);

/// Reads a user LUT from text: one colour per line as three integers 0-255
/// separated by spaces, commas or tabs; blank lines and lines starting with '#'
/// are skipped. At least two colours are required; they are spread evenly over
/// [0, 1]. Throws ValueError (with the line number) for anything malformed and
/// Error when the file cannot be opened.
std::vector<Rgb> read_lut_file(const std::string& path);

/// Same parser over a string.
std::vector<Rgb> parse_lut_text(const std::string& text);

struct PaletteOptions {
    /// Built-in ramp name; ignored when `lut` is non-empty.
    std::string name = "terrain";
    /// A user LUT (see read_lut_file) that replaces the named ramp.
    std::vector<Rgb> lut;
    /// Height mapped to the low end of the ramp and to the high end. When
    /// `max_height <= min_height` the valid cells' range is used.
    double min_height = 0.0;
    double max_height = 0.0;
    /// Flip the ramp.
    bool reverse = false;
    /// Modulate the colours by a hillshade.
    bool hillshade = false;
    /// Light azimuth (degrees clockwise from north) and elevation above the
    /// horizon (degrees).
    double azimuth_deg = 315.0;
    double altitude_deg = 45.0;
    /// Vertical exaggeration applied to the gradient.
    double z_factor = 1.0;
    /// 0 = no shading effect, 1 = full multiply by the hillshade.
    double hillshade_strength = 0.7;
};

/// Hillshade intensity in [0, 1] for a surface gradient (height units per plane
/// unit; dzdx east, dzdy north) lit from the given azimuth and altitude.
double hillshade_value(double dzdx, double dzdy, double azimuth_deg, double altitude_deg,
                       double z_factor = 1.0);

/// Renders the DEM to an RGBA raster on the same grid (4 channels): the colour
/// at valid cells with alpha 255, and (0, 0, 0, 0) at nodata. Throws ValueError
/// for an unknown palette, a LUT with fewer than 2 entries, a non-finite option
/// or a hillshade strength outside [0, 1].
GeoRaster<std::uint8_t> render_dem_rgba(const Elevation& dem, const PaletteOptions& options);

}  // namespace alphashape::elevation
