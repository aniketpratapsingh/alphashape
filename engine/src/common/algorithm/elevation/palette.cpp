#include "common/algorithm/elevation/palette.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>

#include "base/utils/error.hpp"
#include "common/algorithm/elevation/dem_queries.hpp"

namespace alphashape::elevation {
namespace {

constexpr double kDegreesToRadians = 0.017453292519943295769236907684886;

struct NamedRamp {
    const char* name;
    std::vector<RampStop> stops;
};

const std::vector<NamedRamp>& ramps() {
    static const std::vector<NamedRamp> table = {
        {"terrain",
         {{0.00, {38, 90, 60}},
          {0.20, {70, 140, 70}},
          {0.40, {190, 190, 120}},
          {0.60, {150, 110, 70}},
          {0.80, {140, 130, 125}},
          {1.00, {255, 255, 255}}}},
        {"grey", {{0.0, {0, 0, 0}}, {1.0, {255, 255, 255}}}},
        {"viridis",
         {{0.00, {68, 1, 84}},
          {0.25, {59, 82, 139}},
          {0.50, {33, 145, 140}},
          {0.75, {94, 201, 98}},
          {1.00, {253, 231, 37}}}},
        {"spectral",
         {{0.00, {158, 1, 66}},
          {0.25, {244, 109, 67}},
          {0.50, {255, 255, 191}},
          {0.75, {102, 194, 165}},
          {1.00, {94, 79, 162}}}},
        {"elevation",
         {{0.00, {30, 60, 160}},
          {0.17, {40, 170, 220}},
          {0.34, {60, 180, 90}},
          {0.50, {230, 220, 70}},
          {0.67, {240, 150, 40}},
          {0.84, {200, 40, 30}},
          {1.00, {255, 255, 255}}}},
    };
    return table;
}

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

std::uint8_t to_byte(double value) {
    return static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0, 255.0)));
}

}  // namespace

std::vector<std::string> palette_names() {
    std::vector<std::string> names;
    for (const NamedRamp& ramp : ramps()) {
        names.emplace_back(ramp.name);
    }
    return names;
}

std::vector<RampStop> palette_stops(const std::string& name) {
    const std::string key = lower(name);
    for (const NamedRamp& ramp : ramps()) {
        if (key == ramp.name) {
            return ramp.stops;
        }
    }
    std::string valid;
    for (const NamedRamp& ramp : ramps()) {
        valid += (valid.empty() ? "" : ", ");
        valid += ramp.name;
    }
    throw ValueError("unknown palette \"" + name + "\" (valid: " + valid + ")");
}

Rgb ramp_colour(const std::vector<RampStop>& stops, double t) {
    if (stops.empty()) {
        throw ValueError("ramp has no stops");
    }
    if (!(t > stops.front().t)) {
        return stops.front().colour;
    }
    if (t >= stops.back().t) {
        return stops.back().colour;
    }
    std::size_t hi = 1;
    while (hi < stops.size() && stops[hi].t < t) {
        ++hi;
    }
    const RampStop& a = stops[hi - 1];
    const RampStop& b = stops[hi];
    const double span = b.t - a.t;
    const double f = span > 0.0 ? (t - a.t) / span : 0.0;
    Rgb out{};
    for (std::size_t c = 0; c < 3; ++c) {
        out[c] = to_byte(static_cast<double>(a.colour[c]) +
                         f * (static_cast<double>(b.colour[c]) - static_cast<double>(a.colour[c])));
    }
    return out;
}

std::vector<Rgb> build_lut(const std::vector<RampStop>& stops, int entries) {
    if (entries < 2) {
        throw ValueError("a LUT needs at least two entries");
    }
    std::vector<Rgb> lut(static_cast<std::size_t>(entries));
    for (int i = 0; i < entries; ++i) {
        lut[static_cast<std::size_t>(i)] =
            ramp_colour(stops, static_cast<double>(i) / static_cast<double>(entries - 1));
    }
    return lut;
}

std::vector<Rgb> parse_lut_text(const std::string& text) {
    std::vector<Rgb> lut;
    std::istringstream stream(text);
    std::string line;
    int line_number = 0;
    while (std::getline(stream, line)) {
        ++line_number;
        std::replace(line.begin(), line.end(), ',', ' ');
        std::replace(line.begin(), line.end(), '\t', ' ');
        std::replace(line.begin(), line.end(), '\r', ' ');
        std::istringstream fields(line);
        std::string first;
        if (!(fields >> first) || first[0] == '#') {
            continue;
        }
        std::istringstream restart(line);
        Rgb colour{};
        for (std::size_t c = 0; c < 3; ++c) {
            long value = -1;
            std::string token;
            if (!(restart >> token)) {
                throw ValueError("LUT line " + std::to_string(line_number) +
                                 ": expected three integers 0-255");
            }
            try {
                std::size_t used = 0;
                value = std::stol(token, &used);
                if (used != token.size()) {
                    value = -1;
                }
            } catch (const std::exception&) {
                value = -1;
            }
            if (value < 0 || value > 255) {
                throw ValueError("LUT line " + std::to_string(line_number) + ": \"" + token +
                                 "\" is not an integer in 0-255");
            }
            colour[c] = static_cast<std::uint8_t>(value);
        }
        std::string extra;
        if (restart >> extra) {
            throw ValueError("LUT line " + std::to_string(line_number) +
                             ": more than three values");
        }
        lut.push_back(colour);
    }
    if (lut.size() < 2) {
        throw ValueError("a LUT needs at least two colours");
    }
    return lut;
}

std::vector<Rgb> read_lut_file(const std::string& path) {
    std::ifstream file(path);
    if (!file) {
        throw Error("cannot open LUT file " + path);
    }
    std::ostringstream content;
    content << file.rdbuf();
    return parse_lut_text(content.str());
}

double hillshade_value(double dzdx, double dzdy, double azimuth_deg, double altitude_deg,
                       double z_factor) {
    const double zenith = (90.0 - altitude_deg) * kDegreesToRadians;
    const double gx = dzdx * z_factor;
    const double gy = dzdy * z_factor;
    const double slope = std::atan(std::hypot(gx, gy));
    // Aspect as the downslope bearing from north; a flat cell has none and the
    // aspect term vanishes with sin(slope) = 0.
    const double aspect = std::atan2(-gx, -gy);
    const double azimuth = azimuth_deg * kDegreesToRadians;
    const double shade = std::cos(zenith) * std::cos(slope) +
                         std::sin(zenith) * std::sin(slope) * std::cos(azimuth - aspect);
    return std::clamp(shade, 0.0, 1.0);
}

GeoRaster<std::uint8_t> render_dem_rgba(const Elevation& dem, const PaletteOptions& options) {
    if (!std::isfinite(options.min_height) || !std::isfinite(options.max_height) ||
        !std::isfinite(options.azimuth_deg) || !std::isfinite(options.altitude_deg) ||
        !std::isfinite(options.z_factor)) {
        throw ValueError("palette options must be finite numbers");
    }
    if (!(options.hillshade_strength >= 0.0 && options.hillshade_strength <= 1.0)) {
        throw ValueError("hillshade_strength must be within [0, 1]");
    }
    std::vector<Rgb> lut;
    if (!options.lut.empty()) {
        if (options.lut.size() < 2) {
            throw ValueError("a LUT needs at least two colours");
        }
        lut = options.lut;
    } else {
        lut = build_lut(palette_stops(options.name), 256);
    }
    if (options.reverse) {
        std::reverse(lut.begin(), lut.end());
    }

    GeoRaster<std::uint8_t> out;
    out.grid = dem.full_raster().grid;
    out.channels = 4;
    const std::size_t cells = static_cast<std::size_t>(dem.full_raster().grid.width) *
                              static_cast<std::size_t>(dem.full_raster().grid.height);
    if (dem.full_raster().data.size() != cells) {
        return out;
    }
    out.data.assign(cells * 4U, 0U);

    double lo = options.min_height;
    double hi = options.max_height;
    if (!(hi > lo)) {
        lo = std::numeric_limits<double>::infinity();
        hi = -lo;
        for (const float v : dem.full_raster().data) {
            if (v != dem.nodata && !std::isnan(v)) {
                lo = std::min(lo, static_cast<double>(v));
                hi = std::max(hi, static_cast<double>(v));
            }
        }
    }
    const double range = hi - lo;
    const double top = static_cast<double>(lut.size() - 1);
    const int width = dem.full_raster().grid.width;
    const int height = dem.full_raster().grid.height;
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            if (!dem_cell_valid(dem, col, row)) {
                continue;
            }
            const double t =
                range > 0.0 ? (static_cast<double>(dem.full_raster().at(col, row)) - lo) / range : 0.0;
            // Linear interpolation between adjacent LUT entries.
            const double pos = std::clamp(t, 0.0, 1.0) * top;
            const std::size_t i0 = static_cast<std::size_t>(std::floor(pos));
            const std::size_t i1 = std::min(i0 + 1U, lut.size() - 1U);
            const double f = pos - static_cast<double>(i0);
            double factor = 1.0;
            if (options.hillshade) {
                const std::optional<DemGradient> g = horn_gradient(dem, col, row);
                const double shade = g ? hillshade_value(g->dzdx, g->dzdy, options.azimuth_deg,
                                                         options.altitude_deg, options.z_factor)
                                       : 1.0;
                factor = 1.0 - options.hillshade_strength + options.hillshade_strength * shade;
            }
            const std::size_t o =
                (static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                 static_cast<std::size_t>(col)) * 4U;
            for (std::size_t c = 0; c < 3; ++c) {
                const double mixed = static_cast<double>(lut[i0][c]) +
                                     f * (static_cast<double>(lut[i1][c]) -
                                          static_cast<double>(lut[i0][c]));
                out.data[o + c] = to_byte(mixed * factor);
            }
            out.data[o + 3] = 255U;
        }
    }
    return out;
}

}  // namespace alphashape::elevation
