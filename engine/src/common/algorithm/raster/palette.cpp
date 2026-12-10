#include "common/algorithm/raster/palette.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "base/utils/error.hpp"

namespace alphashape::raster {
namespace {

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

std::uint8_t clamp_byte(double v) {
    if (!(v > 0.0)) {
        return 0;
    }
    if (v >= 255.0) {
        return 255;
    }
    return static_cast<std::uint8_t>(std::lround(v));
}

Palette builtin(const std::string& name) {
    Palette p;
    p.normalize = true;
    if (name == "grayscale" || name == "grey" || name == "gray") {
        p.stops = {{0.0, 0, 0, 0, 255}, {1.0, 255, 255, 255, 255}};
        return p;
    }
    if (name == "terrain") {
        p.stops = {
            {0.00, 0, 0, 128, 255},     {0.20, 0, 128, 255, 255}, {0.40, 0, 200, 0, 255},
            {0.60, 255, 255, 0, 255},   {0.80, 160, 100, 40, 255}, {1.00, 255, 255, 255, 255},
        };
        return p;
    }
    if (name == "viridis") {
        p.stops = {
            {0.00, 68, 1, 84, 255},    {0.25, 59, 82, 139, 255},  {0.50, 33, 145, 140, 255},
            {0.75, 94, 201, 98, 255},  {1.00, 253, 231, 37, 255},
        };
        return p;
    }
    throw ValueError("palette: unknown built-in '" + name +
                     "'; use grayscale, terrain, viridis or file:<path>");
}

Palette from_file(const std::string& path) {
    std::ifstream in(path);
    if (!in.good()) {
        throw ValueError("palette: cannot read '" + path + "'");
    }
    Palette p;
    std::string line;
    int line_number = 0;
    while (std::getline(in, line)) {
        ++line_number;
        const std::size_t hash = line.find('#');
        if (hash != std::string::npos) {
            line.erase(hash);
        }
        std::istringstream row(line);
        double value = 0.0;
        if (!(row >> value)) {
            continue;  // blank or comment-only line
        }
        double r = 0.0, g = 0.0, b = 0.0, a = 255.0;
        if (!(row >> r >> g >> b)) {
            throw ValueError("palette: '" + path + "' line " + std::to_string(line_number) +
                             " needs 'value r g b [a]'");
        }
        row >> a;  // optional
        if (!std::isfinite(value)) {
            throw ValueError("palette: '" + path + "' line " + std::to_string(line_number) +
                             " has a non-finite value");
        }
        p.stops.push_back({value, clamp_byte(r), clamp_byte(g), clamp_byte(b), clamp_byte(a)});
    }
    if (p.stops.empty()) {
        throw ValueError("palette: '" + path + "' has no stops");
    }
    std::sort(p.stops.begin(), p.stops.end(),
              [](const PaletteStop& x, const PaletteStop& y) { return x.value < y.value; });
    return p;
}

}  // namespace

Palette parse_palette(const std::string& spec) {
    const std::string text = lower(spec);
    if (text.rfind("file:", 0) == 0) {
        return from_file(spec.substr(5));
    }
    return builtin(text);
}

GeoRaster<std::uint8_t> apply_palette(const GeoRaster<float>& dem, const Palette& palette,
                                      float nodata) {
    if (palette.empty()) {
        throw ValueError("palette: the palette has no stops");
    }
    if (dem.channels != 1) {
        throw ValueError("palette: the elevation raster must be single-band");
    }
    GeoRaster<std::uint8_t> out;
    out.grid = dem.grid;
    out.channels = 4;
    out.data.assign(static_cast<std::size_t>(dem.grid.width) *
                        static_cast<std::size_t>(dem.grid.height) * 4U,
                    0);
    const std::vector<PaletteStop>& stops = palette.stops;
    double lo = stops.front().value;
    double hi = stops.back().value;
    if (palette.normalize) {
        // Built-in palettes span 0..1: rescale the data to its own range.
        double data_lo = 0.0;
        double data_hi = 0.0;
        bool seen = false;
        for (const float h : dem.data) {
            if (!std::isfinite(h) || h == nodata) {
                continue;
            }
            if (!seen) {
                data_lo = data_hi = static_cast<double>(h);
                seen = true;
            } else {
                data_lo = std::min(data_lo, static_cast<double>(h));
                data_hi = std::max(data_hi, static_cast<double>(h));
            }
        }
        lo = data_lo;
        hi = data_hi;
    }
    const double span = hi - lo;
    for (std::size_t i = 0; i < dem.data.size(); ++i) {
        const float h = dem.data[i];
        std::uint8_t* px = &out.data[i * 4U];
        if (!std::isfinite(h) || h == nodata) {
            continue;  // transparent
        }
        // Normalise the height into [0, 1] over the palette's own range, then
        // find the bracketing stops and interpolate.
        const double t = span > 0.0 ? (static_cast<double>(h) - lo) / span : 0.0;
        const double clamped = std::clamp(t, 0.0, 1.0);
        const double target = palette.normalize ? clamped : lo + clamped * span;
        std::size_t k = 0;
        while (k + 1 < stops.size() && stops[k + 1].value < target) {
            ++k;
        }
        const PaletteStop& a = stops[k];
        const PaletteStop& b = stops[std::min(k + 1, stops.size() - 1)];
        const double local = b.value > a.value ? (target - a.value) / (b.value - a.value) : 0.0;
        px[0] = clamp_byte(a.r + (b.r - a.r) * local);
        px[1] = clamp_byte(a.g + (b.g - a.g) * local);
        px[2] = clamp_byte(a.b + (b.b - a.b) * local);
        px[3] = clamp_byte(a.a + (b.a - a.a) * local);
    }
    return out;
}

}  // namespace alphashape::raster
