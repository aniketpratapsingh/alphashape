#include "common/algorithm/raster/raster_transform.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/elevation/palette.hpp"
#include "common/algorithm/raster/indices.hpp"
#include "common/algorithm/raster/raster_calculator.hpp"

namespace alphashape {
namespace {

std::string lower(const std::string& text) {
    std::string out = text;
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

/// The planes the expression sees, after applying `band_map`. A reference past
/// the source's band count is an error, not a silent NaN: the caller asked for
/// a band that is not there.
std::vector<const GeoRaster<float>*> mapped_bands(const BandImage& source,
                                                  const std::vector<int>& band_map) {
    std::vector<const GeoRaster<float>*> bands;
    const int count = source.bands;
    if (band_map.empty()) {
        bands.reserve(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            bands.push_back(&source.planes[static_cast<std::size_t>(i)]);
        }
        return bands;
    }
    bands.reserve(band_map.size());
    for (const int band : band_map) {
        if (band < 1 || band > count) {
            throw ValueError("RasterTransform: band " + std::to_string(band) +
                             " is outside the source's 1.." + std::to_string(count) + " bands");
        }
        bands.push_back(&source.planes[static_cast<std::size_t>(band - 1)]);
    }
    return bands;
}

std::string expression_for(const RasterTransformOptions& options) {
    if (!options.expression.empty()) {
        return options.expression;
    }
    if (!options.index_name.empty()) {
        return index_expression(options.index_name);
    }
    throw ValueError("RasterTransform: an index transform needs an expression or an index name");
}

/// The valid cells' value range, used when the caller did not give one.
void valid_range(const GeoRaster<float>& raster, double* lo, double* hi) {
    *lo = std::numeric_limits<double>::infinity();
    *hi = -*lo;
    for (const float v : raster.data) {
        if (std::isfinite(v)) {
            *lo = std::min(*lo, static_cast<double>(v));
            *hi = std::max(*hi, static_cast<double>(v));
        }
    }
    if (!(*hi > *lo)) {
        *lo = 0.0;
        *hi = 1.0;
    }
}

std::uint8_t to_byte(double value) {
    if (!std::isfinite(value)) {
        return 0;
    }
    return static_cast<std::uint8_t>(std::clamp(std::lround(value), 0L, 255L));
}

/// A band value scaled to 0..255 by the source's own bit depth, so a 16-bit
/// DN raster displays sensibly and an 8-bit one is unchanged.
std::uint8_t band_to_byte(float value, int bits) {
    if (!std::isfinite(value)) {
        return 0;
    }
    const double scale = bits >= 16 ? 65535.0 : 255.0;
    return to_byte(static_cast<double>(value) * 255.0 / scale);
}

}  // namespace

RasterTransformType parse_raster_transform(const std::string& name) {
    const std::string key = lower(name);
    if (key.empty() || key == "none") {
        return RasterTransformType::None;
    }
    if (key == "index") {
        return RasterTransformType::Index;
    }
    if (key == "pseudocolour" || key == "pseudocolor") {
        return RasterTransformType::Pseudocolour;
    }
    if (key == "falsecolour" || key == "falsecolor") {
        return RasterTransformType::FalseColour;
    }
    throw ValueError("RasterTransform: unknown transform '" + name +
                     "'; valid names are none, index, pseudocolour, falsecolour");
}

const char* raster_transform_name(RasterTransformType type) {
    switch (type) {
        case RasterTransformType::None:
            return "none";
        case RasterTransformType::Index:
            return "index";
        case RasterTransformType::Pseudocolour:
            return "pseudocolour";
        case RasterTransformType::FalseColour:
            return "falsecolour";
    }
    return "none";
}

GeoRaster<float> transform_to_index(const BandImage& source, const RasterTransformOptions& options) {
    if (source.empty()) {
        throw ValueError("RasterTransform: the source raster is empty");
    }
    if (options.type == RasterTransformType::None) {
        return source.planes.front();
    }
    if (options.type == RasterTransformType::FalseColour) {
        throw ValueError("RasterTransform: falsecolour produces an RGBA raster, not an index");
    }
    const std::vector<const GeoRaster<float>*> bands = mapped_bands(source, options.band_map);
    return evaluate_raster_expression(expression_for(options), bands, source.grid());
}

GeoRaster<std::uint8_t> transform_to_rgba(const BandImage& source,
                                          const RasterTransformOptions& options) {
    if (source.empty()) {
        throw ValueError("RasterTransform: the source raster is empty");
    }
    const RasterGrid grid = source.grid();
    const std::size_t cells =
        static_cast<std::size_t>(grid.width) * static_cast<std::size_t>(grid.height);
    GeoRaster<std::uint8_t> out;
    out.grid = grid;
    out.channels = 4;
    out.data.assign(cells * 4U, 0U);

    if (options.type == RasterTransformType::None) {
        // Copy the first three bands as RGB (a single-band source becomes
        // grey), alpha 255 where the cell is finite.
        const int bands = std::min(source.bands, 3);
        for (int row = 0; row < grid.height; ++row) {
            for (int col = 0; col < grid.width; ++col) {
                const std::size_t o =
                    (static_cast<std::size_t>(row) * static_cast<std::size_t>(grid.width) +
                     static_cast<std::size_t>(col)) * 4U;
                bool valid = true;
                for (int band = 0; band < bands; ++band) {
                    const float v = source.planes[static_cast<std::size_t>(band)].at(col, row);
                    valid = valid && std::isfinite(v);
                    out.data[o + static_cast<std::size_t>(band)] =
                        band_to_byte(v, source.bits);
                }
                if (bands == 1) {
                    out.data[o + 1U] = out.data[o];
                    out.data[o + 2U] = out.data[o];
                }
                out.data[o + 3U] = valid ? 255U : 0U;
            }
        }
        return out;
    }

    if (options.type == RasterTransformType::FalseColour) {
        const int count = source.bands;
        for (const int band : {options.nir_band, options.red_band, options.green_band}) {
            if (band < 1 || band > count) {
                throw ValueError("RasterTransform: falsecolour band " + std::to_string(band) +
                                 " is outside the source's 1.." + std::to_string(count) +
                                 " bands");
            }
        }
        const GeoRaster<float>& nir = source.planes[static_cast<std::size_t>(options.nir_band - 1)];
        const GeoRaster<float>& red = source.planes[static_cast<std::size_t>(options.red_band - 1)];
        const GeoRaster<float>& green =
            source.planes[static_cast<std::size_t>(options.green_band - 1)];
        for (int row = 0; row < grid.height; ++row) {
            for (int col = 0; col < grid.width; ++col) {
                const std::size_t o =
                    (static_cast<std::size_t>(row) * static_cast<std::size_t>(grid.width) +
                     static_cast<std::size_t>(col)) * 4U;
                const float n = nir.at(col, row);
                const float r = red.at(col, row);
                const float g = green.at(col, row);
                const bool valid = std::isfinite(n) && std::isfinite(r) && std::isfinite(g);
                out.data[o] = band_to_byte(n, source.bits);
                out.data[o + 1U] = band_to_byte(r, source.bits);
                out.data[o + 2U] = band_to_byte(g, source.bits);
                out.data[o + 3U] = valid ? 255U : 0U;
            }
        }
        return out;
    }

    // index / pseudocolour: evaluate, then map to grey or through the palette.
    const GeoRaster<float> index = transform_to_index(source, options);
    double lo = options.min_value;
    double hi = options.max_value;
    if (!(hi > lo)) {
        valid_range(index, &lo, &hi);
    }
    const double range = hi - lo;

    if (options.type == RasterTransformType::Index) {
        for (int row = 0; row < grid.height; ++row) {
            for (int col = 0; col < grid.width; ++col) {
                const std::size_t o =
                    (static_cast<std::size_t>(row) * static_cast<std::size_t>(grid.width) +
                     static_cast<std::size_t>(col)) * 4U;
                const float v = index.at(col, row);
                if (!std::isfinite(v)) {
                    continue;
                }
                const double t = range > 0.0 ? (static_cast<double>(v) - lo) / range : 0.0;
                const std::uint8_t grey = to_byte(std::clamp(t, 0.0, 1.0) * 255.0);
                out.data[o] = grey;
                out.data[o + 1U] = grey;
                out.data[o + 2U] = grey;
                out.data[o + 3U] = 255U;
            }
        }
        return out;
    }

    std::vector<elevation::Rgb> lut = elevation::build_lut(
        elevation::palette_stops(options.palette), 256);
    if (options.reverse_palette) {
        std::reverse(lut.begin(), lut.end());
    }
    const double top = static_cast<double>(lut.size() - 1);
    for (int row = 0; row < grid.height; ++row) {
        for (int col = 0; col < grid.width; ++col) {
            const std::size_t o =
                (static_cast<std::size_t>(row) * static_cast<std::size_t>(grid.width) +
                 static_cast<std::size_t>(col)) * 4U;
            const float v = index.at(col, row);
            if (!std::isfinite(v)) {
                continue;
            }
            const double t = range > 0.0 ? (static_cast<double>(v) - lo) / range : 0.0;
            const double pos = std::clamp(t, 0.0, 1.0) * top;
            const std::size_t i0 = static_cast<std::size_t>(std::floor(pos));
            const std::size_t i1 = std::min(i0 + 1U, lut.size() - 1U);
            const double f = pos - static_cast<double>(i0);
            for (std::size_t c = 0; c < 3; ++c) {
                const double mixed = static_cast<double>(lut[i0][c]) +
                                     f * (static_cast<double>(lut[i1][c]) -
                                          static_cast<double>(lut[i0][c]));
                out.data[o + c] = to_byte(mixed);
            }
            out.data[o + 3U] = 255U;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Text form (chunk meta)
// ---------------------------------------------------------------------------

namespace {

/// A double in a form that round-trips exactly and never contains a separator.
std::string format_double(double value) {
    std::ostringstream out;
    out.precision(17);
    out << value;
    return out.str();
}

double parse_double_field(const std::string& text, const char* what) {
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0' || !std::isfinite(value)) {
        throw ValueError(std::string("RasterTransform: ") + what + " has a bad number '" +
                         text + "'");
    }
    return value;
}

int parse_int_field(const std::string& text, const char* what) {
    char* end = nullptr;
    const long value = std::strtol(text.c_str(), &end, 10);
    if (end == text.c_str() || *end != '\0') {
        throw ValueError(std::string("RasterTransform: ") + what + " has a bad integer '" +
                         text + "'");
    }
    if (value < static_cast<long>(std::numeric_limits<int>::min()) ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        throw ValueError(std::string("RasterTransform: ") + what + " is out of range");
    }
    return static_cast<int>(value);
}

/// Splits "key=value" fields separated by ';'. A field with no '=' is an error.
std::vector<std::pair<std::string, std::string>> split_fields(const std::string& text) {
    std::vector<std::pair<std::string, std::string>> fields;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t end = text.find(';', start);
        const std::string field =
            text.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (!field.empty()) {
            const std::size_t eq = field.find('=');
            if (eq == std::string::npos) {
                throw ValueError("RasterTransform: malformed field '" + field + "'");
            }
            fields.emplace_back(field.substr(0, eq), field.substr(eq + 1));
        }
        if (end == std::string::npos) {
            break;
        }
        start = end + 1;
    }
    return fields;
}

}  // namespace

std::string serialize_raster_transform(const RasterTransformOptions& options) {
    // A `none` transform is the absence of a transform: the chunk meta stores
    // an empty value for it, and parse_raster_transform_text("") reads it back
    // as the default. Keeping the two in step means a round trip through the
    // meta is lossless and a chunk with no transform writes no key.
    if (options.type == RasterTransformType::None) {
        return std::string{};
    }
    std::ostringstream out;
    out << "type=" << raster_transform_name(options.type);
    if (!options.expression.empty()) {
        out << ";expression=" << options.expression;
    }
    if (!options.index_name.empty()) {
        out << ";index=" << options.index_name;
    }
    if (!options.band_map.empty()) {
        out << ";bands=";
        for (std::size_t i = 0; i < options.band_map.size(); ++i) {
            if (i != 0) {
                out << ',';
            }
            out << options.band_map[i];
        }
    }
    out << ";min=" << format_double(options.min_value);
    out << ";max=" << format_double(options.max_value);
    out << ";palette=" << options.palette;
    out << ";reverse=" << (options.reverse_palette ? 1 : 0);
    out << ";nir=" << options.nir_band;
    out << ";red=" << options.red_band;
    out << ";green=" << options.green_band;
    return out.str();
}

RasterTransformOptions parse_raster_transform_text(const std::string& text) {
    RasterTransformOptions options;
    if (text.empty()) {
        return options;
    }
    for (const auto& [key, value] : split_fields(text)) {
        if (key == "type") {
            options.type = parse_raster_transform(value);
        } else if (key == "expression") {
            options.expression = value;
        } else if (key == "index") {
            options.index_name = value;
        } else if (key == "bands") {
            options.band_map.clear();
            std::size_t start = 0;
            while (start <= value.size()) {
                const std::size_t end = value.find(',', start);
                const std::string part =
                    value.substr(start, end == std::string::npos ? std::string::npos
                                                                 : end - start);
                if (!part.empty()) {
                    options.band_map.push_back(parse_int_field(part, "band"));
                }
                if (end == std::string::npos) {
                    break;
                }
                start = end + 1;
            }
        } else if (key == "min") {
            options.min_value = parse_double_field(value, "min");
        } else if (key == "max") {
            options.max_value = parse_double_field(value, "max");
        } else if (key == "palette") {
            options.palette = value;
        } else if (key == "reverse") {
            options.reverse_palette = parse_int_field(value, "reverse") != 0;
        } else if (key == "nir") {
            options.nir_band = parse_int_field(value, "nir");
        } else if (key == "red") {
            options.red_band = parse_int_field(value, "red");
        } else if (key == "green") {
            options.green_band = parse_int_field(value, "green");
        }
        // Unknown keys are ignored so a newer writer's extra field does not
        // break an older reader.
    }
    return options;
}

}  // namespace alphashape
