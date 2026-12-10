#include "common/algorithm/raster/indices.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <string>
#include <vector>

#include "base/utils/error.hpp"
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

/// A constant formatted so it round-trips and reads naturally: 2.5 stays
/// "2.5", 6 stays "6".
std::string number_text(double value) {
    char buffer[40];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return buffer;
}

struct Preset {
    const char* name;
    std::vector<const char*> bands;
    /// The expression with the default constants; EVI and SAVI are rebuilt
    /// from the caller's constants instead.
    const char* expression;
};

const Preset kPresets[] = {
    {"NDVI", {"NIR", "Red"}, "(B1 - B2) / (B1 + B2)"},
    {"GNDVI", {"NIR", "Green"}, "(B1 - B2) / (B1 + B2)"},
    {"NDRE", {"NIR", "RedEdge"}, "(B1 - B2) / (B1 + B2)"},
    {"EVI", {"NIR", "Red", "Blue"}, "2.5 * (B1 - B2) / (B1 + 6 * B2 - 7.5 * B3 + 1)"},
    {"SAVI", {"NIR", "Red"}, "1.5 * (B1 - B2) / (B1 + B2 + 0.5)"},
};

const Preset* find_preset(const std::string& name) {
    const std::string key = lower(name);
    for (const Preset& preset : kPresets) {
        if (key == lower(preset.name)) {
            return &preset;
        }
    }
    return nullptr;
}

std::string valid_names() {
    std::string out;
    for (const Preset& preset : kPresets) {
        if (!out.empty()) {
            out += ", ";
        }
        out += preset.name;
    }
    return out;
}

}  // namespace

std::vector<std::string> index_names() {
    std::vector<std::string> names;
    for (const Preset& preset : kPresets) {
        names.emplace_back(preset.name);
    }
    return names;
}

std::string index_expression(const std::string& name) {
    // The preset's own expression carries each index's published defaults
    // (EVI L = 1, SAVI L = 0.5), which differ, so the no-argument form must
    // not route through the shared IndexConstants.
    const Preset* preset = find_preset(name);
    if (preset == nullptr) {
        throw ValueError("unknown index '" + name + "'; valid names are " + valid_names());
    }
    return preset->expression;
}

std::string index_expression(const std::string& name, const IndexConstants& constants) {
    const Preset* preset = find_preset(name);
    if (preset == nullptr) {
        throw ValueError("unknown index '" + name + "'; valid names are " + valid_names());
    }
    const std::string key = lower(name);
    if (key == "evi") {
        return number_text(constants.g) + " * (B1 - B2) / (B1 + " +
               number_text(constants.c1) + " * B2 - " + number_text(constants.c2) +
               " * B3 + " + number_text(constants.l) + ")";
    }
    if (key == "savi") {
        return number_text(1.0 + constants.l) + " * (B1 - B2) / (B1 + B2 + " +
               number_text(constants.l) + ")";
    }
    return preset->expression;
}

std::vector<std::string> index_bands(const std::string& name) {
    const Preset* preset = find_preset(name);
    if (preset == nullptr) {
        return {};
    }
    std::vector<std::string> bands;
    for (const char* band : preset->bands) {
        bands.emplace_back(band);
    }
    return bands;
}

GeoRaster<float> evaluate_index(const std::string& name,
                                const std::vector<const GeoRaster<float>*>& bands,
                                const RasterGrid& grid) {
    return evaluate_raster_expression(index_expression(name), bands, grid);
}

}  // namespace alphashape
