#include "common/core/reflectance_panel.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <utility>

#include "base/utils/error.hpp"

namespace alphashape {
namespace {

std::string trim(const std::string& text) {
    const char* blanks = " \t\r\n";
    const std::size_t first = text.find_first_not_of(blanks);
    if (first == std::string::npos) {
        return {};
    }
    const std::size_t last = text.find_last_not_of(blanks);
    return text.substr(first, last - first + 1);
}

bool parse_number(const std::string& text, double& value) {
    if (text.empty()) {
        return false;
    }
    char* end = nullptr;
    value = std::strtod(text.c_str(), &end);
    return end == text.c_str() + text.size() && std::isfinite(value);
}

std::string format_number(double value) {
    char buffer[40];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return buffer;
}

}  // namespace

double ReflectancePanel::reflectance_at(double wavelength_nm) const {
    if (wavelength_to_reflectance.empty()) {
        throw ValueError("reflectance panel '" + name + "' has no samples");
    }
    const auto upper = wavelength_to_reflectance.lower_bound(wavelength_nm);
    if (upper == wavelength_to_reflectance.begin()) {
        return upper->second;
    }
    if (upper == wavelength_to_reflectance.end()) {
        return wavelength_to_reflectance.rbegin()->second;
    }
    const auto lower = std::prev(upper);
    const double span = upper->first - lower->first;
    const double t = span > 0.0 ? (wavelength_nm - lower->first) / span : 0.0;
    return lower->second + t * (upper->second - lower->second);
}

ReflectancePanel parse_reflectance_panel_csv(const std::string& text, const std::string& name,
                                             const std::string& source) {
    ReflectancePanel panel;
    panel.name = name;
    std::istringstream stream(text);
    std::string raw;
    int line_number = 0;
    bool seen_data_line = false;
    while (std::getline(stream, raw)) {
        ++line_number;
        const std::string line = trim(raw);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const auto fail = [&](const std::string& why) {
            return ValueError("reflectance panel " + source + ": line " +
                              std::to_string(line_number) + ": " + why);
        };
        const std::size_t comma = line.find(',');
        if (comma == std::string::npos || line.find(',', comma + 1) != std::string::npos) {
            throw fail("expected 'wavelength_nm,reflectance'");
        }
        double wavelength = 0.0;
        double reflectance = 0.0;
        const bool wavelength_ok = parse_number(trim(line.substr(0, comma)), wavelength);
        if (!wavelength_ok && !seen_data_line && panel.wavelength_to_reflectance.empty()) {
            seen_data_line = true;  // a header line
            continue;
        }
        seen_data_line = true;
        if (!wavelength_ok || wavelength <= 0.0) {
            throw fail("wavelength is not a positive number");
        }
        if (!parse_number(trim(line.substr(comma + 1)), reflectance) || reflectance < 0.0 ||
            reflectance > 1.0) {
            throw fail("reflectance is not a number in [0, 1]");
        }
        if (!panel.wavelength_to_reflectance.emplace(wavelength, reflectance).second) {
            throw fail("duplicate wavelength " + format_number(wavelength));
        }
    }
    if (panel.wavelength_to_reflectance.empty()) {
        throw ValueError("reflectance panel " + source + ": no data lines");
    }
    return panel;
}

ReflectancePanel loadReflectancePanelCalibration(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw ProjectIOError("cannot open reflectance panel file '" + path + "'");
    }
    std::ostringstream content;
    content << in.rdbuf();
    return parse_reflectance_panel_csv(content.str(), std::filesystem::path(path).stem().string(),
                                       "'" + path + "'");
}

void saveReflectancePanelCalibration(const std::string& path, const ReflectancePanel& panel) {
    std::ofstream out(path, std::ios::trunc);
    if (!out) {
        throw ProjectIOError("cannot write reflectance panel file '" + path + "'");
    }
    out << "wavelength_nm,reflectance\n";
    for (const auto& [wavelength, reflectance] : panel.wavelength_to_reflectance) {
        out << format_number(wavelength) << ',' << format_number(reflectance) << '\n';
    }
    if (!out) {
        throw ProjectIOError("failed writing reflectance panel file '" + path + "'");
    }
}

std::string serialize_reflectance_panel(const ReflectancePanel& panel) {
    std::string out;
    for (const auto& [wavelength, reflectance] : panel.wavelength_to_reflectance) {
        if (!out.empty()) {
            out += ';';
        }
        out += format_number(wavelength) + ":" + format_number(reflectance);
    }
    return out;
}

ReflectancePanel deserialize_reflectance_panel(const std::string& name, const std::string& value) {
    std::string csv;
    for (char c : value) {
        csv += (c == ';') ? '\n' : (c == ':' ? ',' : c);
    }
    return parse_reflectance_panel_csv(csv, name, "meta '" + name + "'");
}

}  // namespace alphashape
