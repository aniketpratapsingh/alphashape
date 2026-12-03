#pragma once

/// @file reflectance_panel.hpp
/// @brief Calibrated reflectance panel data and its CSV file (WP-15.13, CAL-06).
///
/// A panel is a printed grey reference whose reflectance was measured at a
/// handful of wavelengths. The CSV has one `wavelength_nm,reflectance` pair per
/// line; reflectance is a fraction in [0, 1]. Blank lines and lines starting
/// with `#` are ignored, and a first line whose wavelength is not a number is
/// taken as a header. A malformed line raises ValueError naming its number.
///
/// Inside the project a panel travels as a chunk `<meta>` property
/// (`reflectance/panel/<name>`, value `wavelength:reflectance;...`), so no
/// project-format element or attribute is added.

#include <map>
#include <string>

namespace alphashape {

struct ReflectancePanel {
    std::string name;
    std::map<double, double> wavelength_to_reflectance;

    bool empty() const { return wavelength_to_reflectance.empty(); }
    /// Reflectance at `wavelength_nm`: linear between samples, constant beyond
    /// the first and last one. Requires a non-empty panel.
    double reflectance_at(double wavelength_nm) const;
};

/// Parse CSV text. `source` names the input in error messages.
ReflectancePanel parse_reflectance_panel_csv(const std::string& text, const std::string& name,
                                             const std::string& source);

/// Read a panel CSV; the panel is named after the file stem.
ReflectancePanel loadReflectancePanelCalibration(const std::string& path);

/// Write a panel as CSV (with a header line).
void saveReflectancePanelCalibration(const std::string& path, const ReflectancePanel& panel);

/// Compact one-line form used in chunk meta, and its inverse (ValueError on
/// malformed input).
std::string serialize_reflectance_panel(const ReflectancePanel& panel);
ReflectancePanel deserialize_reflectance_panel(const std::string& name, const std::string& value);

}  // namespace alphashape
