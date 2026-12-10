#pragma once

// Panel calibration: a linear digital-number -> reflectance map from a grey
// reference panel, with an optional sun-sensor irradiance ratio.
//
// The model is the one the reflectance tasks already use, factored out as pure
// functions so a caller can apply it to a multiband raster without a project:
//
//   reflectance = (DN - black) * R_panel / (DN_panel - black)
//
// where `black` is the sensor's black level in DN and `R_panel` the panel's
// reflectance (0.5 for a 50 % grey card by default). The per-band gain is
// `R_panel / (DN_panel - black)`, reflectance per DN.
//
// The optional sun-sensor term divides by the ratio of the measured irradiance
// to the reference irradiance, so a scene shot under a different sun angle is
// brought back to the reference illumination. It is off by default: without a
// measured ratio the correction is the identity.

#include <vector>

#include "model/raster/band_image.hpp"

namespace alphashape {

struct PanelCalibration {
    /// The panel's reflectance, 0..1. 0.5 is a 50 % grey card.
    double panel_reflectance = 0.5;
    /// The sensor's black level in DN.
    double black_level = 0.0;
    /// Apply the sun-sensor irradiance ratio.
    bool sun_sensor = false;
    /// Measured irradiance / reference irradiance, per band. Only used when
    /// `sun_sensor` is set; a missing entry means 1 (no correction).
    std::vector<double> irradiance_ratio;
};

/// Per-band gains from the panel's measured DN. Throws ValueError when a
/// band's DN does not exceed the black level, or when the reflectance is
/// outside [0, 1].
std::vector<double> panel_gains(const PanelCalibration& calibration,
                                const std::vector<double>& panel_dn);

/// Applies the gains in place: `(DN - black) * gain`, divided by the band's
/// irradiance ratio when `sun_sensor` is set. A non-finite result becomes NaN.
void apply_panel_calibration(BandImage& image, const PanelCalibration& calibration,
                             const std::vector<double>& panel_dn);

/// The same, returning a new image (the source is untouched).
BandImage calibrate_panel(const BandImage& source, const PanelCalibration& calibration,
                          const std::vector<double>& panel_dn);

}  // namespace alphashape
