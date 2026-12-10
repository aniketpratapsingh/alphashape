#include "common/algorithm/raster/panel_calibration.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include "base/utils/error.hpp"

namespace alphashape {

std::vector<double> panel_gains(const PanelCalibration& calibration,
                                const std::vector<double>& panel_dn) {
    if (!(calibration.panel_reflectance >= 0.0 && calibration.panel_reflectance <= 1.0)) {
        throw ValueError("PanelCalibration: panel_reflectance must be within [0, 1]");
    }
    if (!std::isfinite(calibration.black_level)) {
        throw ValueError("PanelCalibration: black_level must be finite");
    }
    std::vector<double> gains;
    gains.reserve(panel_dn.size());
    for (std::size_t band = 0; band < panel_dn.size(); ++band) {
        const double signal = panel_dn[band] - calibration.black_level;
        if (!(signal > 0.0)) {
            throw ValueError("PanelCalibration: panel DN " + std::to_string(panel_dn[band]) +
                             " in band " + std::to_string(band + 1) +
                             " does not exceed the black level");
        }
        gains.push_back(calibration.panel_reflectance / signal);
    }
    return gains;
}

void apply_panel_calibration(BandImage& image, const PanelCalibration& calibration,
                             const std::vector<double>& panel_dn) {
    const std::vector<double> gains = panel_gains(calibration, panel_dn);
    const std::size_t bands = image.planes.size();
    for (std::size_t band = 0; band < bands; ++band) {
        const double gain = band < gains.size() ? gains[band] : gains.back();
        double ratio = 1.0;
        if (calibration.sun_sensor && band < calibration.irradiance_ratio.size()) {
            ratio = calibration.irradiance_ratio[band];
        }
        if (!(ratio > 0.0) || !std::isfinite(ratio)) {
            throw ValueError("PanelCalibration: irradiance ratio in band " +
                             std::to_string(band + 1) + " must be positive and finite");
        }
        GeoRaster<float>& plane = image.planes[band];
        for (float& value : plane.data) {
            const double reflectance =
                (static_cast<double>(value) - calibration.black_level) * gain / ratio;
            value = std::isfinite(reflectance) ? static_cast<float>(reflectance)
                                               : std::numeric_limits<float>::quiet_NaN();
        }
    }
}

BandImage calibrate_panel(const BandImage& source, const PanelCalibration& calibration,
                          const std::vector<double>& panel_dn) {
    BandImage out = source;
    apply_panel_calibration(out, calibration, panel_dn);
    return out;
}

}  // namespace alphashape
