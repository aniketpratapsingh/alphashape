#pragma once

/// @file reflectance.hpp
/// @brief Reflectance panel detection and the linear DN -> reflectance model
/// (WP-15.13, CAL-06/07/08).
///
/// ## Sheet layout assumed by the detector
///
/// The reference sheet carries an AprilTag with a uniform grey panel printed
/// directly below it, as wide as the tag's border square. In the tag frame
/// (corner 0 is the published bottom-left corner of an upright tag, then
/// bottom-right, top-right, top-left) the panel corners are
/// `c0, c1, c1 + (c1 - c2), c0 + (c0 - c3)`. The measured area is that quad
/// shrunk by `inset_px` on every side (30 px by default, limited to a quarter
/// of the panel side so a small sheet still has an interior), and the DN of a
/// channel is the median over the pixels in it. The tag carries the panel
/// identity; the tag id is reported next to the median.
///
/// ## Model
///
/// Per channel, with `DN` the 8-bit pixel value, `black` the sensor's black
/// level in DN, and `R_panel` the panel's reflectance at the channel's
/// wavelength:
///
///   reflectance = (DN - black) * R_panel / (DN_panel - black)
///
/// (the panel's own black reflectance is taken as 0). The per-channel gain
/// stored in the project is `R_panel / (DN_panel - black)`, reflectance per DN.
/// `ConvertImages` with `calibrate_colors` writes `255 * reflectance`
/// (clamped), so a 50 % panel becomes level 128.
///
/// Channel wavelengths (nm): 1 channel 550; 3 channels R 610, G 540, B 460;
/// a 4th channel is 550. Sun-sensor irradiance compensation is not
/// implemented (it needs the sun position and an irradiance model, M23).

#include <array>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "common/algorithm/markers/tag_families.hpp"
#include "common/core/reflectance_panel.hpp"
#include "image/image.hpp"

namespace alphashape {

/// Camera meta keys written by the reflectance tasks.
inline constexpr const char* kMetaReflectancePanel = "reflectance/panel";          ///< panel name
inline constexpr const char* kMetaReflectancePanelId = "reflectance/panel_id";     ///< tag id
inline constexpr const char* kMetaReflectancePanelDn = "reflectance/panel_dn";     ///< "r g b" medians
inline constexpr const char* kMetaReflectanceBlack = "reflectance/black_level";    ///< DN
inline constexpr const char* kMetaReflectanceGain = "calibrate/reflectance_gain";  ///< "r g b"
/// Chunk meta prefix of stored panel calibrations.
inline constexpr const char* kMetaReflectancePanelPrefix = "reflectance/panel/";

struct PanelDetection {
    int tag_id = -1;
    std::array<Eigen::Vector2d, 4> tag_corners{};    ///< calibration convention
    std::array<Eigen::Vector2d, 4> panel_corners{};  ///< full panel quad
    std::vector<double> median_dn;                   ///< per channel
};

/// Find the sheet's tag and measure the panel. Returns nullopt when no tag of
/// `family` decodes. With several tags the one with the largest radius wins.
std::optional<PanelDetection> locate_reflectance_panel(const Image& image,
                                                       AprilTagFamily family,
                                                       double inset_px = 30.0);

/// Wavelength of each channel in nm (see the table above).
std::vector<double> reflectance_channel_wavelengths(int channels);

/// Per-channel gains from the panel's median DN. Throws ValueError when a
/// channel's DN does not exceed the black level.
std::vector<double> reflectance_gains(const ReflectancePanel& panel,
                                      const std::vector<double>& panel_dn, double black_level);

/// Apply gains in place: `255 * (DN - black) * gain`, clamped to [0, 255].
void apply_reflectance_gains(Image& image, const std::vector<double>& gains, double black_level);

/// "g0 g1 g2" text form used in camera meta, and its inverse (empty on a
/// malformed string).
std::string format_channel_values(const std::vector<double>& values);
std::vector<double> parse_channel_values(const std::string& text);

}  // namespace alphashape
