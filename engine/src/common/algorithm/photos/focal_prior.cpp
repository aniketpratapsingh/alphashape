#include "common/algorithm/photos/focal_prior.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>

namespace alphashape {
namespace {

/// The focal length in pixels that an unknown lens is assumed to have, as a
/// multiple of the frame's long edge (see add_photos_task.hpp).
constexpr double kDefaultFocalFactor = 1.2;

/// Trimmed, ASCII-uppercased model string, so "Sony DSC-WX220 " and
/// "DSC-WX220" compare equal regardless of the camera's spacing or case.
std::string normalized_model(const std::string& text) {
    std::size_t begin = 0;
    std::size_t end = text.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) {
        --end;
    }
    std::string out;
    out.reserve(end - begin);
    for (std::size_t i = begin; i < end; ++i) {
        out.push_back(static_cast<char>(
            std::toupper(static_cast<unsigned char>(text[i]))));
    }
    return out;
}

/// Built-in sensor widths in millimetres for camera models whose EXIF carries a
/// focal length in millimetres but neither a focal-plane resolution nor a 35 mm
/// equivalent. The width is the active sensor width in the image's orientation,
/// from the manufacturer's published sensor size; it is a nominal value, so a
/// focal derived from it is still flagged as estimated for alignment.
struct SensorWidthEntry {
    const char* model;
    double width_mm;
};

constexpr SensorWidthEntry kSensorWidths[] = {
    // Sony Cyber-shot compacts.
    {"DSC-WX220", 6.17},   // 1/2.3"
    {"DSC-WX350", 6.17},   // 1/2.3"
    {"DSC-HX90", 6.17},    // 1/2.3"
    {"DSC-HX90V", 6.17},   // 1/2.3"
    {"DSC-RX100", 13.2},   // 1"
    // Canon PowerShot compacts.
    {"CANON POWERSHOT G12", 7.44},  // 1/1.7"
    {"CANON POWERSHOT G15", 7.44},  // 1/1.7"
    {"CANON POWERSHOT G16", 7.44},  // 1/1.7"
    {"CANON POWERSHOT S100", 7.44},  // 1/1.7"
    {"CANON POWERSHOT SX260 HS", 6.17},  // 1/2.3"
    // DJI camera model identifiers.
    {"FC300X", 6.17},  // Phantom 3 Advanced / Pro, 1/2.3"
    {"FC330", 6.17},   // Phantom 4, 1/2.3"
    {"FC220", 6.17},   // Mavic Pro, 1/2.3"
    {"FC6310", 13.2},  // Phantom 4 Pro, 1"
    // Action cameras.
    {"HERO4 BLACK", 6.17},  // 1/2.3"
    {"HERO5 BLACK", 6.17},  // 1/2.3"
};

/// Derive the pixel pitch in micrometres, corrected for a JPEG that was scaled
/// after the EXIF was written.
///
/// FocalPlaneXResolution is "the number of pixels in the image width (X)
/// direction per FocalPlaneResolutionUnit". That sentence is about the image
/// the tag was written for, whose width is PixelXDimension (0xA002). If a
/// downstream tool resized the file, the tag still describes the ORIGINAL
/// grid: the pitch it implies is the original pixel pitch. The pitch that
/// belongs to the pixels we actually have is that value scaled by
/// original_width / actual_width — a smaller resized image has larger pixels,
/// so the pitch grows. Comparing the two widths is exactly the check for
/// "was this file resized".
std::optional<double> corrected_pixel_size_um(const ExifData& exif, int width) {
    std::optional<double> size_um = exif.pixel_size_um();
    if (!size_um.has_value()) {
        return std::nullopt;
    }
    if (exif.pixel_x_dimension.has_value() && width > 0 &&
        *exif.pixel_x_dimension != width) {
        *size_um *= static_cast<double>(*exif.pixel_x_dimension) /
                    static_cast<double>(width);
    }
    return size_um;
}

}  // namespace

std::optional<double> sensor_width_mm(const std::string& model) {
    const std::string key = normalized_model(model);
    if (key.empty()) {
        return std::nullopt;
    }
    for (const SensorWidthEntry& entry : kSensorWidths) {
        if (key == entry.model) {
            return entry.width_mm;
        }
    }
    return std::nullopt;
}

FocalPrior initial_focal_prior(const ExifData& exif, int width, int height) {
    FocalPrior prior;
    const bool have_focal_mm =
        exif.focal_length_mm.has_value() && *exif.focal_length_mm > 0.0;
    const std::optional<double> pixel_size_um = corrected_pixel_size_um(exif, width);
    if (have_focal_mm && pixel_size_um.has_value() && *pixel_size_um > 0.0) {
        prior.focal_pixels = *exif.focal_length_mm * 1000.0 / *pixel_size_um;
        prior.pixel_size_um = *pixel_size_um;
        prior.source = FocalPriorSource::FocalPlane;
        return prior;
    }
    const bool have_focal_35mm =
        exif.focal_length_35mm.has_value() && *exif.focal_length_35mm > 0.0;
    if (have_focal_35mm) {
        const double w = static_cast<double>(width);
        const double h = static_cast<double>(height);
        // The 35mm tag is the focal length that would give the same field of
        // view on a 36x24 frame, so the diagonal ratio converts it to pixels:
        // the field of view is 2*atan(half_frame_diagonal / f), and equal field
        // of view means f_px / frame_diagonal_px == f35 / 36x24 diagonal.
        prior.focal_pixels =
            *exif.focal_length_35mm * std::hypot(w, h) / std::hypot(36.0, 24.0);
        prior.source = FocalPriorSource::Equivalent35mm;
        return prior;
    }
    // No pixel pitch or 35 mm equivalent in EXIF: a known camera model's
    // published sensor width still converts the EXIF focal length to pixels.
    // The published width is the sensor's long side, so divide by the image's
    // longer side, not by width: a portrait-stored frame has height > width.
    const int long_side = std::max(width, height);
    if (have_focal_mm && long_side > 0) {
        const std::optional<double> width_mm =
            sensor_width_mm(exif.model.value_or(std::string()));
        if (width_mm.has_value() && *width_mm > 0.0) {
            prior.pixel_size_um = *width_mm * 1000.0 / static_cast<double>(long_side);
            prior.focal_pixels = *exif.focal_length_mm * 1000.0 / prior.pixel_size_um;
            prior.source = FocalPriorSource::SensorDatabase;
            return prior;
        }
    }
    prior.focal_pixels =
        kDefaultFocalFactor * static_cast<double>(std::max(width, height));
    prior.source = FocalPriorSource::Fallback;
    return prior;
}

}  // namespace alphashape
