#pragma once

// Initial focal length derivation from EXIF metadata.
//
// The sensor's calibration needs a focal length in PIXELS, but EXIF gives it in
// millimetres (and only when the camera wrote it). The routes, in priority
// order, are documented in add_photos_task.hpp: focal-plane resolution, the
// 35 mm equivalent tag, the built-in sensor-width table, and the fallback
// constant. This header exposes the derivation so it can be unit-tested on
// synthetic EXIF values.

#include <optional>
#include <string>

#include "image/io/exif.hpp"

namespace alphashape {

/// Where the initial focal length in pixels came from.
enum class FocalPriorSource {
    FocalPlane,      ///< FocalLength + FocalPlaneXResolution / ResolutionUnit
    Equivalent35mm,  ///< FocalLengthIn35mmFilm
    SensorDatabase,  ///< FocalLength + a sensor width from the built-in table (long side)
    Fallback,        ///< 1.2 x the longer image side
};

/// The initial focal length in pixels plus the pixel pitch it implies, when one
/// is known.
struct FocalPrior {
    double focal_pixels = 0.0;
    /// Pixel pitch in micrometres: from FocalPlaneXResolution/Unit, or from the
    /// table's sensor width over the image's longer side. 0 when unknown.
    double pixel_size_um = 0.0;
    FocalPriorSource source = FocalPriorSource::Fallback;
    /// True when alignment should treat the focal as a guess it may refine: the
    /// fallback constant, or the sensor-width table whose width is a nominal
    /// camera specification rather than a measured calibration.
    bool estimated() const {
        return source == FocalPriorSource::Fallback ||
               source == FocalPriorSource::SensorDatabase;
    }
};

/// The sensor width in millimetres for a camera model, or nullopt when the
/// model is not in the built-in table. Matching is case-insensitive on the
/// trimmed model string; the make is not part of the key.
std::optional<double> sensor_width_mm(const std::string& model);

/// The initial focal length for an image of `width` x `height` pixels carrying
/// `exif`. Never throws; returns the fallback prior when nothing usable is
/// present.
FocalPrior initial_focal_prior(const ExifData& exif, int width, int height);

}  // namespace alphashape
