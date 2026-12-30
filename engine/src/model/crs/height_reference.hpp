#pragma once

/// @file height_reference.hpp
/// @brief Wording and file labels for "which heights are these?".
///
/// Heights the engine produces (a DEM, a point cloud in a georeferenced CRS)
/// are ELLIPSOIDAL: metres above the WGS 84 ellipsoid, the quantity a GNSS
/// receiver and the EXIF GPS tags report. They are not orthometric (above the
/// geoid / mean sea level) unless an export asked for that conversion. The two
/// differ by the geoid undulation N, tens of metres in many places, so every
/// output states which one it holds.
///
/// This header is plain strings and structs (no PROJ), so logs, the GUI and the
/// Python binding can use it in every build. Resolving a vertical CRS to its
/// EPSG code needs PROJ and lives with the callers that have it.

#include <optional>
#include <string>

#include "model/crs/coordinate_system.hpp"

namespace alphashape::crs {

/// Metadata describing the vertical reference of an output file. Carries the
/// GeoTIFF vertical GeoKeys (also used by the LAS GeoKey records) and the line
/// the logs print. All-empty means "nothing known" (a local, unreferenced
/// frame), in which case no vertical key is written.
struct HeightLabel {
    /// The log / info line, e.g. "heights: ellipsoidal (WGS 84)".
    std::string text;
    /// VerticalCSTypeGeoKey (4096): an EPSG vertical CRS code, 5030 (GeoTIFF's
    /// "WGS 84 ellipsoid" vertical CS) for WGS 84 ellipsoidal heights, or 32767
    /// (user-defined) when the datum has no code. 0 writes no key.
    int vertical_cs_type = 0;
    /// VerticalCitationGeoKey (4097): a human-readable datum name.
    std::string citation;
    /// VerticalUnitsGeoKey (4099): EPSG linear unit, 9001 = metre; 0 = none.
    int units = 0;
    /// True when the heights are above the ellipsoid, false for a vertical datum.
    bool ellipsoidal = true;
    /// The vertical datum when `ellipsoidal` is false and it is known by name.
    std::optional<VerticalCrs> vertical;

    /// True when a vertical key would be written.
    bool labelled() const { return vertical_cs_type != 0 || !citation.empty() || units != 0; }
};

/// GeoTIFF's VerticalCSTypeGeoKey value for WGS 84 ellipsoidal heights.
constexpr int kVertCsWgs84Ellipsoid = 5030;
/// GeoTIFF's "user defined" value for a key.
constexpr int kGeoKeyUserDefined = 32767;
/// EPSG linear unit code of the metre.
constexpr int kUnitMetre = 9001;

/// "WGS 84" for a WGS 84 based CRS name (or none), else the name itself.
inline std::string ellipsoid_datum_label(const std::string& crs_name) {
    if (crs_name.empty() || crs_name.rfind("WGS 84", 0) == 0) {
        return "WGS 84";
    }
    return crs_name;
}

/// "heights: ellipsoidal (WGS 84)".
inline std::string ellipsoidal_heights_text(const std::string& crs_name) {
    return "heights: ellipsoidal (" + ellipsoid_datum_label(crs_name) + ")";
}

/// "heights: EGM96 height".
inline std::string vertical_heights_text(const std::string& vertical_name) {
    return "heights: " + (vertical_name.empty() ? std::string("vertical datum") : vertical_name);
}

/// What a chunk's own geometry holds. A georeferenced chunk is placed on the
/// WGS 84 ellipsoid, so its heights are ellipsoidal whatever CRS is shown; a
/// vertical datum on the chunk CRS applies to reference data (it is converted
/// to ellipsoidal when the chunk is aligned) and is reported beside it.
inline std::string chunk_heights_text(bool georeferenced,
                                      const std::optional<VerticalCrs>& reference_vertical) {
    std::string text = georeferenced ? ellipsoidal_heights_text("WGS 84")
                                     : std::string("heights: local (not georeferenced)");
    if (reference_vertical && reference_vertical->is_set()) {
        text += "; reference heights: " + reference_vertical->name;
    }
    return text;
}

}  // namespace alphashape::crs
