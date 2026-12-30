#pragma once

// Coordinate-system records of a LAS file: the WKT VLR (LASF_Projection, 2112) and the
// GeoTIFF key VLRs (34735 directory, 34736 doubles, 34737 ASCII), plus the generic
// variable-length-record container the reader and writer share.

#include <cstdint>
#include <string>
#include <vector>

#include "model/crs/coordinate_system.hpp"
#include "model/crs/height_reference.hpp"

namespace alphashape {

/// One variable-length record: user id, record id, description and payload.
struct LasVlr {
    std::string user_id;
    std::uint16_t record_id = 0;
    std::string description;
    std::vector<unsigned char> data;
};

/// Size of the VLR header preceding every payload.
constexpr std::size_t kLasVlrHeaderSize = 54;

/// The 54-byte VLR header followed by the payload.
std::vector<unsigned char> serialise_vlr(const LasVlr& vlr);

/// The CRS the records describe: a GeoTIFF EPSG key wins over WKT (it names the CRS
/// exactly); WKT is used otherwise. An unset CRS when no usable record exists or the
/// described CRS is unknown to PROJ.
crs::CoordinateSystem crs_from_vlrs(const std::vector<LasVlr>& vlrs);

/// Records to write for `system`. With `allow_geotiff` a CRS that has an EPSG code goes out
/// as GeoTIFF keys (versions up to 1.3 and the legacy formats); every other CRS, and every
/// CRS when `allow_geotiff` is false (LAS 1.4 formats 6..10), goes out as a WKT record.
/// Empty for an unset or local CRS.
///
/// `heights` states the vertical reference of the point heights. In the GeoTIFF
/// form it adds VerticalCSTypeGeoKey (4096), VerticalCitationGeoKey (4097) and
/// VerticalUnitsGeoKey (4099). In the WKT form a vertical datum with an EPSG
/// code makes the record a compound CRS (horizontal + vertical); otherwise the
/// WKT carries a REMARK["heights: ..."] so the statement still travels with the
/// CRS. A default (empty) label adds nothing, so the records are as before.
std::vector<LasVlr> crs_to_vlrs(const crs::CoordinateSystem& system, bool allow_geotiff,
                                const crs::HeightLabel& heights = crs::HeightLabel());

/// The vertical reference the records state: the vertical GeoKeys, a
/// REMARK["heights: ..."] in the WKT, or the vertical part of a compound CRS
/// (`system` is the CRS `crs_from_vlrs` returned). Empty when the file says
/// nothing about its heights.
crs::HeightLabel heights_from_vlrs(const std::vector<LasVlr>& vlrs,
                                   const crs::CoordinateSystem& system);

/// Parse a user-supplied CRS: "32632", "EPSG:32632", "EPSG::32632", a PROJ string
/// ("+proj=..."), WKT (anything holding '['), or a built-in CRS name. An empty string gives
/// an unset CRS. Throws ValueError (prefixed with `what`) when the text is none of those.
crs::CoordinateSystem parse_crs_text(const std::string& text, const std::string& what);

/// True when the records written would contain a WKT record.
bool vlrs_contain_wkt(const std::vector<LasVlr>& vlrs);

}  // namespace alphashape
