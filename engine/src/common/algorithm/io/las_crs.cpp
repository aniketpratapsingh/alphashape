#include "common/algorithm/io/las_crs.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/io/las_format.hpp"
#include "model/crs/vertical.hpp"

namespace alphashape {
namespace {

constexpr const char* kProjectionUser = "LASF_Projection";
constexpr std::uint16_t kGeoKeyDirectory = 34735;
constexpr std::uint16_t kGeoDoubleParams = 34736;
constexpr std::uint16_t kGeoAsciiParams = 34737;
constexpr std::uint16_t kWktRecord = 2112;

// GeoTIFF key ids used here.
constexpr std::uint16_t kKeyModelType = 1024;
constexpr std::uint16_t kKeyRasterType = 1025;
constexpr std::uint16_t kKeyCitation = 1026;
constexpr std::uint16_t kKeyGeographicType = 2048;
constexpr std::uint16_t kKeyProjectedCsType = 3072;
constexpr std::uint16_t kKeyVerticalCsType = 4096;
constexpr std::uint16_t kKeyVerticalCitation = 4097;
constexpr std::uint16_t kKeyVerticalUnits = 4099;

bool is_projection_record(const LasVlr& vlr, std::uint16_t id) {
    return vlr.user_id == kProjectionUser && vlr.record_id == id;
}

/// The EPSG code a GeoKey directory names (projected first), or 0.
int epsg_from_geokeys(const std::vector<unsigned char>& data) {
    if (data.size() < 8) {
        return 0;
    }
    const std::size_t key_count = las::get_u16(data.data() + 6);
    int projected = 0;
    int geographic = 0;
    for (std::size_t i = 0; i < key_count; ++i) {
        const std::size_t at = 8 + i * 8;
        if (at + 8 > data.size()) {
            break;
        }
        const unsigned char* key = data.data() + at;
        const std::uint16_t id = las::get_u16(key);
        const std::uint16_t location = las::get_u16(key + 2);
        const std::uint16_t value = las::get_u16(key + 6);
        if (location != 0) {
            continue;  // the value lives in a parameter record, not inline
        }
        // 0 is undefined, 32767 is "user defined": neither names an EPSG code.
        if (value == 0 || value == 32767) {
            continue;
        }
        if (id == kKeyProjectedCsType) {
            projected = value;
        } else if (id == kKeyGeographicType) {
            geographic = value;
        }
    }
    return projected != 0 ? projected : geographic;
}

std::string trim_wkt(const std::vector<unsigned char>& data) {
    std::string text(data.begin(), data.end());
    while (!text.empty() && (text.back() == '\0' || text.back() == '\n' || text.back() == '\r' ||
                             text.back() == ' ')) {
        text.pop_back();
    }
    return text;
}

void put_key(std::vector<unsigned char>& out, std::uint16_t id, std::uint16_t location,
             std::uint16_t count, std::uint16_t value) {
    const std::size_t at = out.size();
    out.resize(at + 8);
    las::put_u16(out.data() + at, id);
    las::put_u16(out.data() + at + 2, location);
    las::put_u16(out.data() + at + 4, count);
    las::put_u16(out.data() + at + 6, value);
}

/// `wkt` with a trailing REMARK["<remark>"] element (WKT2 puts REMARK last, after
/// the identifier). Unchanged when `wkt` does not end in a closing bracket.
std::string wkt_with_remark(const std::string& wkt, const std::string& remark) {
    if (wkt.empty() || wkt.back() != ']') {
        return wkt;
    }
    std::string escaped;
    for (const char ch : remark) {
        escaped.push_back(ch);
        if (ch == '"') {
            escaped.push_back('"');  // WKT escapes a quote by doubling it
        }
    }
    return wkt.substr(0, wkt.size() - 1) + ",REMARK[\"" + escaped + "\"]]";
}

/// The WKT record text for `system`, stating the heights' reference when known.
std::string wkt_with_heights(const crs::CoordinateSystem& system, const crs::HeightLabel& heights) {
    std::string text = system.to_wkt();
    if (system.kind() == crs::CrsKind::Compound || heights.text.empty()) {
        return text;  // a compound CRS already names its vertical part
    }
    if (!heights.ellipsoidal && heights.vertical &&
        crs::lookup_vertical_crs(*heights.vertical).epsg != 0) {
        try {
            return crs::CoordinateSystem::from_wkt(crs::compound_crs_wkt(system, *heights.vertical))
                .to_wkt();
        } catch (const std::exception&) {
            // Cannot be combined (e.g. a geocentric base): fall through to the remark.
        }
    }
    return wkt_with_remark(text, heights.text);
}

}  // namespace

std::vector<unsigned char> serialise_vlr(const LasVlr& vlr) {
    std::vector<unsigned char> out(kLasVlrHeaderSize + vlr.data.size(), 0);
    // Bytes 0..1 are reserved; 2..17 user id; 18..19 record id; 20..21 length; 22..53 text.
    for (std::size_t i = 0; i < vlr.user_id.size() && i < 15; ++i) {
        out[2 + i] = static_cast<unsigned char>(vlr.user_id[i]);
    }
    las::put_u16(out.data() + 18, vlr.record_id);
    las::put_u16(out.data() + 20, static_cast<std::uint16_t>(vlr.data.size()));
    for (std::size_t i = 0; i < vlr.description.size() && i < 31; ++i) {
        out[22 + i] = static_cast<unsigned char>(vlr.description[i]);
    }
    std::copy(vlr.data.begin(), vlr.data.end(), out.begin() + static_cast<std::ptrdiff_t>(kLasVlrHeaderSize));
    return out;
}

crs::CoordinateSystem crs_from_vlrs(const std::vector<LasVlr>& vlrs) {
    const LasVlr* wkt = nullptr;
    int epsg = 0;
    for (const LasVlr& vlr : vlrs) {
        if (is_projection_record(vlr, kWktRecord)) {
            wkt = &vlr;
        } else if (is_projection_record(vlr, kGeoKeyDirectory) && epsg == 0) {
            epsg = epsg_from_geokeys(vlr.data);
        }
    }
    if (epsg != 0) {
        try {
            return crs::CoordinateSystem::from_epsg(epsg);
        } catch (const std::exception&) {
            // An unknown code falls through to the WKT record, if any.
        }
    }
    if (wkt != nullptr) {
        const std::string text = trim_wkt(wkt->data);
        if (!text.empty()) {
            try {
                return crs::CoordinateSystem::from_wkt(text);
            } catch (const std::exception&) {
                // An unparseable record leaves the CRS unset rather than failing the read.
            }
        }
    }
    return crs::CoordinateSystem();
}

std::vector<LasVlr> crs_to_vlrs(const crs::CoordinateSystem& system, bool allow_geotiff,
                                const crs::HeightLabel& heights) {
    std::vector<LasVlr> out;
    if (!system.is_set()) {
        return out;
    }
    const crs::CrsKind kind = system.kind();
    const bool horizontal = kind == crs::CrsKind::Projected || kind == crs::CrsKind::Geographic2D ||
                            kind == crs::CrsKind::Geographic3D;
    const int epsg = system.epsg();
    if (allow_geotiff && horizontal && epsg > 0 && epsg < 32767) {
        const bool projected = kind == crs::CrsKind::Projected;
        const std::string citation = system.name() + "|";
        const bool vertical_type = heights.vertical_cs_type > 0 && heights.vertical_cs_type <= 0xFFFF;
        const bool vertical_citation = !heights.citation.empty();
        const bool vertical_units = heights.units > 0 && heights.units <= 0xFFFF;
        const std::string vertical_text = heights.citation + "|";

        LasVlr directory;
        directory.user_id = kProjectionUser;
        directory.record_id = kGeoKeyDirectory;
        directory.description = "GeoTIFF GeoKeyDirectoryTag";
        auto& d = directory.data;
        const std::size_t key_count = 4 + (vertical_type ? 1U : 0U) + (vertical_citation ? 1U : 0U) +
                                      (vertical_units ? 1U : 0U);
        d.resize(8);
        las::put_u16(d.data(), 1);  // key directory version
        las::put_u16(d.data() + 2, 1);  // key revision
        las::put_u16(d.data() + 4, 0);  // minor revision
        las::put_u16(d.data() + 6, static_cast<std::uint16_t>(key_count));
        put_key(d, kKeyModelType, 0, 1, projected ? std::uint16_t{1} : std::uint16_t{2});
        put_key(d, kKeyRasterType, 0, 1, 1);  // PixelIsArea
        put_key(d, kKeyCitation, kGeoAsciiParams, static_cast<std::uint16_t>(citation.size()), 0);
        put_key(d, projected ? kKeyProjectedCsType : kKeyGeographicType, 0, 1,
                static_cast<std::uint16_t>(epsg));
        // Vertical keys follow in ascending key id.
        if (vertical_type) {
            put_key(d, kKeyVerticalCsType, 0, 1, static_cast<std::uint16_t>(heights.vertical_cs_type));
        }
        if (vertical_citation) {
            put_key(d, kKeyVerticalCitation, kGeoAsciiParams,
                    static_cast<std::uint16_t>(vertical_text.size()),
                    static_cast<std::uint16_t>(citation.size()));
        }
        if (vertical_units) {
            put_key(d, kKeyVerticalUnits, 0, 1, static_cast<std::uint16_t>(heights.units));
        }
        out.push_back(std::move(directory));

        LasVlr doubles;
        doubles.user_id = kProjectionUser;
        doubles.record_id = kGeoDoubleParams;
        doubles.description = "GeoTIFF GeoDoubleParamsTag";
        doubles.data.assign(8, 0);  // one unused parameter keeps the record non-empty
        out.push_back(std::move(doubles));

        LasVlr ascii;
        ascii.user_id = kProjectionUser;
        ascii.record_id = kGeoAsciiParams;
        ascii.description = "GeoTIFF GeoAsciiParamsTag";
        ascii.data.assign(citation.begin(), citation.end());
        if (vertical_citation) {
            ascii.data.insert(ascii.data.end(), vertical_text.begin(), vertical_text.end());
        }
        out.push_back(std::move(ascii));
        return out;
    }

    const std::string text = wkt_with_heights(system, heights);
    if (text.empty() || text.size() >= 65535) {
        return out;
    }
    LasVlr wkt;
    wkt.user_id = kProjectionUser;
    wkt.record_id = kWktRecord;
    wkt.description = "OGC Coordinate System WKT";
    wkt.data.assign(text.begin(), text.end());
    wkt.data.push_back(0);
    out.push_back(std::move(wkt));
    return out;
}

crs::HeightLabel heights_from_vlrs(const std::vector<LasVlr>& vlrs,
                                   const crs::CoordinateSystem& system) {
    crs::HeightLabel label;
    const LasVlr* directory = nullptr;
    const LasVlr* ascii = nullptr;
    const LasVlr* wkt = nullptr;
    for (const LasVlr& vlr : vlrs) {
        if (is_projection_record(vlr, kGeoKeyDirectory)) {
            directory = &vlr;
        } else if (is_projection_record(vlr, kGeoAsciiParams)) {
            ascii = &vlr;
        } else if (is_projection_record(vlr, kWktRecord)) {
            wkt = &vlr;
        }
    }
    if (directory != nullptr && directory->data.size() >= 8) {
        const std::vector<unsigned char>& data = directory->data;
        const std::size_t key_count = las::get_u16(data.data() + 6);
        for (std::size_t i = 0; i < key_count; ++i) {
            const std::size_t at = 8 + i * 8;
            if (at + 8 > data.size()) {
                break;
            }
            const unsigned char* key = data.data() + at;
            const std::uint16_t id = las::get_u16(key);
            const std::uint16_t location = las::get_u16(key + 2);
            const std::uint16_t count = las::get_u16(key + 4);
            const std::uint16_t value = las::get_u16(key + 6);
            if (id == kKeyVerticalCsType && location == 0) {
                label.vertical_cs_type = value;
            } else if (id == kKeyVerticalUnits && location == 0) {
                label.units = value;
            } else if (id == kKeyVerticalCitation && location == kGeoAsciiParams &&
                       ascii != nullptr && static_cast<std::size_t>(value) < ascii->data.size()) {
                const std::size_t offset = value;
                const std::size_t length = std::min<std::size_t>(count, ascii->data.size() - offset);
                const auto from = ascii->data.begin() + static_cast<std::ptrdiff_t>(offset);
                std::string text(from, from + static_cast<std::ptrdiff_t>(length));
                while (!text.empty() && (text.back() == '|' || text.back() == '\0')) {
                    text.pop_back();
                }
                label.citation = std::move(text);
            }
        }
        if (label.labelled()) {
            label.ellipsoidal = label.vertical_cs_type == crs::kVertCsWgs84Ellipsoid ||
                                label.citation.find("llipsoidal") != std::string::npos;
            label.text = "heights: " + label.citation;
            return label;
        }
    }
    if (system.kind() == crs::CrsKind::Compound) {
        const std::optional<crs::VerticalCrsLookup> part = crs::compound_vertical_component(system);
        if (part) {
            label.ellipsoidal = false;
            label.vertical_cs_type = part->epsg;
            label.citation = part->proj_name;
            label.text = "heights: " + part->proj_name;
            return label;
        }
    }
    if (wkt != nullptr) {
        const std::string text = trim_wkt(wkt->data);
        const std::string marker = "REMARK[\"heights: ";
        const std::size_t start = text.find(marker);
        if (start != std::string::npos) {
            std::string remark;
            for (std::size_t i = start + 8; i < text.size(); ++i) {
                if (text[i] == '"') {
                    if (i + 1 < text.size() && text[i + 1] == '"') {
                        remark.push_back('"');
                        ++i;
                        continue;
                    }
                    break;
                }
                remark.push_back(text[i]);
            }
            label.text = remark;
            label.citation = remark.substr(std::min<std::size_t>(remark.size(), 9));
            label.ellipsoidal = remark.find("llipsoidal") != std::string::npos;
        }
    }
    return label;
}

crs::CoordinateSystem parse_crs_text(const std::string& text, const std::string& what) {
    const std::size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return crs::CoordinateSystem();
    }
    const std::size_t last = text.find_last_not_of(" \t\r\n");
    std::string body = text.substr(first, last - first + 1);
    try {
        std::string digits = body;
        if (digits.size() > 5) {
            std::string head = digits.substr(0, 5);
            std::transform(head.begin(), head.end(), head.begin(),
                           [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
            if (head == "EPSG:") {
                digits = digits.substr(5);
                if (!digits.empty() && digits.front() == ':') {
                    digits.erase(0, 1);
                }
            }
        }
        const bool numeric = !digits.empty() && digits.size() < 9 &&
                             std::all_of(digits.begin(), digits.end(),
                                         [](unsigned char ch) { return std::isdigit(ch) != 0; });
        if (numeric) {
            return crs::CoordinateSystem::from_epsg(std::stoi(digits));
        }
        if (body.front() == '+') {
            return crs::CoordinateSystem::from_proj(body);
        }
        if (body.find('[') != std::string::npos) {
            return crs::CoordinateSystem::from_wkt(body);
        }
        return crs::CoordinateSystem::from_name(body);
    } catch (const ValueError& e) {
        throw ValueError(what + ": cannot use crs '" + body + "': " + e.what());
    }
}

bool vlrs_contain_wkt(const std::vector<LasVlr>& vlrs) {
    for (const LasVlr& vlr : vlrs) {
        if (is_projection_record(vlr, kWktRecord)) {
            return true;
        }
    }
    return false;
}

}  // namespace alphashape
