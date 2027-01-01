// GeoTIFF 1.1 writer/reader implemented directly against TIFF 6.0 via libtiff.
// See geotiff.hpp for the interface. The tag numbers and their process-wide
// libtiff registration live in base/io/geotiff_tags.hpp.
#include "model/raster/geotiff.hpp"

#include "base/io/geotiff_tags.hpp"

#include <algorithm>
#include <bit>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <cctype>
#include <cmath>
#include <memory>
#include <optional>
#include <type_traits>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <tiffio.h>
#include <zlib.h>

#include "base/utils/error.hpp"
#include "base/platform/memory.hpp"
#include "model/raster/lzw.hpp"

namespace alphashape {
namespace {

/// The GeoTIFF tag numbers and the process-wide registration live in
/// base/io/geotiff_tags.hpp, shared with the CRS layer's geoid decoder: libtiff
/// keeps exactly one tag extender per process, and two of them would chain and
/// merge overlapping field sets. This TU only consumes the reader/writer side.

// --- GeoKey IDs ---------------------------------------------------------
constexpr std::uint16_t kKeyGtModelType = 1024;
constexpr std::uint16_t kKeyGtRasterType = 1025;
/// GTCitationGeoKey: a general citation some writers (GDAL, ArcGIS) put a WKT
/// or an "ESRI PE String = <WKT>" prefix into when no CRS-specific key does.
constexpr std::uint16_t kKeyGtCitation = 1026;
constexpr std::uint16_t kKeyGeographicType = 2048;
constexpr std::uint16_t kKeyGeogCitation = 2049;
constexpr std::uint16_t kKeyProjectedCstType = 3072;
constexpr std::uint16_t kKeyPcsCitation = 3073;
constexpr std::uint16_t kKeyVerticalCsType = 4096;
constexpr std::uint16_t kKeyVerticalCitation = 4097;
constexpr std::uint16_t kKeyVerticalUnits = 4099;

constexpr std::uint16_t kModelProjected = 1;
constexpr std::uint16_t kModelGeographic = 2;
constexpr std::uint16_t kModelUserDefined = 32767;
constexpr std::uint16_t kRasterTypePixelIsArea = 1;

/// A 4xxx EPSG code is a geographic CRS; the special-cased 4326 always is.
bool is_geographic_epsg(int epsg) { return epsg >= 4000 && epsg <= 4999; }

// --- Silence libtiff, collecting the message into the thrown exception ---

/// Per-handle handlers so a corrupt file produces an exception and not a wall
/// of stderr text, without mutating libtiff's process-global handlers (which
/// would race with another thread decoding at the same time). Mirrors the
/// approach in image/io/tiff_codec.cpp.
struct TiffOpener {
    TIFFOpenOptions* options = nullptr;
    std::string last_message;

    TiffOpener() : options(TIFFOpenOptionsAlloc()) {}
    ~TiffOpener() {
        if (options != nullptr) {
            TIFFOpenOptionsFree(options);
        }
    }
    TiffOpener(const TiffOpener&) = delete;
    TiffOpener& operator=(const TiffOpener&) = delete;

    static int handler(TIFF* /*tif*/, void* user, const char* module, const char* fmt,
                       va_list ap) {
        if (user != nullptr) {
            auto* self = static_cast<TiffOpener*>(user);
            char buffer[512];
            // libtiff hands us a printf format plus a va_list; formatting it is
            // exactly the point, so the non-literal warning is silenced here.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wformat-nonliteral"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
#endif
            const int n = std::vsnprintf(buffer, sizeof(buffer), fmt, ap);
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
            self->last_message.assign(buffer, n > 0 ? static_cast<std::size_t>(n) : 0U);
            if (module != nullptr) {
                self->last_message += " (";
                self->last_message += module;
                self->last_message += ")";
            }
        }
        return 1;  // handled: print nothing
    }

    TIFF* open(const std::string& path, const char* mode) {
        if (options == nullptr) {
            throw ProjectIOError("GeoTIFF: cannot allocate TIFF open options");
        }
        // The extender must be installed before the handle is created: libtiff
        // invokes it from inside the open path to add our custom fields.
        install_geotiff_tags();
        TIFFOpenOptionsSetErrorHandlerExtR(options, handler, this);
        TIFFOpenOptionsSetWarningHandlerExtR(options, handler, this);
        TIFF* tif = TIFFOpenExt(path.c_str(), mode, options);
        if (tif == nullptr) {
            throw ProjectIOError("GeoTIFF: cannot open '" + path + "'" +
                                 (last_message.empty() ? "" : " (" + last_message + ")"));
        }
        return tif;
    }
};

/// RAII close.
struct TiffCloser {
    TIFF* tif = nullptr;
    TiffCloser() = default;
    ~TiffCloser() {
        if (tif != nullptr) {
            TIFFClose(tif);
        }
    }
    TiffCloser(const TiffCloser&) = delete;
    TiffCloser& operator=(const TiffCloser&) = delete;
};

void validate_grid(const RasterGrid& g, const char* what) {
    if (g.width <= 0 || g.height <= 0) {
        throw ValueError(std::string("GeoTIFF: ") + what + " has non-positive dimensions");
    }
    if (!(g.pixel_size_x > 0.0) || !(g.pixel_size_y > 0.0)) {
        throw ValueError(std::string("GeoTIFF: ") + what + " has non-positive pixel size");
    }
}

/// A GeoKey whose value is stored inline in the directory.
void push_inline_key(std::vector<std::uint16_t>& keys, std::uint16_t id,
                     std::uint16_t value) {
    keys.push_back(id);
    keys.push_back(0);  // TIFFTagLocation: the value is inline
    keys.push_back(1);  // Count
    keys.push_back(value);
}

/// A GeoKey whose value is a string in GeoAsciiParams: the entry points at
/// `offset`, `count` characters including the `|` terminator (libgeotiff's and
/// GDAL's convention).
void push_ascii_key(std::vector<std::uint16_t>& keys, std::string& ascii,
                    std::uint16_t id, const std::string& text) {
    if (text.size() + 1 > 0xFFFFU || ascii.size() + text.size() + 1 > 0xFFFFU) {
        throw ValueError("GeoTIFF: CRS definition is too long for GeoAsciiParams");
    }
    const auto offset = static_cast<std::uint16_t>(ascii.size());
    const auto count = static_cast<std::uint16_t>(text.size() + 1);
    ascii.append(text);
    ascii.push_back('|');
    keys.push_back(id);
    keys.push_back(static_cast<std::uint16_t>(kTagGeoAsciiParams));
    keys.push_back(count);
    keys.push_back(offset);
}

/// The GeoKeyDirectory and the GeoAsciiParams pool it points into.
struct GeoKeyEncoding {
    std::vector<std::uint16_t> keys;
    std::string ascii;
};

/// How the writer chooses the model type, the type key and its citation.
struct GeoKeyPlan {
    std::uint16_t model_type = kModelUserDefined;
    std::uint16_t type_key = 0;      // 2048/3072; 0 = no CRS key
    std::uint16_t type_value = 0;    // EPSG code, or 32767 when user-defined
    std::uint16_t citation_key = 0;  // 2049/3073; 0 = no citation
    std::string citation;            // CRS name, or full WKT2 for a custom CRS
};

GeoKeyPlan plan_geo_keys(const GeoTiffOptions& options) {
    GeoKeyPlan plan;
    const crs::CoordinateSystem* cs = nullptr;
    bool projected = false;
    bool geographic = false;
    int epsg = options.epsg;
#if defined(ALPHASHAPE_USE_PROJ)
    if (options.crs.has_value() && options.crs->is_set()) {
        cs = &*options.crs;
        epsg = cs->epsg();
        const crs::CrsKind kind = cs->kind();
        projected = kind == crs::CrsKind::Projected;
        geographic =
            kind == crs::CrsKind::Geographic2D || kind == crs::CrsKind::Geographic3D;
    }
#endif
    if (cs == nullptr) {
        if (options.epsg == 0) {
            return plan;  // local: model type 32767 and no CRS key
        }
        geographic = is_geographic_epsg(options.epsg);
        projected = !geographic;
    }
    if (projected) {
        plan.model_type = kModelProjected;
        plan.type_key = kKeyProjectedCstType;
        plan.citation_key = kKeyPcsCitation;
    } else if (geographic) {
        plan.model_type = kModelGeographic;
        plan.type_key = kKeyGeographicType;
        plan.citation_key = kKeyGeogCitation;
    } else {
        // Vertical, compound or geocentric: no GeoTIFF model type describes it,
        // and the CRS engine does not expose a compound CRS's horizontal part,
        // so the file stays user-defined and carries the full WKT2 below.
        plan.type_key = kKeyGeographicType;
        plan.citation_key = kKeyGeogCitation;
    }
    // Only a horizontal code that fits the 16-bit key becomes the type value.
    // A custom CRS, a vertical/compound code (which must never masquerade as a
    // horizontal 2048/3072 code) and a code above 65535 are user-defined and
    // carry their WKT2 definition in the citation (GDAL's convention).
    const bool horizontal = projected || geographic;
    const bool code_fits = epsg > 0 && epsg <= 0xFFFF;
    if (horizontal && code_fits) {
        plan.type_value = static_cast<std::uint16_t>(epsg);
#if defined(ALPHASHAPE_USE_PROJ)
        if (cs != nullptr) {
            plan.citation = cs->name();
        }
#endif
    } else {
        plan.type_value = kModelUserDefined;
#if defined(ALPHASHAPE_USE_PROJ)
        if (cs != nullptr) {
            plan.citation = cs->to_wkt();
        }
#endif
    }
    return plan;
}

/// Builds the GeoKeyDirectory (sorted by ascending key id) and the
/// GeoAsciiParams pool its citation entries point into.
GeoKeyEncoding build_geo_keys(const GeoTiffOptions& options) {
    const GeoKeyPlan plan = plan_geo_keys(options);
    const bool has_type = plan.type_key != 0;
    const bool has_citation = has_type && !plan.citation.empty();
    const bool has_vertical = options.vertical_epsg > 0 && options.vertical_epsg <= 0xFFFF;
    const bool has_vertical_citation = !options.vertical_citation.empty();
    const bool has_vertical_units = options.vertical_units > 0 && options.vertical_units <= 0xFFFF;
    GeoKeyEncoding out;
    out.keys = {1, 1, 0,
                static_cast<std::uint16_t>(2 + (has_type ? 1 : 0) + (has_citation ? 1 : 0) +
                                           (has_vertical ? 1 : 0) +
                                           (has_vertical_citation ? 1 : 0) +
                                           (has_vertical_units ? 1 : 0))};
    push_inline_key(out.keys, kKeyGtModelType, plan.model_type);
    push_inline_key(out.keys, kKeyGtRasterType, kRasterTypePixelIsArea);
    if (has_type) {
        push_inline_key(out.keys, plan.type_key, plan.type_value);
        if (has_citation) {
            push_ascii_key(out.keys, out.ascii, plan.citation_key, plan.citation);
        }
    }
    if (has_vertical) {
        push_inline_key(out.keys, kKeyVerticalCsType,
                        static_cast<std::uint16_t>(options.vertical_epsg));
    }
    // Keys stay in ascending id order: 4096, 4097, 4099.
    if (has_vertical_citation) {
        push_ascii_key(out.keys, out.ascii, kKeyVerticalCitation, options.vertical_citation);
    }
    if (has_vertical_units) {
        push_inline_key(out.keys, kKeyVerticalUnits,
                        static_cast<std::uint16_t>(options.vertical_units));
    }
    return out;
}

/// Writes the georeferencing tags shared by all variants.
void write_geo_tags(TIFF* tif, const RasterGrid& g, const GeoTiffOptions& options) {
    const double pixel_scale[3] = {g.pixel_size_x, g.pixel_size_y, 0.0};
    TIFFSetField(tif, kTagModelPixelScale, 3, pixel_scale);
    // PixelIsArea: the tiepoint is the outer top-left corner of pixel (0,0).
    const double tiepoint[6] = {0.0, 0.0, 0.0, g.origin_x, g.origin_y, 0.0};
    TIFFSetField(tif, kTagModelTiepoint, 6, tiepoint);

    GeoKeyEncoding keys = build_geo_keys(options);
    TIFFSetField(tif, kTagGeoKeyDirectory, static_cast<std::uint32_t>(keys.keys.size()),
                 keys.keys.data());
    if (!keys.ascii.empty()) {
        TIFFSetField(tif, kTagGeoAsciiParams, keys.ascii.data());
    }

    if (options.nodata.has_value()) {
        char buffer[64];
        std::snprintf(buffer, sizeof(buffer), "%.17g", *options.nodata);
        TIFFSetField(tif, kTagGdalNodata, buffer);
    }
}

/// The libtiff codec for `options`, validated against the pixel type. Default
/// resolves through the historical `deflate` flag.
std::uint16_t resolve_codec(const GeoTiffOptions& options, bool is_float, int channels) {
    std::uint16_t code = COMPRESSION_NONE;
    switch (options.compression) {
        case GeoTiffCompression::Default:
            code = options.deflate ? COMPRESSION_ADOBE_DEFLATE : COMPRESSION_NONE;
            break;
        case GeoTiffCompression::None:
            code = COMPRESSION_NONE;
            break;
        case GeoTiffCompression::Deflate:
            code = COMPRESSION_ADOBE_DEFLATE;
            break;
        case GeoTiffCompression::Lzw:
            code = COMPRESSION_LZW;
            break;
        case GeoTiffCompression::Packbits:
            code = COMPRESSION_PACKBITS;
            break;
        case GeoTiffCompression::Jpeg:
            code = COMPRESSION_JPEG;
            if (is_float || (channels != 1 && channels != 3)) {
                throw ValueError(
                    "GeoTIFF: JPEG compression needs an 8-bit raster with 1 or 3 channels");
            }
            if (options.jpeg_quality < 1 || options.jpeg_quality > 100) {
                throw ValueError("GeoTIFF: jpeg_quality must be in 1..100");
            }
            break;
    }
    if (code != COMPRESSION_NONE && TIFFFindCODEC(code) == nullptr) {
        throw ValueError("GeoTIFF: this build of libtiff has no codec for the requested "
                         "compression");
    }
    return code;
}

/// Predictor used with `codec`: differencing for Deflate/LZW, none otherwise.
std::uint16_t predictor_for(std::uint16_t codec, bool is_float) {
    if (codec == COMPRESSION_ADOBE_DEFLATE || codec == COMPRESSION_LZW) {
        return is_float ? PREDICTOR_FLOATINGPOINT : PREDICTOR_HORIZONTAL;
    }
    return PREDICTOR_NONE;
}

/// JPEG parameters; call after the photometric interpretation is set. A no-op
/// for every other codec.
void apply_codec_tags(TIFF* tif, std::uint16_t codec, const GeoTiffOptions& options,
                      int channels) {
    if (codec != COMPRESSION_JPEG) {
        return;
    }
    TIFFSetField(tif, TIFFTAG_JPEGQUALITY, options.jpeg_quality);
    if (channels == 3) {
        TIFFSetField(tif, TIFFTAG_JPEGCOLORMODE, JPEGCOLORMODE_RGB);
        if (options.jpeg_quality >= 90) {
            TIFFSetField(tif, TIFFTAG_YCBCRSUBSAMPLING, 1, 1);
        }
    }
}

/// The layout choices (tiling, compression) common to both writers.
void apply_common_tags(TIFF* tif, int width, int height, const GeoTiffOptions& options,
                       int samples_per_pixel, int bits_per_sample, std::uint16_t codec) {
    if (options.tiled) {
        TIFFSetField(tif, TIFFTAG_TILEWIDTH, options.tile_size);
        TIFFSetField(tif, TIFFTAG_TILELENGTH, options.tile_size);
    } else if (options.strip_height > 0) {
        TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, static_cast<std::uint32_t>(options.strip_height));
    }
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, static_cast<std::uint32_t>(width));
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, static_cast<std::uint32_t>(height));
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, samples_per_pixel);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, bits_per_sample);
    TIFFSetField(tif, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_COMPRESSION, codec);
}

/// Opens for writing, choosing BigTIFF when the raw payload would overflow a
/// classic 4 GB TIFF. Registering the tags happens inside.
TIFF* open_for_write(const std::string& path, std::uint64_t raw_bytes, TiffOpener& opener,
                     bool force_bigtiff = false) {
    const char* mode = force_bigtiff || raw_bytes > (std::uint64_t{7} << 29) ? "w8" : "w";
    return opener.open(path, mode);
}

// ---------------------------------------------------------------------------
// Cloud-Optimized layout
//
// Every IFD (full resolution first, then each overview) is placed ahead of all
// pixel data, tile-offset arrays and other out-of-line tag values included;
// the tiles follow, overviews from the smallest up and the full-resolution
// tiles last. libtiff cannot place directories before data, so the pixels are
// first compressed into a sibling scratch file by libtiff (one directory per
// level) and then streamed, as raw compressed tiles, into the final file next
// to hand-built directories. Only one tile is held in memory at a time.
// ---------------------------------------------------------------------------

/// A requested strip height means a stripped layout, whatever `tiled` says.
GeoTiffOptions normalized_options(const GeoTiffOptions& requested) {
    if (requested.strip_height < 0) {
        throw ValueError("GeoTIFF: strip_height must not be negative");
    }
    GeoTiffOptions options = requested;
    if (options.strip_height > 0) {
        options.tiled = false;
    }
    return options;
}

bool uses_cog_layout(const GeoTiffOptions& options) {
    return options.cog || options.overview_levels != 0;
}

constexpr std::uint16_t kTypeAscii = 2;
constexpr std::uint16_t kTypeShort = 3;
constexpr std::uint16_t kTypeLong = 4;
constexpr std::uint16_t kTypeUndefined = 7;
constexpr std::uint16_t kTypeDouble = 12;
constexpr std::uint16_t kTypeLong8 = 16;

std::size_t type_size(std::uint16_t type) {
    switch (type) {
        case kTypeShort:
            return 2;
        case kTypeLong:
            return 4;
        case kTypeDouble:
        case kTypeLong8:
            return 8;
        default:
            return 1;
    }
}

void put_le(std::vector<std::uint8_t>& out, std::uint64_t value, std::size_t bytes) {
    for (std::size_t i = 0; i < bytes; ++i) {
        out.push_back(static_cast<std::uint8_t>((value >> (8U * i)) & 0xFFU));
    }
}

void store_le(std::vector<std::uint8_t>& buffer, std::uint64_t pos, std::uint64_t value,
              std::size_t bytes) {
    for (std::size_t i = 0; i < bytes; ++i) {
        buffer[static_cast<std::size_t>(pos) + i] =
            static_cast<std::uint8_t>((value >> (8U * i)) & 0xFFU);
    }
}

/// One directory entry with its value already encoded little-endian.
struct IfdEntry {
    std::uint16_t tag = 0;
    std::uint16_t type = kTypeShort;
    std::uint64_t count = 0;
    std::vector<std::uint8_t> bytes;
};

IfdEntry shorts_entry(std::uint32_t tag, const std::vector<std::uint16_t>& values) {
    IfdEntry e;
    e.tag = static_cast<std::uint16_t>(tag);
    e.type = kTypeShort;
    e.count = values.size();
    for (const std::uint16_t v : values) {
        put_le(e.bytes, v, 2);
    }
    return e;
}

IfdEntry long_entry(std::uint32_t tag, std::uint32_t value) {
    IfdEntry e;
    e.tag = static_cast<std::uint16_t>(tag);
    e.type = kTypeLong;
    e.count = 1;
    put_le(e.bytes, value, 4);
    return e;
}

IfdEntry doubles_entry(std::uint32_t tag, const std::vector<double>& values) {
    IfdEntry e;
    e.tag = static_cast<std::uint16_t>(tag);
    e.type = kTypeDouble;
    e.count = values.size();
    for (const double v : values) {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        put_le(e.bytes, bits, 8);
    }
    return e;
}

/// ASCII value including its terminating NUL.
IfdEntry ascii_entry(std::uint32_t tag, const std::string& text) {
    IfdEntry e;
    e.tag = static_cast<std::uint16_t>(tag);
    e.type = kTypeAscii;
    e.count = text.size() + 1;
    e.bytes.assign(text.begin(), text.end());
    e.bytes.push_back(0);
    return e;
}

IfdEntry raw_entry(std::uint32_t tag, std::uint16_t type, const std::uint8_t* data,
                   std::size_t size) {
    IfdEntry e;
    e.tag = static_cast<std::uint16_t>(tag);
    e.type = type;
    e.count = size / type_size(type);
    e.bytes.assign(data, data + size);
    return e;
}

/// What the layout needs to know about one level.
struct CogLevel {
    int width = 0;
    int height = 0;
    std::vector<IfdEntry> entries;  // everything except the offset/byte-count arrays
    bool stripped = false;          // strips instead of tiles
    std::vector<std::uint64_t> byte_counts;
};

/// The level's entries plus the two strile arrays, sorted by tag.
std::vector<IfdEntry> assemble_entries(const CogLevel& level, bool big,
                                       const std::vector<std::uint64_t>& tile_offsets) {
    std::vector<IfdEntry> all = level.entries;
    IfdEntry offsets;
    offsets.tag = static_cast<std::uint16_t>(level.stripped ? TIFFTAG_STRIPOFFSETS
                                                            : TIFFTAG_TILEOFFSETS);
    offsets.type = big ? kTypeLong8 : kTypeLong;
    offsets.count = level.byte_counts.size();
    IfdEntry counts;
    counts.tag = static_cast<std::uint16_t>(level.stripped ? TIFFTAG_STRIPBYTECOUNTS
                                                           : TIFFTAG_TILEBYTECOUNTS);
    counts.type = offsets.type;
    counts.count = level.byte_counts.size();
    const std::size_t width = big ? 8U : 4U;
    for (std::size_t t = 0; t < level.byte_counts.size(); ++t) {
        const std::uint64_t offset = t < tile_offsets.size() ? tile_offsets[t] : std::uint64_t{0};
        put_le(offsets.bytes, offset, width);
        put_le(counts.bytes, level.byte_counts[t], width);
    }
    all.push_back(std::move(offsets));
    all.push_back(std::move(counts));
    std::sort(all.begin(), all.end(),
              [](const IfdEntry& a, const IfdEntry& b) { return a.tag < b.tag; });
    return all;
}

std::uint64_t align8(std::uint64_t v) { return (v + 7U) & ~std::uint64_t{7}; }

struct CogLayout {
    bool big = false;
    std::vector<std::uint64_t> ifd_offset;
    std::vector<std::vector<std::uint64_t>> blob_offset;  // per level, per entry; 0 = inline
    std::vector<std::vector<std::uint64_t>> tile_offset;  // per level
    std::uint64_t data_start = 0;
    std::uint64_t total = 0;
};

CogLayout compute_layout(const std::vector<CogLevel>& levels, bool big) {
    CogLayout layout;
    layout.big = big;
    const std::uint64_t inline_cap = big ? 8U : 4U;
    std::uint64_t pos = big ? 16U : 8U;
    const std::size_t n_levels = levels.size();
    layout.ifd_offset.resize(n_levels);
    layout.blob_offset.resize(n_levels);
    layout.tile_offset.resize(n_levels);
    std::vector<std::vector<IfdEntry>> entries(n_levels);
    for (std::size_t i = 0; i < n_levels; ++i) {
        entries[i] = assemble_entries(levels[i], big, {});
        layout.ifd_offset[i] = pos;
        const std::uint64_t n = entries[i].size();
        pos += big ? 8U + 20U * n + 8U : 2U + 12U * n + 4U;
    }
    for (std::size_t i = 0; i < n_levels; ++i) {
        layout.blob_offset[i].assign(entries[i].size(), 0);
        for (std::size_t e = 0; e < entries[i].size(); ++e) {
            if (entries[i][e].bytes.size() > inline_cap) {
                pos = align8(pos);
                layout.blob_offset[i][e] = pos;
                pos += entries[i][e].bytes.size();
            }
        }
    }
    pos = align8(pos);
    layout.data_start = pos;
    for (std::size_t k = n_levels; k-- > 0;) {
        layout.tile_offset[k].resize(levels[k].byte_counts.size());
        for (std::size_t t = 0; t < levels[k].byte_counts.size(); ++t) {
            layout.tile_offset[k][t] = pos;
            pos += levels[k].byte_counts[t];
        }
    }
    layout.total = pos;
    return layout;
}

/// Header, all IFDs and out-of-line values, as laid out by `layout`.
std::vector<std::uint8_t> serialize_head(const std::vector<CogLevel>& levels,
                                         const CogLayout& layout) {
    const bool big = layout.big;
    std::vector<std::uint8_t> head;
    head.push_back('I');
    head.push_back('I');
    if (big) {
        put_le(head, 43, 2);
        put_le(head, 8, 2);
        put_le(head, 0, 2);
        put_le(head, layout.ifd_offset[0], 8);
    } else {
        put_le(head, 42, 2);
        put_le(head, layout.ifd_offset[0], 4);
    }
    head.resize(static_cast<std::size_t>(layout.data_start), 0);
    const std::size_t inline_cap = big ? 8U : 4U;
    for (std::size_t i = 0; i < levels.size(); ++i) {
        const std::vector<IfdEntry> entries =
            assemble_entries(levels[i], big, layout.tile_offset[i]);
        std::uint64_t pos = layout.ifd_offset[i];
        store_le(head, pos, entries.size(), big ? 8U : 2U);
        pos += big ? 8U : 2U;
        for (std::size_t e = 0; e < entries.size(); ++e) {
            const IfdEntry& entry = entries[e];
            store_le(head, pos, entry.tag, 2);
            store_le(head, pos + 2, entry.type, 2);
            store_le(head, pos + 4, entry.count, big ? 8U : 4U);
            pos += big ? 12U : 8U;
            if (entry.bytes.size() <= inline_cap) {
                for (std::size_t b = 0; b < entry.bytes.size(); ++b) {
                    head[static_cast<std::size_t>(pos) + b] = entry.bytes[b];
                }
            } else {
                const std::uint64_t at = layout.blob_offset[i][e];
                store_le(head, pos, at, inline_cap);
                std::copy(entry.bytes.begin(), entry.bytes.end(),
                          head.begin() + static_cast<std::ptrdiff_t>(at));
            }
            pos += inline_cap;
        }
        const std::uint64_t next =
            i + 1 < levels.size() ? layout.ifd_offset[i + 1] : std::uint64_t{0};
        store_le(head, pos, next, big ? 8U : 4U);
    }
    return head;
}

/// Pixel storage for one level: the caller's raster for level 0, an owned
/// reduction for the overviews.
template <typename T>
struct CogPlane {
    int width = 0;
    int height = 0;
    std::vector<T> owned;
    const T* data = nullptr;
};

/// 2x2 mean of a float level. Cells that are NaN or equal the nodata value do
/// not contribute; a block with no valid cell stays nodata (0 without one).
std::vector<float> halve_level(const float* src, int w, int h, int /*channels*/,
                               const std::optional<double>& nodata) {
    const int ow = (w + 1) / 2;
    const int oh = (h + 1) / 2;
    const float nd = nodata.has_value() ? static_cast<float>(*nodata) : 0.0F;
    std::vector<float> out(static_cast<std::size_t>(ow) * static_cast<std::size_t>(oh), nd);
    for (int y = 0; y < oh; ++y) {
        for (int x = 0; x < ow; ++x) {
            double sum = 0.0;
            int n = 0;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const int yy = 2 * y + dy;
                    const int xx = 2 * x + dx;
                    if (yy >= h || xx >= w) {
                        continue;
                    }
                    const float v = src[static_cast<std::size_t>(yy) * static_cast<std::size_t>(w) +
                                        static_cast<std::size_t>(xx)];
                    // "Equals nodata" written without ==, which -Wfloat-equal dislikes.
                    if (std::isnan(v) || (nodata.has_value() && !(v < nd) && !(v > nd))) {
                        continue;
                    }
                    sum += static_cast<double>(v);
                    ++n;
                }
            }
            if (n > 0) {
                out[static_cast<std::size_t>(y) * static_cast<std::size_t>(ow) +
                    static_cast<std::size_t>(x)] = static_cast<float>(sum / static_cast<double>(n));
            }
        }
    }
    return out;
}

/// 2x2 mean of an 8-bit level. With an alpha channel the colour channels are
/// alpha-weighted so transparent pixels do not darken the edges.
std::vector<std::uint8_t> halve_level(const std::uint8_t* src, int w, int h, int channels,
                                      const std::optional<double>& /*nodata*/) {
    const int ow = (w + 1) / 2;
    const int oh = (h + 1) / 2;
    const std::size_t ch = static_cast<std::size_t>(channels);
    std::vector<std::uint8_t> out(
        static_cast<std::size_t>(ow) * static_cast<std::size_t>(oh) * ch, 0);
    for (int y = 0; y < oh; ++y) {
        for (int x = 0; x < ow; ++x) {
            const std::uint8_t* px[4] = {nullptr, nullptr, nullptr, nullptr};
            std::size_t n = 0;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const int yy = 2 * y + dy;
                    const int xx = 2 * x + dx;
                    if (yy < h && xx < w) {
                        px[n++] = src + (static_cast<std::size_t>(yy) * static_cast<std::size_t>(w) +
                                         static_cast<std::size_t>(xx)) *
                                            ch;
                    }
                }
            }
            std::uint8_t* dst = out.data() + (static_cast<std::size_t>(y) *
                                                  static_cast<std::size_t>(ow) +
                                              static_cast<std::size_t>(x)) *
                                                 ch;
            std::uint32_t alpha_sum = 0;
            if (channels == 4) {
                for (std::size_t i = 0; i < n; ++i) {
                    alpha_sum += static_cast<std::uint32_t>(px[i][3]);
                }
            }
            const auto count = static_cast<std::uint32_t>(n);
            for (std::size_t c = 0; c < ch; ++c) {
                std::uint32_t sum = 0;
                if (channels == 4 && c < 3 && alpha_sum > 0) {
                    for (std::size_t i = 0; i < n; ++i) {
                        sum += static_cast<std::uint32_t>(px[i][c]) *
                               static_cast<std::uint32_t>(px[i][3]);
                    }
                    dst[c] = static_cast<std::uint8_t>((sum + alpha_sum / 2U) / alpha_sum);
                } else {
                    for (std::size_t i = 0; i < n; ++i) {
                        sum += static_cast<std::uint32_t>(px[i][c]);
                    }
                    dst[c] = static_cast<std::uint8_t>((sum + count / 2U) / count);
                }
            }
        }
    }
    return out;
}

/// 2x2 mean of a 16-bit level, rounded. Cells equal to the nodata value do not
/// contribute; a block with no valid cell stays nodata (0 without one).
std::vector<std::uint16_t> halve_level(const std::uint16_t* src, int w, int h, int channels,
                                       const std::optional<double>& nodata) {
    const int ow = (w + 1) / 2;
    const int oh = (h + 1) / 2;
    const std::size_t ch = static_cast<std::size_t>(channels);
    const std::uint16_t nd =
        nodata.has_value() ? static_cast<std::uint16_t>(*nodata) : std::uint16_t{0};
    std::vector<std::uint16_t> out(
        static_cast<std::size_t>(ow) * static_cast<std::size_t>(oh) * ch, nd);
    for (int y = 0; y < oh; ++y) {
        for (int x = 0; x < ow; ++x) {
            std::uint16_t* dst = out.data() + (static_cast<std::size_t>(y) *
                                                   static_cast<std::size_t>(ow) +
                                               static_cast<std::size_t>(x)) *
                                                  ch;
            for (std::size_t c = 0; c < ch; ++c) {
                std::uint32_t sum = 0;
                std::uint32_t n = 0;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        const int yy = 2 * y + dy;
                        const int xx = 2 * x + dx;
                        if (yy >= h || xx >= w) {
                            continue;
                        }
                        const std::uint16_t v =
                            src[(static_cast<std::size_t>(yy) * static_cast<std::size_t>(w) +
                                 static_cast<std::size_t>(xx)) *
                                    ch +
                                c];
                        if (nodata.has_value() && v == nd) {
                            continue;
                        }
                        sum += v;
                        ++n;
                    }
                }
                if (n > 0) {
                    dst[c] = static_cast<std::uint16_t>((sum + n / 2U) / n);
                }
            }
        }
    }
    return out;
}

template <typename T>
T pad_value(const std::optional<double>& nodata) {
    return nodata.has_value() ? static_cast<T>(*nodata) : T{0};
}

/// Writes every tile of one level, padding the partial edge tiles.
template <typename T>
void write_level_tiles(TIFF* tif, const T* data, int width, int height, int channels, int ts,
                       T pad, const std::string& path) {
    const std::size_t ch = static_cast<std::size_t>(channels);
    const std::size_t tile_row = static_cast<std::size_t>(ts) * ch;
    std::vector<T> tile(static_cast<std::size_t>(ts) * tile_row, pad);
    for (int y = 0; y < height; y += ts) {
        for (int x = 0; x < width; x += ts) {
            const int copy_w = std::min(ts, width - x);
            const int copy_h = std::min(ts, height - y);
            std::fill(tile.begin(), tile.end(), pad);
            for (int ty = 0; ty < copy_h; ++ty) {
                const T* src = data + (static_cast<std::size_t>(y + ty) *
                                           static_cast<std::size_t>(width) +
                                       static_cast<std::size_t>(x)) *
                                          ch;
                std::copy(src, src + static_cast<std::size_t>(copy_w) * ch,
                          tile.data() + static_cast<std::size_t>(ty) * tile_row);
            }
            if (TIFFWriteTile(tif, tile.data(), static_cast<std::uint32_t>(x),
                              static_cast<std::uint32_t>(y), 0, 0) < 0) {
                throw ProjectIOError("GeoTIFF: failed to write a tile for '" + path + "'");
            }
        }
    }
}

/// Removes the scratch file however the writer exits.
struct ScratchGuard {
    std::string path;
    ScratchGuard() = default;
    explicit ScratchGuard(std::string p) : path(std::move(p)) {}
    ScratchGuard(const ScratchGuard&) = delete;
    ScratchGuard& operator=(const ScratchGuard&) = delete;
    ~ScratchGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

/// Width and height of one level of a Cloud-Optimized layout.
// TEMPORARY rss trace
inline void rss_trace(const char* what, std::size_t a = 0) {
    if (std::getenv("ALPHASHAPE_COG_RSS_TRACE") != nullptr) {
        std::fprintf(stderr, "[cog-rss] %s %zu: %.1f MB\n", what, a,
                     static_cast<double>(platform::current_resident_set_bytes()) / 1048576.0);
    }
}

struct CogDim {
    int width = 0;
    int height = 0;
};

/// Pass 2 of the Cloud-Optimized writer: reads the compressed tile sizes and the
/// per-level codec tags back from the scratch file (one directory per level,
/// full resolution first) and writes the final file with every directory ahead
/// of the pixel data.
template <typename T>
void finish_cog(const std::string& path, const std::string& scratch_path,
                const std::vector<CogDim>& planes, const RasterGrid& grid, int channels,
                const GeoTiffOptions& options, std::uint16_t codec) {
    constexpr bool kIsFloat = std::is_same<T, float>::value;
    constexpr int kBits = static_cast<int>(sizeof(T) * 8U);
    constexpr std::uint16_t kSampleFormat = kIsFloat ? SAMPLEFORMAT_IEEEFP : SAMPLEFORMAT_UINT;
    constexpr bool kIsU16 = std::is_same<T, std::uint16_t>::value;
    const int ts = options.tile_size;
    // Pass 2: read the compressed strile sizes and per-level codec tags back.
    rss_trace("finish_cog start");
    TiffOpener reader;
    TiffCloser reader_close;
    reader_close.tif = reader.open(scratch_path, "r");
    TIFF* scratch_tif = reader_close.tif;
    if (TIFFIsBigEndian(scratch_tif) != 0) {
        throw ProjectIOError("GeoTIFF: the Cloud-Optimized writer needs a little-endian host");
    }
    const GeoKeyEncoding geo = build_geo_keys(options);
    std::vector<CogLevel> levels(planes.size());
    const auto samples = static_cast<std::uint16_t>(channels);
    for (std::size_t k = 0; k < planes.size(); ++k) {
        if (TIFFSetDirectory(scratch_tif, static_cast<tdir_t>(k)) != 1) {
            throw ProjectIOError("GeoTIFF: cannot revisit a scratch directory");
        }
        CogLevel& level = levels[k];
        level.width = planes[k].width;
        level.height = planes[k].height;
        const std::uint32_t n_tiles = TIFFNumberOfTiles(scratch_tif);
        std::uint64_t* counts = nullptr;
        if (TIFFGetField(scratch_tif, TIFFTAG_TILEBYTECOUNTS, &counts) == 0 || counts == nullptr) {
            throw ProjectIOError("GeoTIFF: scratch file has no tile byte counts");
        }
        level.byte_counts.assign(counts, counts + n_tiles);

        std::uint16_t photometric = PHOTOMETRIC_MINISBLACK;
        TIFFGetFieldDefaulted(scratch_tif, TIFFTAG_PHOTOMETRIC, &photometric);
        std::uint16_t predictor = PREDICTOR_NONE;
        TIFFGetFieldDefaulted(scratch_tif, TIFFTAG_PREDICTOR, &predictor);

        std::vector<IfdEntry>& entries = level.entries;
        if (k > 0) {
            entries.push_back(long_entry(TIFFTAG_SUBFILETYPE, FILETYPE_REDUCEDIMAGE));
        }
        entries.push_back(long_entry(TIFFTAG_IMAGEWIDTH, static_cast<std::uint32_t>(level.width)));
        entries.push_back(
            long_entry(TIFFTAG_IMAGELENGTH, static_cast<std::uint32_t>(level.height)));
        entries.push_back(shorts_entry(
            TIFFTAG_BITSPERSAMPLE,
            std::vector<std::uint16_t>(samples, static_cast<std::uint16_t>(kBits))));
        entries.push_back(shorts_entry(TIFFTAG_COMPRESSION, std::vector<std::uint16_t>{codec}));
        entries.push_back(
            shorts_entry(TIFFTAG_PHOTOMETRIC, std::vector<std::uint16_t>{photometric}));
        entries.push_back(shorts_entry(
            TIFFTAG_ORIENTATION, std::vector<std::uint16_t>{static_cast<std::uint16_t>(ORIENTATION_TOPLEFT)}));
        entries.push_back(
            shorts_entry(TIFFTAG_SAMPLESPERPIXEL, std::vector<std::uint16_t>{samples}));
        entries.push_back(shorts_entry(
            TIFFTAG_PLANARCONFIG, std::vector<std::uint16_t>{static_cast<std::uint16_t>(PLANARCONFIG_CONTIG)}));
        if (predictor != PREDICTOR_NONE) {
            entries.push_back(
                shorts_entry(TIFFTAG_PREDICTOR, std::vector<std::uint16_t>{predictor}));
        }
        entries.push_back(long_entry(TIFFTAG_TILEWIDTH, static_cast<std::uint32_t>(ts)));
        entries.push_back(long_entry(TIFFTAG_TILELENGTH, static_cast<std::uint32_t>(ts)));
        if (!kIsFloat && !kIsU16 && channels == 4) {
            entries.push_back(shorts_entry(
                TIFFTAG_EXTRASAMPLES,
                std::vector<std::uint16_t>{static_cast<std::uint16_t>(EXTRASAMPLE_UNASSALPHA)}));
        }
        entries.push_back(shorts_entry(TIFFTAG_SAMPLEFORMAT,
                                       std::vector<std::uint16_t>(samples, kSampleFormat)));
        std::uint32_t tables_len = 0;
        const void* tables = nullptr;
        if (codec == COMPRESSION_JPEG &&
            TIFFGetField(scratch_tif, TIFFTAG_JPEGTABLES, &tables_len, &tables) != 0 &&
            tables != nullptr && tables_len > 0) {
            entries.push_back(raw_entry(TIFFTAG_JPEGTABLES, kTypeUndefined,
                                        static_cast<const std::uint8_t*>(tables), tables_len));
        }
        if (codec == COMPRESSION_JPEG && channels == 3) {
            std::uint16_t sub_h = 2;
            std::uint16_t sub_v = 2;
            TIFFGetFieldDefaulted(scratch_tif, TIFFTAG_YCBCRSUBSAMPLING, &sub_h, &sub_v);
            entries.push_back(
                shorts_entry(TIFFTAG_YCBCRSUBSAMPLING, std::vector<std::uint16_t>{sub_h, sub_v}));
        }
        if (k == 0) {
            entries.push_back(doubles_entry(kTagModelPixelScale,
                                            {grid.pixel_size_x, grid.pixel_size_y, 0.0}));
            entries.push_back(doubles_entry(
                kTagModelTiepoint, {0.0, 0.0, 0.0, grid.origin_x, grid.origin_y, 0.0}));
            entries.push_back(shorts_entry(kTagGeoKeyDirectory, geo.keys));
            if (!geo.ascii.empty()) {
                entries.push_back(ascii_entry(kTagGeoAsciiParams, geo.ascii));
            }
            if (options.nodata.has_value()) {
                char buffer[64];
                std::snprintf(buffer, sizeof(buffer), "%.17g", *options.nodata);
                entries.push_back(ascii_entry(kTagGdalNodata, buffer));
            }
        }
    }

    rss_trace("finish_cog levels read");
    // Layout: classic unless forced or the payload overflows 32-bit offsets.
    CogLayout layout = compute_layout(levels, options.bigtiff);
    if (!layout.big && layout.total > std::uint64_t{0xFFFFFFFFU}) {
        layout = compute_layout(levels, true);
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw ProjectIOError("GeoTIFF: cannot open '" + path + "' for writing");
    }
    const std::vector<std::uint8_t> head = serialize_head(levels, layout);
    out.write(reinterpret_cast<const char*>(head.data()),
              static_cast<std::streamsize>(head.size()));

    // Data: overviews smallest first, the full-resolution tiles last.
    std::vector<std::uint8_t> buffer;
    for (std::size_t k = levels.size(); k-- > 0;) {
        if (TIFFSetDirectory(scratch_tif, static_cast<tdir_t>(k)) != 1) {
            throw ProjectIOError("GeoTIFF: cannot revisit a scratch directory");
        }
        for (std::size_t t = 0; t < levels[k].byte_counts.size(); ++t) {
            const auto size = static_cast<tmsize_t>(levels[k].byte_counts[t]);
            buffer.resize(static_cast<std::size_t>(size));
            if (TIFFReadRawTile(scratch_tif, static_cast<std::uint32_t>(t), buffer.data(), size) !=
                size) {
                throw ProjectIOError("GeoTIFF: failed to read back a compressed tile");
            }
            out.write(reinterpret_cast<const char*>(buffer.data()),
                      static_cast<std::streamsize>(buffer.size()));
            if (t % 2000 == 0) {
                rss_trace("copy level/tile", k * 100000 + t);
            }
        }
    }
    rss_trace("finish_cog copied");
    out.flush();
    if (!out) {
        throw ProjectIOError("GeoTIFF: failed to write '" + path + "'");
    }
}

template <typename T>
void write_cog(const std::string& path, const T* base, const RasterGrid& grid, int channels,
               const GeoTiffOptions& options, std::uint16_t codec) {
    constexpr bool kIsFloat = std::is_same<T, float>::value;
    constexpr int kBits = static_cast<int>(sizeof(T) * 8U);
    constexpr std::uint16_t kSampleFormat = kIsFloat ? SAMPLEFORMAT_IEEEFP : SAMPLEFORMAT_UINT;
    // A 16-bit multiband raster is not an RGB image: it is written as
    // MINISBLACK with no extra samples, whatever its channel count.
    constexpr bool kIsU16 = std::is_same<T, std::uint16_t>::value;
    if (!options.tiled) {
        throw ValueError("GeoTIFF: the Cloud-Optimized layout needs a tiled GeoTIFF");
    }
    const int ts = options.tile_size;
    constexpr int kMaxLevels = 30;
    if (options.overview_levels > kMaxLevels) {
        throw ValueError("GeoTIFF: too many overview levels requested");
    }
    int overviews = options.overview_levels;
    if (overviews < 0) {
        overviews = 0;
        int edge = std::max(grid.width, grid.height);
        while (edge > ts && overviews < kMaxLevels) {
            edge = (edge + 1) / 2;
            ++overviews;
        }
    }

    std::vector<CogPlane<T>> planes(static_cast<std::size_t>(overviews) + 1U);
    planes[0].width = grid.width;
    planes[0].height = grid.height;
    planes[0].data = base;
    for (std::size_t k = 1; k < planes.size(); ++k) {
        const CogPlane<T>& prev = planes[k - 1];
        if (prev.width <= 1 && prev.height <= 1) {
            throw ValueError("GeoTIFF: the raster is too small for that many overview levels");
        }
        planes[k].width = (prev.width + 1) / 2;
        planes[k].height = (prev.height + 1) / 2;
        planes[k].owned = halve_level(prev.data, prev.width, prev.height, channels, options.nodata);
        planes[k].data = planes[k].owned.data();
    }

    std::uint64_t raw_total = 0;
    for (const CogPlane<T>& plane : planes) {
        raw_total += static_cast<std::uint64_t>(plane.width) *
                     static_cast<std::uint64_t>(plane.height) *
                     static_cast<std::uint64_t>(channels) * sizeof(T);
    }

    // Pass 1: libtiff compresses every level into a scratch file.
    const ScratchGuard scratch(path + ".cogpart");
    {
        TiffOpener opener;
        TiffCloser close;
        const bool big_scratch = options.bigtiff || raw_total > (std::uint64_t{7} << 29);
        close.tif = opener.open(scratch.path, big_scratch ? "w8" : "w");
        TIFF* tif = close.tif;
        const T pad = pad_value<T>(options.nodata);
        const std::uint16_t predictor = predictor_for(codec, kIsFloat);
        for (const CogPlane<T>& plane : planes) {
            apply_common_tags(tif, plane.width, plane.height, options, channels, kBits, codec);
            TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, static_cast<int>(kSampleFormat));
            TIFFSetField(tif, TIFFTAG_PHOTOMETRIC,
                         channels == 1 || kIsFloat || kIsU16 ? PHOTOMETRIC_MINISBLACK
                                                             : PHOTOMETRIC_RGB);
            if (!kIsFloat && !kIsU16 && channels == 4) {
                const std::uint16_t extra = EXTRASAMPLE_UNASSALPHA;
                TIFFSetField(tif, TIFFTAG_EXTRASAMPLES, 1, &extra);
            }
            apply_codec_tags(tif, codec, options, channels);
            if (predictor != PREDICTOR_NONE) {
                TIFFSetField(tif, TIFFTAG_PREDICTOR, static_cast<int>(predictor));
            }
            write_level_tiles<T>(tif, plane.data, plane.width, plane.height, channels, ts, pad,
                                 path);
            if (TIFFWriteDirectory(tif) != 1) {
                throw ProjectIOError("GeoTIFF: failed to write a directory for '" + path + "'");
            }
        }
    }

    std::vector<CogDim> dims(planes.size());
    for (std::size_t k = 0; k < planes.size(); ++k) {
        dims[k] = CogDim{planes[k].width, planes[k].height};
    }
    finish_cog<T>(path, scratch.path, dims, grid, channels, options, codec);
}

// ---------------------------------------------------------------------------
// Streaming strip writer with overviews
//
// The base image arrives as bands of full-width rows from a provider. Every
// row is also fed to a chain of overview levels: two rows of level k make one
// row of level k+1 (a nodata-aware 2x2 mean), so each level holds one strip and
// at most one pending row, whatever the raster size. A finished strip is
// compressed and appended to the file at once; the directories (base image
// first, then the reduced-resolution subfiles) are written into a block
// reserved at the front once every strip offset is known.
// ---------------------------------------------------------------------------

/// Overview levels of the streaming strip writer for `options.overview_levels`
/// (> 0 = exactly N, < 0 = as many halvings as keep the smaller level at 256
/// pixels or more on its longer edge).
int strip_overview_count(const GeoTiffOptions& options, int width, int height) {
    constexpr int kMaxLevels = 30;
    if (options.overview_levels > kMaxLevels) {
        throw ValueError("GeoTIFF: too many overview levels requested");
    }
    if (options.overview_levels >= 0) {
        return options.overview_levels;
    }
    int count = 0;
    int edge = std::max(width, height);
    while (count < kMaxLevels && (edge + 1) / 2 >= 256) {
        edge = (edge + 1) / 2;
        ++count;
    }
    return count;
}

/// One output row of the next level from two rows of this one (`b` is null for
/// the odd last row). Float and 16-bit cells equal to nodata (and NaN floats)
/// do not contribute; a block with no valid cell becomes nodata (0 without
/// one). 8-bit RGBA colour is alpha-weighted, like the whole-raster reduction.
template <typename T>
void halve_pair(const T* a, const T* b, int w, int channels, const std::optional<double>& nodata,
                T* out) {
    const int ow = (w + 1) / 2;
    const std::size_t ch = static_cast<std::size_t>(channels);
    [[maybe_unused]] const T nd = nodata.has_value() ? static_cast<T>(*nodata) : T{0};
    for (int x = 0; x < ow; ++x) {
        const T* px[4] = {nullptr, nullptr, nullptr, nullptr};
        std::size_t n = 0;
        for (const T* row : {a, b}) {
            if (row == nullptr) {
                continue;
            }
            for (int dx = 0; dx < 2; ++dx) {
                const int xx = 2 * x + dx;
                if (xx < w) {
                    px[n++] = row + static_cast<std::size_t>(xx) * ch;
                }
            }
        }
        T* dst = out + static_cast<std::size_t>(x) * ch;
        [[maybe_unused]] std::uint32_t alpha_sum = 0;
        if constexpr (std::is_same<T, std::uint8_t>::value) {
            if (channels == 4) {
                for (std::size_t i = 0; i < n; ++i) {
                    alpha_sum += static_cast<std::uint32_t>(px[i][3]);
                }
            }
        }
        for (std::size_t c = 0; c < ch; ++c) {
            if constexpr (std::is_same<T, float>::value) {
                double sum = 0.0;
                int count = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    const float v = px[i][c];
                    // "Equals nodata" written without ==, which -Wfloat-equal dislikes.
                    if (std::isnan(v) || (nodata.has_value() && !(v < nd) && !(v > nd))) {
                        continue;
                    }
                    sum += static_cast<double>(v);
                    ++count;
                }
                dst[c] = count > 0 ? static_cast<float>(sum / static_cast<double>(count)) : nd;
            } else if constexpr (std::is_same<T, std::uint16_t>::value) {
                std::uint32_t sum = 0;
                std::uint32_t count = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    const std::uint16_t v = px[i][c];
                    if (nodata.has_value() && v == nd) {
                        continue;
                    }
                    sum += v;
                    ++count;
                }
                dst[c] = count > 0 ? static_cast<std::uint16_t>((sum + count / 2U) / count) : nd;
            } else {
                std::uint32_t sum = 0;
                if (channels == 4 && c < 3 && alpha_sum > 0) {
                    for (std::size_t i = 0; i < n; ++i) {
                        sum += static_cast<std::uint32_t>(px[i][c]) *
                               static_cast<std::uint32_t>(px[i][3]);
                    }
                    dst[c] = static_cast<std::uint8_t>((sum + alpha_sum / 2U) / alpha_sum);
                } else {
                    for (std::size_t i = 0; i < n; ++i) {
                        sum += static_cast<std::uint32_t>(px[i][c]);
                    }
                    const auto count = static_cast<std::uint32_t>(n);
                    dst[c] = static_cast<std::uint8_t>((sum + count / 2U) / count);
                }
            }
        }
    }
}

/// TIFF predictor 2 on one row, in place (wrapping per-channel differences).
template <typename T>
void horizontal_predict_row(T* row, int width, int channels) {
    const std::size_t ch = static_cast<std::size_t>(channels);
    for (std::size_t i = static_cast<std::size_t>(width) * ch; i-- > ch;) {
        row[i] = static_cast<T>(row[i] - row[i - ch]);
    }
}

/// TIFF predictor 3 on one row of floats: the bytes are regrouped into planes
/// of equal significance (most significant first), then differenced.
void floating_predict_row(const float* row, int width, int channels, std::uint8_t* out) {
    const std::size_t ch = static_cast<std::size_t>(channels);
    const std::size_t samples = static_cast<std::size_t>(width) * ch;
    for (std::size_t i = 0; i < samples; ++i) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, row + i, sizeof(bits));
        out[i] = static_cast<std::uint8_t>((bits >> 24U) & 0xFFU);
        out[samples + i] = static_cast<std::uint8_t>((bits >> 16U) & 0xFFU);
        out[2U * samples + i] = static_cast<std::uint8_t>((bits >> 8U) & 0xFFU);
        out[3U * samples + i] = static_cast<std::uint8_t>(bits & 0xFFU);
    }
    for (std::size_t i = 4U * samples; i-- > ch;) {
        out[i] = static_cast<std::uint8_t>(out[i] - out[i - ch]);
    }
}

/// TIFF PackBits of one row (runs of 2..128 repeats, literals of 1..128).
void packbits_row(const std::uint8_t* src, std::size_t n, std::vector<std::uint8_t>& out) {
    std::size_t i = 0;
    while (i < n) {
        std::size_t run = 1;
        while (i + run < n && src[i + run] == src[i] && run < 128) {
            ++run;
        }
        if (run >= 2) {
            out.push_back(static_cast<std::uint8_t>(257U - run));
            out.push_back(src[i]);
            i += run;
            continue;
        }
        const std::size_t start = i;
        std::size_t len = 0;
        while (i < n && len < 128) {
            if (i + 1 < n && src[i] == src[i + 1]) {
                break;
            }
            ++i;
            ++len;
        }
        out.push_back(static_cast<std::uint8_t>(len - 1U));
        out.insert(out.end(), src + start, src + start + len);
    }
}

template <typename T>
class StripPyramid {
public:
    using RowProvider = std::function<void(int y0, int rows, T* out)>;

    StripPyramid(std::ofstream& out, std::uint64_t position, int width, int height, int channels,
                 int strip_rows, std::size_t n_levels, std::uint16_t codec,
                 const std::optional<double>& nodata)
        : out_(out), position_(position), channels_(channels), codec_(codec), nodata_(nodata) {
        int w = width;
        int h = height;
        levels_.resize(n_levels);
        for (Level& level : levels_) {
            level.w = w;
            level.h = h;
            level.rps = std::min(strip_rows, h);
            level.strip.resize(static_cast<std::size_t>(level.rps) * static_cast<std::size_t>(w) *
                               static_cast<std::size_t>(channels));
            level.pending.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(channels));
            level.reduced.resize(static_cast<std::size_t>((w + 1) / 2) *
                                 static_cast<std::size_t>(channels));
            level.offsets.reserve(static_cast<std::size_t>((h + level.rps - 1) / level.rps));
            w = (w + 1) / 2;
            h = (h + 1) / 2;
        }
    }

    std::uint64_t position() const { return position_; }
    const std::vector<std::uint64_t>& offsets(std::size_t k) const { return levels_[k].offsets; }
    const std::vector<std::uint64_t>& counts(std::size_t k) const { return levels_[k].counts; }

    /// Streams the whole base image from `provider`.
    void run(const RowProvider& provider) {
        Level& base = levels_[0];
        const std::size_t row = static_cast<std::size_t>(base.w) * static_cast<std::size_t>(channels_);
        std::vector<T> band(static_cast<std::size_t>(base.rps) * row);
        for (int y0 = 0; y0 < base.h; y0 += base.rps) {
            const int rows = std::min(base.rps, base.h - y0);
            provider(y0, rows, band.data());
            for (int r = 0; r < rows; ++r) {
                push_row(0, band.data() + static_cast<std::size_t>(r) * row);
            }
        }
        // An odd last row of a level still makes a row of the next one.
        for (std::size_t k = 0; k + 1 < levels_.size(); ++k) {
            Level& level = levels_[k];
            if (level.has_pending) {
                halve_pair<T>(level.pending.data(), nullptr, level.w, channels_, nodata_,
                              level.reduced.data());
                level.has_pending = false;
                push_row(k + 1, level.reduced.data());
            }
        }
    }

private:
    struct Level {
        int w = 0;
        int h = 0;
        int rps = 0;
        int rows_in = 0;
        int in_strip = 0;
        bool has_pending = false;
        std::vector<T> strip;
        std::vector<T> pending;
        std::vector<T> reduced;
        std::vector<std::uint64_t> offsets;
        std::vector<std::uint64_t> counts;
    };

    void push_row(std::size_t k, const T* row) {
        Level& level = levels_[k];
        const std::size_t row_samples = static_cast<std::size_t>(level.w) *
                                        static_cast<std::size_t>(channels_);
        std::copy(row, row + row_samples,
                  level.strip.begin() + static_cast<std::ptrdiff_t>(
                                            static_cast<std::size_t>(level.in_strip) * row_samples));
        ++level.in_strip;
        ++level.rows_in;
        if (level.in_strip == level.rps || level.rows_in == level.h) {
            flush_strip(level);
        }
        if (k + 1 >= levels_.size()) {
            return;
        }
        if (!level.has_pending) {
            std::copy(row, row + row_samples, level.pending.begin());
            level.has_pending = true;
            return;
        }
        halve_pair<T>(level.pending.data(), row, level.w, channels_, nodata_, level.reduced.data());
        level.has_pending = false;
        push_row(k + 1, level.reduced.data());
    }

    void flush_strip(Level& level) {
        const std::size_t row_samples = static_cast<std::size_t>(level.w) *
                                        static_cast<std::size_t>(channels_);
        const std::size_t rows = static_cast<std::size_t>(level.in_strip);
        level.in_strip = 0;
        const bool predicted = codec_ == COMPRESSION_ADOBE_DEFLATE || codec_ == COMPRESSION_LZW;
        const std::uint8_t* raw = nullptr;
        const std::size_t raw_size = rows * row_samples * sizeof(T);
        if constexpr (std::is_same<T, float>::value) {
            if (predicted) {
                scratch_.resize(raw_size);
                for (std::size_t r = 0; r < rows; ++r) {
                    floating_predict_row(level.strip.data() + r * row_samples, level.w, channels_,
                                         scratch_.data() + r * row_samples * sizeof(float));
                }
                raw = scratch_.data();
            }
        } else {
            if (predicted) {
                for (std::size_t r = 0; r < rows; ++r) {
                    horizontal_predict_row<T>(level.strip.data() + r * row_samples, level.w,
                                              channels_);
                }
            }
        }
        if (raw == nullptr) {
            raw = reinterpret_cast<const std::uint8_t*>(level.strip.data());
        }

        const std::uint8_t* payload = raw;
        std::size_t payload_size = raw_size;
        if (codec_ == COMPRESSION_LZW) {
            packed_ = lzw::encode(raw, raw_size);
            payload = packed_.data();
            payload_size = packed_.size();
        } else if (codec_ == COMPRESSION_ADOBE_DEFLATE) {
            uLongf bound = compressBound(static_cast<uLong>(raw_size));
            packed_.resize(static_cast<std::size_t>(bound));
            if (compress2(packed_.data(), &bound, raw, static_cast<uLong>(raw_size),
                          Z_DEFAULT_COMPRESSION) != Z_OK) {
                throw ProjectIOError("GeoTIFF: deflate failed on a strip");
            }
            payload = packed_.data();
            payload_size = static_cast<std::size_t>(bound);
        } else if (codec_ == COMPRESSION_PACKBITS) {
            packed_.clear();
            const std::size_t row_bytes = row_samples * sizeof(T);
            for (std::size_t r = 0; r < rows; ++r) {
                packbits_row(raw + r * row_bytes, row_bytes, packed_);
            }
            payload = packed_.data();
            payload_size = packed_.size();
        }
        level.offsets.push_back(position_);
        level.counts.push_back(payload_size);
        out_.write(reinterpret_cast<const char*>(payload), static_cast<std::streamsize>(payload_size));
        position_ += payload_size;
    }

    std::ofstream& out_;
    std::uint64_t position_;
    int channels_;
    std::uint16_t codec_;
    std::optional<double> nodata_;
    std::vector<Level> levels_;
    std::vector<std::uint8_t> scratch_;
    std::vector<std::uint8_t> packed_;
};

/// Rows per strip when the caller did not choose: about 1 MiB of raw samples.
int default_strip_rows(int width, int height, int channels, std::size_t sample_bytes) {
    const std::size_t row_bytes = static_cast<std::size_t>(width) *
                                  static_cast<std::size_t>(channels) * sample_bytes;
    const std::size_t rows = std::max<std::size_t>(1, (std::size_t{1} << 20) / row_bytes);
    return static_cast<int>(std::min<std::size_t>(rows, static_cast<std::size_t>(height)));
}

template <typename T>
void write_strip_pyramid(const std::string& path, const RasterGrid& grid, int channels,
                         const GeoTiffOptions& options, std::uint16_t codec,
                         const typename StripPyramid<T>::RowProvider& provider) {
    constexpr bool kIsFloat = std::is_same<T, float>::value;
    constexpr bool kIsU16 = std::is_same<T, std::uint16_t>::value;
    constexpr int kBits = static_cast<int>(sizeof(T) * 8U);
    constexpr std::uint16_t kSampleFormat = kIsFloat ? SAMPLEFORMAT_IEEEFP : SAMPLEFORMAT_UINT;
    if (std::endian::native != std::endian::little) {
        throw ProjectIOError("GeoTIFF: the streaming strip writer needs a little-endian host");
    }
    if (codec == COMPRESSION_JPEG) {
        throw ValueError(
            "GeoTIFF: JPEG compression needs the tiled layout; overviews written as strips "
            "support none, deflate, lzw and packbits");
    }
    if (options.strip_height < 0) {
        throw ValueError("GeoTIFF: strip_height must not be negative");
    }
    const int strip_rows = options.strip_height > 0
                               ? options.strip_height
                               : default_strip_rows(grid.width, grid.height, channels, sizeof(T));
    const int overviews = strip_overview_count(options, grid.width, grid.height);
    const std::size_t n_levels = static_cast<std::size_t>(overviews) + 1U;

    // Level geometry and the directories' fixed shape (the offsets and byte
    // counts are placeholders until the strips are written).
    std::vector<CogLevel> levels(n_levels);
    {
        int w = grid.width;
        int h = grid.height;
        for (std::size_t k = 0; k < n_levels; ++k) {
            if (k > 0 && levels[k - 1].width <= 1 && levels[k - 1].height <= 1) {
                throw ValueError("GeoTIFF: the raster is too small for that many overview levels");
            }
            levels[k].width = w;
            levels[k].height = h;
            levels[k].stripped = true;
            const int rps = std::min(strip_rows, h);
            levels[k].byte_counts.assign(static_cast<std::size_t>((h + rps - 1) / rps), 0);
            w = (w + 1) / 2;
            h = (h + 1) / 2;
        }
    }

    const GeoKeyEncoding geo = build_geo_keys(options);
    const std::uint16_t predictor = predictor_for(codec, kIsFloat);
    const auto samples = static_cast<std::uint16_t>(channels);
    for (std::size_t k = 0; k < n_levels; ++k) {
        CogLevel& level = levels[k];
        const int rps = std::min(strip_rows, level.height);
        std::vector<IfdEntry>& entries = level.entries;
        if (k > 0) {
            entries.push_back(long_entry(TIFFTAG_SUBFILETYPE, FILETYPE_REDUCEDIMAGE));
        }
        entries.push_back(long_entry(TIFFTAG_IMAGEWIDTH, static_cast<std::uint32_t>(level.width)));
        entries.push_back(
            long_entry(TIFFTAG_IMAGELENGTH, static_cast<std::uint32_t>(level.height)));
        entries.push_back(shorts_entry(
            TIFFTAG_BITSPERSAMPLE,
            std::vector<std::uint16_t>(samples, static_cast<std::uint16_t>(kBits))));
        entries.push_back(shorts_entry(TIFFTAG_COMPRESSION, std::vector<std::uint16_t>{codec}));
        const bool grey = channels == 1 || kIsFloat || kIsU16;
        entries.push_back(shorts_entry(
            TIFFTAG_PHOTOMETRIC,
            std::vector<std::uint16_t>{static_cast<std::uint16_t>(grey ? PHOTOMETRIC_MINISBLACK
                                                                       : PHOTOMETRIC_RGB)}));
        entries.push_back(shorts_entry(
            TIFFTAG_ORIENTATION,
            std::vector<std::uint16_t>{static_cast<std::uint16_t>(ORIENTATION_TOPLEFT)}));
        entries.push_back(
            shorts_entry(TIFFTAG_SAMPLESPERPIXEL, std::vector<std::uint16_t>{samples}));
        entries.push_back(long_entry(TIFFTAG_ROWSPERSTRIP, static_cast<std::uint32_t>(rps)));
        entries.push_back(shorts_entry(
            TIFFTAG_PLANARCONFIG,
            std::vector<std::uint16_t>{static_cast<std::uint16_t>(PLANARCONFIG_CONTIG)}));
        if (predictor != PREDICTOR_NONE) {
            entries.push_back(
                shorts_entry(TIFFTAG_PREDICTOR, std::vector<std::uint16_t>{predictor}));
        }
        if (!kIsFloat && !kIsU16 && channels == 4) {
            entries.push_back(shorts_entry(
                TIFFTAG_EXTRASAMPLES,
                std::vector<std::uint16_t>{static_cast<std::uint16_t>(EXTRASAMPLE_UNASSALPHA)}));
        }
        entries.push_back(shorts_entry(TIFFTAG_SAMPLEFORMAT,
                                       std::vector<std::uint16_t>(samples, kSampleFormat)));
        if (k == 0) {
            entries.push_back(doubles_entry(kTagModelPixelScale,
                                            {grid.pixel_size_x, grid.pixel_size_y, 0.0}));
            entries.push_back(doubles_entry(
                kTagModelTiepoint, {0.0, 0.0, 0.0, grid.origin_x, grid.origin_y, 0.0}));
            entries.push_back(shorts_entry(kTagGeoKeyDirectory, geo.keys));
            if (!geo.ascii.empty()) {
                entries.push_back(ascii_entry(kTagGeoAsciiParams, geo.ascii));
            }
            if (options.nodata.has_value()) {
                char buffer[64];
                std::snprintf(buffer, sizeof(buffer), "%.17g", *options.nodata);
                entries.push_back(ascii_entry(kTagGdalNodata, buffer));
            }
        }
    }

    std::uint64_t raw_total = 0;
    for (const CogLevel& level : levels) {
        raw_total += static_cast<std::uint64_t>(level.width) *
                     static_cast<std::uint64_t>(level.height) *
                     static_cast<std::uint64_t>(channels) * sizeof(T);
    }
    const bool big = options.bigtiff || raw_total > (std::uint64_t{7} << 29);
    CogLayout layout = compute_layout(levels, big);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw ProjectIOError("GeoTIFF: cannot open '" + path + "' for writing");
    }
    // The directories go in front once the strips have been placed.
    const std::vector<char> reserved(static_cast<std::size_t>(layout.data_start), '\0');
    out.write(reserved.data(), static_cast<std::streamsize>(reserved.size()));

    StripPyramid<T> pyramid(out, layout.data_start, grid.width, grid.height, channels, strip_rows,
                            n_levels, codec, options.nodata);
    pyramid.run(provider);
    if (!big && pyramid.position() > std::uint64_t{0xFFFFFFFFU}) {
        throw ValueError("GeoTIFF: the strips no longer fit a classic TIFF; set bigtiff");
    }
    for (std::size_t k = 0; k < n_levels; ++k) {
        layout.tile_offset[k] = pyramid.offsets(k);
        levels[k].byte_counts = pyramid.counts(k);
    }
    const std::vector<std::uint8_t> head = serialize_head(levels, layout);
    out.seekp(0);
    out.write(reinterpret_cast<const char*>(head.data()), static_cast<std::streamsize>(head.size()));
    out.flush();
    if (!out) {
        throw ProjectIOError("GeoTIFF: failed to write '" + path + "'");
    }
}

/// Provider over a raster held in memory.
template <typename T>
typename StripPyramid<T>::RowProvider buffer_rows(const T* base, int width, int channels) {
    const std::size_t row = static_cast<std::size_t>(width) * static_cast<std::size_t>(channels);
    return [base, row](int y0, int rows, T* out) {
        const T* src = base + static_cast<std::size_t>(y0) * row;
        std::copy(src, src + static_cast<std::size_t>(rows) * row, out);
    };
}

/// The Cloud-Optimized layout written from a row provider instead of a whole
/// raster. The bytes equal those of `write_cog` on the same pixels: the same
/// tiles are compressed by the same codec and `finish_cog` lays the file out.
/// Memory stays at one band of `tile_size` rows per level plus a tile: the base
/// image is read band by band from `provider`, and each level's reduction (the
/// same 2x2 mean as `halve_level`) is spilled to a scratch file that the next
/// level reads back band by band.
template <typename T>
void write_cog_streaming(const std::string& path, const RasterGrid& grid, int channels,
                         const GeoTiffOptions& options, std::uint16_t codec,
                         const typename StripPyramid<T>::RowProvider& provider) {
    constexpr bool kIsFloat = std::is_same<T, float>::value;
    constexpr int kBits = static_cast<int>(sizeof(T) * 8U);
    constexpr std::uint16_t kSampleFormat = kIsFloat ? SAMPLEFORMAT_IEEEFP : SAMPLEFORMAT_UINT;
    constexpr bool kIsU16 = std::is_same<T, std::uint16_t>::value;
    if (!options.tiled) {
        throw ValueError("GeoTIFF: the Cloud-Optimized layout needs a tiled GeoTIFF");
    }
    const int ts = options.tile_size;
    constexpr int kMaxLevels = 30;
    if (options.overview_levels > kMaxLevels) {
        throw ValueError("GeoTIFF: too many overview levels requested");
    }
    int overviews = options.overview_levels;
    if (overviews < 0) {
        overviews = 0;
        int edge = std::max(grid.width, grid.height);
        while (edge > ts && overviews < kMaxLevels) {
            edge = (edge + 1) / 2;
            ++overviews;
        }
    }
    std::vector<CogDim> dims(static_cast<std::size_t>(overviews) + 1U);
    dims[0] = CogDim{grid.width, grid.height};
    for (std::size_t k = 1; k < dims.size(); ++k) {
        if (dims[k - 1].width <= 1 && dims[k - 1].height <= 1) {
            throw ValueError("GeoTIFF: the raster is too small for that many overview levels");
        }
        dims[k] = CogDim{(dims[k - 1].width + 1) / 2, (dims[k - 1].height + 1) / 2};
    }
    std::uint64_t raw_total = 0;
    for (const CogDim& dim : dims) {
        raw_total += static_cast<std::uint64_t>(dim.width) * static_cast<std::uint64_t>(dim.height) *
                     static_cast<std::uint64_t>(channels) * sizeof(T);
    }

    const ScratchGuard scratch(path + ".cogpart");
    std::vector<std::unique_ptr<ScratchGuard>> spills(dims.size());
    for (std::size_t k = 1; k < dims.size(); ++k) {
        spills[k] = std::make_unique<ScratchGuard>(path + ".cogspill" + std::to_string(k));
    }
    {
        TiffOpener opener;
        TiffCloser close;
        const bool big_scratch = options.bigtiff || raw_total > (std::uint64_t{7} << 29);
        close.tif = opener.open(scratch.path, big_scratch ? "w8" : "w");
        TIFF* tif = close.tif;
        const T pad = pad_value<T>(options.nodata);
        const std::uint16_t predictor = predictor_for(codec, kIsFloat);
        const std::size_t ch = static_cast<std::size_t>(channels);
        std::vector<T> tile(static_cast<std::size_t>(ts) * static_cast<std::size_t>(ts) * ch, pad);
        for (std::size_t k = 0; k < dims.size(); ++k) {
            const int w = dims[k].width;
            const int h = dims[k].height;
            apply_common_tags(tif, w, h, options, channels, kBits, codec);
            TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, static_cast<int>(kSampleFormat));
            TIFFSetField(tif, TIFFTAG_PHOTOMETRIC,
                         channels == 1 || kIsFloat || kIsU16 ? PHOTOMETRIC_MINISBLACK
                                                             : PHOTOMETRIC_RGB);
            if (!kIsFloat && !kIsU16 && channels == 4) {
                const std::uint16_t extra = EXTRASAMPLE_UNASSALPHA;
                TIFFSetField(tif, TIFFTAG_EXTRASAMPLES, 1, &extra);
            }
            apply_codec_tags(tif, codec, options, channels);
            if (predictor != PREDICTOR_NONE) {
                TIFFSetField(tif, TIFFTAG_PREDICTOR, static_cast<int>(predictor));
            }

            const std::size_t row_samples = static_cast<std::size_t>(w) * ch;
            std::vector<T> band(static_cast<std::size_t>(ts) * row_samples);
            std::vector<T> reduced(static_cast<std::size_t>((w + 1) / 2) * ch);
            std::ifstream in;
            if (k > 0) {
                in.open(spills[k]->path, std::ios::binary);
                if (!in) {
                    throw ProjectIOError("GeoTIFF: cannot read back an overview scratch file");
                }
            }
            std::ofstream spill_out;
            if (k + 1 < dims.size()) {
                spill_out.open(spills[k + 1]->path, std::ios::binary | std::ios::trunc);
                if (!spill_out) {
                    throw ProjectIOError("GeoTIFF: cannot open an overview scratch file");
                }
            }
            const std::size_t tile_row = static_cast<std::size_t>(ts) * ch;
            for (int y0 = 0; y0 < h; y0 += ts) {
                const int rows = std::min(ts, h - y0);
                if (y0 % (ts * 40) == 0) {
                    rss_trace("band", static_cast<std::size_t>(k) * 1000000 + static_cast<std::size_t>(y0));
                }
                if (k == 0) {
                    provider(y0, rows, band.data());
                } else {
                    in.read(reinterpret_cast<char*>(band.data()),
                            static_cast<std::streamsize>(static_cast<std::size_t>(rows) *
                                                         row_samples * sizeof(T)));
                    if (!in) {
                        throw ProjectIOError("GeoTIFF: failed to read back an overview scratch file");
                    }
                }
                for (int x0 = 0; x0 < w; x0 += ts) {
                    const int copy_w = std::min(ts, w - x0);
                    std::fill(tile.begin(), tile.end(), pad);
                    for (int ty = 0; ty < rows; ++ty) {
                        const T* src = band.data() + static_cast<std::size_t>(ty) * row_samples +
                                       static_cast<std::size_t>(x0) * ch;
                        std::copy(src, src + static_cast<std::size_t>(copy_w) * ch,
                                  tile.data() + static_cast<std::size_t>(ty) * tile_row);
                    }
                    if (TIFFWriteTile(tif, tile.data(), static_cast<std::uint32_t>(x0),
                                      static_cast<std::uint32_t>(y0), 0, 0) < 0) {
                        throw ProjectIOError("GeoTIFF: failed to write a tile for '" + path + "'");
                    }
                }
                if (k + 1 < dims.size()) {
                    // The band starts on an even row, so rows pair up; only the
                    // last row of an odd-height level stands alone.
                    for (int r = 0; r < rows; r += 2) {
                        const T* a = band.data() + static_cast<std::size_t>(r) * row_samples;
                        const T* b = r + 1 < rows ? a + row_samples : nullptr;
                        halve_pair<T>(a, b, w, channels, options.nodata, reduced.data());
                        spill_out.write(reinterpret_cast<const char*>(reduced.data()),
                                        static_cast<std::streamsize>(reduced.size() * sizeof(T)));
                    }
                }
            }
            if (k + 1 < dims.size()) {
                spill_out.flush();
                if (!spill_out) {
                    throw ProjectIOError("GeoTIFF: failed to write an overview scratch file");
                }
            }
            rss_trace("level written", k);
            if (TIFFWriteDirectory(tif) != 1) {
                throw ProjectIOError("GeoTIFF: failed to write a directory for '" + path + "'");
            }
        }
    }
    rss_trace("pass1 done");
    finish_cog<T>(path, scratch.path, dims, grid, channels, options, codec);
    rss_trace("write_cog_streaming done");
}

}  // namespace

GeoTiffCompression parse_geotiff_compression(const std::string& name) {
    std::string lower;
    for (const char c : name) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (lower.empty() || lower == "default") {
        return GeoTiffCompression::Default;
    }
    if (lower == "none") {
        return GeoTiffCompression::None;
    }
    if (lower == "deflate") {
        return GeoTiffCompression::Deflate;
    }
    if (lower == "lzw") {
        return GeoTiffCompression::Lzw;
    }
    if (lower == "packbits") {
        return GeoTiffCompression::Packbits;
    }
    if (lower == "jpeg") {
        return GeoTiffCompression::Jpeg;
    }
    throw ValueError("GeoTIFF: unknown compression '" + name +
                     "' (use none, deflate, lzw, packbits or jpeg)");
}

void write_geotiff(const std::string& path, const GeoRaster<float>& raster,
                   const GeoTiffOptions& requested) {
    const GeoTiffOptions options = normalized_options(requested);
    validate_grid(raster.grid, "float raster");
    if (raster.channels != 1) {
        throw ValueError("GeoTIFF: float GeoTIFF must have exactly one band (a DEM)");
    }
    const std::size_t expected = static_cast<std::size_t>(raster.grid.width) *
                                 static_cast<std::size_t>(raster.grid.height) *
                                 static_cast<std::size_t>(raster.channels);
    if (raster.data.size() != expected) {
        throw ValueError("GeoTIFF: float raster data size does not match width*height*channels");
    }
    if (options.tiled && (options.tile_size <= 0 || options.tile_size % 16 != 0)) {
        throw ValueError("GeoTIFF: tile_size must be a positive multiple of 16");
    }

    const std::uint16_t codec = resolve_codec(options, true, 1);
    if (options.overview_levels != 0 && options.strip_height > 0) {
        write_strip_pyramid<float>(path, raster.grid, 1, options, codec,
                                   buffer_rows<float>(raster.data.data(), raster.grid.width, 1));
        return;
    }
    if (uses_cog_layout(options)) {
        write_cog(path, raster.data.data(), raster.grid, 1, options, codec);
        return;
    }

    TiffOpener opener;
    const std::uint64_t raw_bytes = static_cast<std::uint64_t>(raster.data.size()) * sizeof(float);
    TiffCloser close;
    close.tif = open_for_write(path, raw_bytes, opener, options.bigtiff);
    TIFF* tif = close.tif;

    apply_common_tags(tif, raster.grid.width, raster.grid.height, options, 1, 32, codec);
    TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_IEEEFP);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    if (predictor_for(codec, true) != PREDICTOR_NONE) {
        // Predictor 3 (floating-point horizontal differencing) needs the
        // samples to be written as raw IEEE bytes, which the default byte
        // order gives us.
        TIFFSetField(tif, TIFFTAG_PREDICTOR, PREDICTOR_FLOATINGPOINT);
    }
    write_geo_tags(tif, raster.grid, options);

    const int width = raster.grid.width;
    const int height = raster.grid.height;
    if (options.tiled) {
        const int ts = options.tile_size;
        std::vector<float> tile(static_cast<std::size_t>(ts) * static_cast<std::size_t>(ts), 0.0F);
        for (int y = 0; y < height; y += ts) {
            for (int x = 0; x < width; x += ts) {
                const int copy_w = std::min(ts, width - x);
                const int copy_h = std::min(ts, height - y);
                std::fill(tile.begin(), tile.end(),
                          options.nodata.has_value() ? static_cast<float>(*options.nodata) : 0.0F);
                for (int ty = 0; ty < copy_h; ++ty) {
                    const float* src = raster.data.data() +
                                       (static_cast<std::size_t>(y + ty) *
                                            static_cast<std::size_t>(width) +
                                        static_cast<std::size_t>(x));
                    std::copy(src, src + copy_w,
                              tile.data() + static_cast<std::size_t>(ty) * static_cast<std::size_t>(ts));
                }
                if (TIFFWriteTile(tif, tile.data(), static_cast<std::uint32_t>(x),
                                  static_cast<std::uint32_t>(y), 0, 0) < 0) {
                    throw ProjectIOError("GeoTIFF: failed to write a tile to '" + path + "'");
                }
            }
        }
    } else {
        // libtiff's predictors encode *in place* in the buffer handed to
        // TIFFWriteScanline (both the horizontal and the floating-point one
        // accumulate into it), so the caller's raster must not be passed
        // directly: doing so silently corrupts it. One scratch row is reused.
        std::vector<float> row(static_cast<std::size_t>(width));
        for (int y = 0; y < height; ++y) {
            const float* src = raster.data.data() + static_cast<std::size_t>(y) *
                                                       static_cast<std::size_t>(width);
            std::copy(src, src + width, row.begin());
            if (TIFFWriteScanline(tif, row.data(), static_cast<std::uint32_t>(y), 0) < 0) {
                throw ProjectIOError("GeoTIFF: failed to write a scanline to '" + path + "'");
            }
        }
    }
    if (TIFFFlush(tif) != 1) {
        throw ProjectIOError("GeoTIFF: failed to flush '" + path + "'");
    }
}

void write_geotiff_float_streaming(const std::string& path, const RasterGrid& grid,
                                   const GeoTiffWindowReader& read_window,
                                   const GeoTiffOptions& requested) {
    const GeoTiffOptions options = normalized_options(requested);
    validate_grid(grid, "float raster");
    if (!read_window) {
        throw ValueError("GeoTIFF: a streaming write needs a window reader");
    }
    if (options.tiled && (options.tile_size <= 0 || options.tile_size % 16 != 0)) {
        throw ValueError("GeoTIFF: tile_size must be a positive multiple of 16");
    }
    const std::uint16_t codec = resolve_codec(options, true, 1);
    if (options.overview_levels != 0) {
        // Overviews stream as strips; rows come from the window reader.
        const int width = grid.width;
        write_strip_pyramid<float>(path, grid, 1, options, codec,
                                   [&read_window, width](int y0, int rows, float* out) {
                                       read_window(0, y0, width, rows, out);
                                   });
        return;
    }
    if (options.cog) {
        // The COG layout needs the whole raster to lay out the directories; a
        // store-backed DEM is written as an ordinary tiled GeoTIFF instead.
        throw ValueError("GeoTIFF: a streaming write cannot use the Cloud-Optimized layout");
    }

    TiffOpener opener;
    const std::uint64_t raw_bytes = static_cast<std::uint64_t>(grid.width) *
                                    static_cast<std::uint64_t>(grid.height) * sizeof(float);
    TiffCloser close;
    close.tif = open_for_write(path, raw_bytes, opener, options.bigtiff);
    TIFF* tif = close.tif;

    apply_common_tags(tif, grid.width, grid.height, options, 1, 32, codec);
    TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_IEEEFP);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    if (predictor_for(codec, true) != PREDICTOR_NONE) {
        TIFFSetField(tif, TIFFTAG_PREDICTOR, PREDICTOR_FLOATINGPOINT);
    }
    write_geo_tags(tif, grid, options);

    const int width = grid.width;
    const int height = grid.height;
    const float pad = options.nodata.has_value() ? static_cast<float>(*options.nodata) : 0.0F;
    if (options.tiled) {
        const int ts = options.tile_size;
        std::vector<float> tile(static_cast<std::size_t>(ts) * static_cast<std::size_t>(ts), pad);
        for (int y = 0; y < height; y += ts) {
            for (int x = 0; x < width; x += ts) {
                const int copy_w = std::min(ts, width - x);
                const int copy_h = std::min(ts, height - y);
                std::fill(tile.begin(), tile.end(), pad);
                // Read the tile's own pixels through the window reader, one row
                // at a time, so the reader never has to hold more than a row.
                std::vector<float> row(static_cast<std::size_t>(copy_w));
                for (int ty = 0; ty < copy_h; ++ty) {
                    read_window(x, y + ty, copy_w, 1, row.data());
                    std::copy(row.begin(), row.end(),
                              tile.data() + static_cast<std::size_t>(ty) *
                                                static_cast<std::size_t>(ts));
                }
                if (TIFFWriteTile(tif, tile.data(), static_cast<std::uint32_t>(x),
                                  static_cast<std::uint32_t>(y), 0, 0) < 0) {
                    throw ProjectIOError("GeoTIFF: failed to write a tile to '" + path + "'");
                }
            }
        }
    } else {
        std::vector<float> row(static_cast<std::size_t>(width));
        for (int y = 0; y < height; ++y) {
            read_window(0, y, width, 1, row.data());
            if (TIFFWriteScanline(tif, row.data(), static_cast<std::uint32_t>(y), 0) < 0) {
                throw ProjectIOError("GeoTIFF: failed to write a scanline to '" + path + "'");
            }
        }
    }
    if (TIFFFlush(tif) != 1) {
        throw ProjectIOError("GeoTIFF: failed to flush '" + path + "'");
    }
}

void write_geotiff_multiband(const std::string& path,
                             const std::vector<GeoRaster<float>>& bands,
                             const GeoTiffOptions& requested) {
    const GeoTiffOptions options = normalized_options(requested);
    if (bands.empty()) {
        throw ValueError("GeoTIFF: a multiband raster needs at least one band");
    }
    if (bands.size() > 8) {
        throw ValueError("GeoTIFF: a multiband raster holds at most 8 bands");
    }
    const RasterGrid& grid = bands.front().grid;
    validate_grid(grid, "multiband raster");
    for (const GeoRaster<float>& band : bands) {
        if (band.channels != 1 || !(band.grid == grid)) {
            throw ValueError("GeoTIFF: every multiband plane must be single-channel and on "
                             "the same grid");
        }
        if (band.data.size() != static_cast<std::size_t>(grid.width) *
                                     static_cast<std::size_t>(grid.height)) {
            throw ValueError("GeoTIFF: a multiband plane's data size does not match the grid");
        }
    }
    if (options.tiled && (options.tile_size <= 0 || options.tile_size % 16 != 0)) {
        throw ValueError("GeoTIFF: tile_size must be a positive multiple of 16");
    }
    const int channels = static_cast<int>(bands.size());
    const std::uint16_t codec = resolve_codec(options, true, channels);

    TiffOpener opener;
    const std::uint64_t raw_bytes = static_cast<std::uint64_t>(grid.width) *
                                    static_cast<std::uint64_t>(grid.height) *
                                    static_cast<std::uint64_t>(channels) * sizeof(float);
    TiffCloser close;
    close.tif = open_for_write(path, raw_bytes, opener, options.bigtiff);
    TIFF* tif = close.tif;

    apply_common_tags(tif, grid.width, grid.height, options, channels, 32, codec);
    TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_IEEEFP);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    if (predictor_for(codec, true) != PREDICTOR_NONE) {
        TIFFSetField(tif, TIFFTAG_PREDICTOR, PREDICTOR_FLOATINGPOINT);
    }
    write_geo_tags(tif, grid, options);

    const int width = grid.width;
    const int height = grid.height;
    const std::size_t ch = static_cast<std::size_t>(channels);
    const float pad =
        options.nodata.has_value() ? static_cast<float>(*options.nodata) : 0.0F;
    if (options.tiled) {
        const int ts = options.tile_size;
        std::vector<float> tile(static_cast<std::size_t>(ts) * static_cast<std::size_t>(ts) * ch,
                                pad);
        for (int y = 0; y < height; y += ts) {
            for (int x = 0; x < width; x += ts) {
                const int copy_w = std::min(ts, width - x);
                const int copy_h = std::min(ts, height - y);
                std::fill(tile.begin(), tile.end(), pad);
                const std::size_t tile_row = static_cast<std::size_t>(ts) * ch;
                for (int ty = 0; ty < copy_h; ++ty) {
                    for (int tx = 0; tx < copy_w; ++tx) {
                        const std::size_t cell =
                            static_cast<std::size_t>(y + ty) * static_cast<std::size_t>(width) +
                            static_cast<std::size_t>(x + tx);
                        float* dst = tile.data() + static_cast<std::size_t>(ty) * tile_row +
                                     static_cast<std::size_t>(tx) * ch;
                        for (int b = 0; b < channels; ++b) {
                            dst[static_cast<std::size_t>(b)] =
                                bands[static_cast<std::size_t>(b)].data[cell];
                        }
                    }
                }
                if (TIFFWriteTile(tif, tile.data(), static_cast<std::uint32_t>(x),
                                  static_cast<std::uint32_t>(y), 0, 0) < 0) {
                    throw ProjectIOError("GeoTIFF: failed to write a tile to '" + path + "'");
                }
            }
        }
    } else {
        std::vector<float> row(static_cast<std::size_t>(width) * ch);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const std::size_t cell = static_cast<std::size_t>(y) *
                                             static_cast<std::size_t>(width) +
                                         static_cast<std::size_t>(x);
                for (int b = 0; b < channels; ++b) {
                    row[static_cast<std::size_t>(x) * ch + static_cast<std::size_t>(b)] =
                        bands[static_cast<std::size_t>(b)].data[cell];
                }
            }
            if (TIFFWriteScanline(tif, row.data(), static_cast<std::uint32_t>(y), 0) < 0) {
                throw ProjectIOError("GeoTIFF: failed to write a scanline to '" + path + "'");
            }
        }
    }
    if (TIFFFlush(tif) != 1) {
        throw ProjectIOError("GeoTIFF: failed to flush '" + path + "'");
    }
}

void write_geotiff(const std::string& path, const GeoRaster<std::uint8_t>& raster,
                   const GeoTiffOptions& requested) {
    const GeoTiffOptions options = normalized_options(requested);
    validate_grid(raster.grid, "8-bit raster");
    if (raster.channels != 1 && raster.channels != 3 && raster.channels != 4) {
        throw ValueError("GeoTIFF: 8-bit GeoTIFF must have 1, 3 or 4 channels");
    }
    const std::size_t expected = static_cast<std::size_t>(raster.grid.width) *
                                 static_cast<std::size_t>(raster.grid.height) *
                                 static_cast<std::size_t>(raster.channels);
    if (raster.data.size() != expected) {
        throw ValueError("GeoTIFF: 8-bit raster data size does not match width*height*channels");
    }
    if (options.tiled && (options.tile_size <= 0 || options.tile_size % 16 != 0)) {
        throw ValueError("GeoTIFF: tile_size must be a positive multiple of 16");
    }

    const std::uint16_t codec = resolve_codec(options, false, raster.channels);
    if (options.overview_levels != 0 && options.strip_height > 0) {
        write_strip_pyramid<std::uint8_t>(
            path, raster.grid, raster.channels, options, codec,
            buffer_rows<std::uint8_t>(raster.data.data(), raster.grid.width, raster.channels));
        return;
    }
    if (uses_cog_layout(options)) {
        write_cog(path, raster.data.data(), raster.grid, raster.channels, options, codec);
        return;
    }

    TiffOpener opener;
    TiffCloser close;
    close.tif = open_for_write(path, static_cast<std::uint64_t>(raster.data.size()), opener,
                               options.bigtiff);
    TIFF* tif = close.tif;

    apply_common_tags(tif, raster.grid.width, raster.grid.height, options, raster.channels, 8,
                      codec);
    TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC,
                 raster.channels == 1 ? PHOTOMETRIC_MINISBLACK : PHOTOMETRIC_RGB);
    if (raster.channels == 4) {
        const std::uint16_t extra = EXTRASAMPLE_UNASSALPHA;
        TIFFSetField(tif, TIFFTAG_EXTRASAMPLES, 1, &extra);
    }
    apply_codec_tags(tif, codec, options, raster.channels);
    if (predictor_for(codec, false) != PREDICTOR_NONE) {
        TIFFSetField(tif, TIFFTAG_PREDICTOR, PREDICTOR_HORIZONTAL);
    }
    write_geo_tags(tif, raster.grid, options);

    const int width = raster.grid.width;
    const int height = raster.grid.height;
    const int ch = raster.channels;
    const std::uint8_t pad =
        options.nodata.has_value() ? static_cast<std::uint8_t>(*options.nodata) : std::uint8_t{0};
    if (options.tiled) {
        const int ts = options.tile_size;
        std::vector<std::uint8_t> tile(static_cast<std::size_t>(ts) * static_cast<std::size_t>(ts) *
                                           static_cast<std::size_t>(ch),
                                       pad);
        for (int y = 0; y < height; y += ts) {
            for (int x = 0; x < width; x += ts) {
                const int copy_w = std::min(ts, width - x);
                const int copy_h = std::min(ts, height - y);
                std::fill(tile.begin(), tile.end(), pad);
                const std::size_t tile_row = static_cast<std::size_t>(ts) * static_cast<std::size_t>(ch);
                for (int ty = 0; ty < copy_h; ++ty) {
                    const std::uint8_t* src =
                        raster.data.data() +
                        (static_cast<std::size_t>(y + ty) * static_cast<std::size_t>(width) +
                         static_cast<std::size_t>(x)) *
                            static_cast<std::size_t>(ch);
                    std::copy(src, src + static_cast<std::size_t>(copy_w) * static_cast<std::size_t>(ch),
                              tile.data() + static_cast<std::size_t>(ty) * tile_row);
                }
                if (TIFFWriteTile(tif, tile.data(), static_cast<std::uint32_t>(x),
                                  static_cast<std::uint32_t>(y), 0, 0) < 0) {
                    throw ProjectIOError("GeoTIFF: failed to write a tile to '" + path + "'");
                }
            }
        }
    } else {
        // Same in-place predictor hazard as the float path above: encode into a
        // scratch row rather than the caller's raster.
        std::vector<std::uint8_t> row(static_cast<std::size_t>(width) *
                                      static_cast<std::size_t>(ch));
        for (int y = 0; y < height; ++y) {
            const std::uint8_t* src =
                raster.data.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(width) *
                                         static_cast<std::size_t>(ch);
            std::copy(src, src + row.size(), row.begin());
            if (TIFFWriteScanline(tif, row.data(), static_cast<std::uint32_t>(y), 0) < 0) {
                throw ProjectIOError("GeoTIFF: failed to write a scanline to '" + path + "'");
            }
        }
    }
    if (TIFFFlush(tif) != 1) {
        throw ProjectIOError("GeoTIFF: failed to flush '" + path + "'");
    }
}

void write_geotiff_u8_streaming(const std::string& path, const RasterGrid& grid, int channels,
                                const GeoTiffWindowReaderU8& read_window,
                                const GeoTiffOptions& requested) {
    const GeoTiffOptions options = normalized_options(requested);
    validate_grid(grid, "8-bit raster");
    if (channels != 1 && channels != 3 && channels != 4) {
        throw ValueError("GeoTIFF: 8-bit GeoTIFF must have 1, 3 or 4 channels");
    }
    if (!read_window) {
        throw ValueError("GeoTIFF: a streaming write needs a window reader");
    }
    if (options.tiled && (options.tile_size <= 0 || options.tile_size % 16 != 0)) {
        throw ValueError("GeoTIFF: tile_size must be a positive multiple of 16");
    }
    const std::uint16_t codec = resolve_codec(options, false, channels);
    // The same layout choice as the whole-raster writer, so a streamed file has
    // the same bytes: overviews with a strip height are the strip pyramid; any
    // other Cloud-Optimized request is the tiled Cloud-Optimized layout.
    if (options.overview_levels != 0 || options.cog) {
        const int width = grid.width;
        const auto rows_of = [&read_window, width](int y0, int rows, std::uint8_t* out) {
            read_window(0, y0, width, rows, out);
        };
        if (options.overview_levels != 0 && options.strip_height > 0) {
            write_strip_pyramid<std::uint8_t>(path, grid, channels, options, codec, rows_of);
        } else {
            write_cog_streaming<std::uint8_t>(path, grid, channels, options, codec, rows_of);
        }
        return;
    }

    TiffOpener opener;
    TiffCloser close;
    const std::uint64_t raw_bytes = static_cast<std::uint64_t>(grid.width) *
                                    static_cast<std::uint64_t>(grid.height) *
                                    static_cast<std::uint64_t>(channels);
    close.tif = open_for_write(path, raw_bytes, opener, options.bigtiff);
    TIFF* tif = close.tif;

    apply_common_tags(tif, grid.width, grid.height, options, channels, 8, codec);
    TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC,
                 channels == 1 ? PHOTOMETRIC_MINISBLACK : PHOTOMETRIC_RGB);
    if (channels == 4) {
        const std::uint16_t extra = EXTRASAMPLE_UNASSALPHA;
        TIFFSetField(tif, TIFFTAG_EXTRASAMPLES, 1, &extra);
    }
    apply_codec_tags(tif, codec, options, channels);
    if (predictor_for(codec, false) != PREDICTOR_NONE) {
        TIFFSetField(tif, TIFFTAG_PREDICTOR, PREDICTOR_HORIZONTAL);
    }
    write_geo_tags(tif, grid, options);

    const int width = grid.width;
    const int height = grid.height;
    const std::size_t ch = static_cast<std::size_t>(channels);
    const std::uint8_t pad =
        options.nodata.has_value() ? static_cast<std::uint8_t>(*options.nodata) : std::uint8_t{0};
    if (options.tiled) {
        const int ts = options.tile_size;
        std::vector<std::uint8_t> tile(
            static_cast<std::size_t>(ts) * static_cast<std::size_t>(ts) * ch, pad);
        std::vector<std::uint8_t> window(tile.size());
        for (int y = 0; y < height; y += ts) {
            for (int x = 0; x < width; x += ts) {
                const int copy_w = std::min(ts, width - x);
                const int copy_h = std::min(ts, height - y);
                std::fill(tile.begin(), tile.end(), pad);
                read_window(x, y, copy_w, copy_h, window.data());
                const std::size_t tile_row = static_cast<std::size_t>(ts) * ch;
                const std::size_t copy_row = static_cast<std::size_t>(copy_w) * ch;
                for (int ty = 0; ty < copy_h; ++ty) {
                    const std::uint8_t* src = window.data() + static_cast<std::size_t>(ty) * copy_row;
                    std::copy(src, src + copy_row,
                              tile.data() + static_cast<std::size_t>(ty) * tile_row);
                }
                if (TIFFWriteTile(tif, tile.data(), static_cast<std::uint32_t>(x),
                                  static_cast<std::uint32_t>(y), 0, 0) < 0) {
                    throw ProjectIOError("GeoTIFF: failed to write a tile to '" + path + "'");
                }
            }
        }
    } else {
        std::vector<std::uint8_t> row(static_cast<std::size_t>(width) * ch);
        for (int y = 0; y < height; ++y) {
            read_window(0, y, width, 1, row.data());
            if (TIFFWriteScanline(tif, row.data(), static_cast<std::uint32_t>(y), 0) < 0) {
                throw ProjectIOError("GeoTIFF: failed to write a scanline to '" + path + "'");
            }
        }
    }
    if (TIFFFlush(tif) != 1) {
        throw ProjectIOError("GeoTIFF: failed to flush '" + path + "'");
    }
}

void write_geotiff(const std::string& path, const GeoRaster<std::uint16_t>& raster,
                   const GeoTiffOptions& requested) {
    const GeoTiffOptions options = normalized_options(requested);
    validate_grid(raster.grid, "16-bit raster");
    if (raster.channels < 1 || raster.channels > 8) {
        throw ValueError("GeoTIFF: 16-bit GeoTIFF must have 1 to 8 channels");
    }
    const std::size_t expected = static_cast<std::size_t>(raster.grid.width) *
                                 static_cast<std::size_t>(raster.grid.height) *
                                 static_cast<std::size_t>(raster.channels);
    if (raster.data.size() != expected) {
        throw ValueError("GeoTIFF: 16-bit raster data size does not match width*height*channels");
    }
    if (options.tiled && (options.tile_size <= 0 || options.tile_size % 16 != 0)) {
        throw ValueError("GeoTIFF: tile_size must be a positive multiple of 16");
    }

    const std::uint16_t codec = resolve_codec(options, false, raster.channels);
    if (codec == COMPRESSION_JPEG) {
        throw ValueError("GeoTIFF: JPEG compression is 8-bit only; a 16-bit raster cannot use it");
    }
    if (options.overview_levels != 0 && options.strip_height > 0) {
        write_strip_pyramid<std::uint16_t>(
            path, raster.grid, raster.channels, options, codec,
            buffer_rows<std::uint16_t>(raster.data.data(), raster.grid.width, raster.channels));
        return;
    }
    if (uses_cog_layout(options)) {
        write_cog(path, raster.data.data(), raster.grid, raster.channels, options, codec);
        return;
    }

    TiffOpener opener;
    TiffCloser close;
    close.tif = open_for_write(path, static_cast<std::uint64_t>(raster.data.size()) * 2U, opener,
                               options.bigtiff);
    TIFF* tif = close.tif;

    apply_common_tags(tif, raster.grid.width, raster.grid.height, options, raster.channels, 16,
                      codec);
    TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC,
                 raster.channels == 1 ? PHOTOMETRIC_MINISBLACK : PHOTOMETRIC_RGB);
    apply_codec_tags(tif, codec, options, raster.channels);
    if (predictor_for(codec, false) != PREDICTOR_NONE) {
        TIFFSetField(tif, TIFFTAG_PREDICTOR, PREDICTOR_HORIZONTAL);
    }
    write_geo_tags(tif, raster.grid, options);

    const int width = raster.grid.width;
    const int height = raster.grid.height;
    const int ch = raster.channels;
    const std::uint16_t pad =
        options.nodata.has_value() ? static_cast<std::uint16_t>(*options.nodata) : std::uint16_t{0};
    if (options.tiled) {
        const int ts = options.tile_size;
        std::vector<std::uint16_t> tile(static_cast<std::size_t>(ts) * static_cast<std::size_t>(ts) *
                                            static_cast<std::size_t>(ch),
                                        pad);
        for (int y = 0; y < height; y += ts) {
            for (int x = 0; x < width; x += ts) {
                const int copy_w = std::min(ts, width - x);
                const int copy_h = std::min(ts, height - y);
                std::fill(tile.begin(), tile.end(), pad);
                const std::size_t tile_row =
                    static_cast<std::size_t>(ts) * static_cast<std::size_t>(ch);
                for (int ty = 0; ty < copy_h; ++ty) {
                    const std::uint16_t* src =
                        raster.data.data() +
                        (static_cast<std::size_t>(y + ty) * static_cast<std::size_t>(width) +
                         static_cast<std::size_t>(x)) *
                            static_cast<std::size_t>(ch);
                    std::copy(src, src + static_cast<std::size_t>(copy_w) * static_cast<std::size_t>(ch),
                              tile.data() + static_cast<std::size_t>(ty) * tile_row);
                }
                if (TIFFWriteTile(tif, tile.data(), static_cast<std::uint32_t>(x),
                                  static_cast<std::uint32_t>(y), 0, 0) < 0) {
                    throw ProjectIOError("GeoTIFF: failed to write a tile to '" + path + "'");
                }
            }
        }
    } else {
        // Same in-place predictor hazard as the other writers: encode into a
        // scratch row rather than the caller's raster.
        std::vector<std::uint16_t> row(static_cast<std::size_t>(width) *
                                       static_cast<std::size_t>(ch));
        for (int y = 0; y < height; ++y) {
            const std::uint16_t* src =
                raster.data.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(width) *
                                         static_cast<std::size_t>(ch);
            std::copy(src, src + row.size(), row.begin());
            if (TIFFWriteScanline(tif, row.data(), static_cast<std::uint32_t>(y), 0) < 0) {
                throw ProjectIOError("GeoTIFF: failed to write a scanline to '" + path + "'");
            }
        }
    }
    if (TIFFFlush(tif) != 1) {
        throw ProjectIOError("GeoTIFF: failed to flush '" + path + "'");
    }
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

namespace {

/// Enough of the first IFD to lay out the pixel buffer and the GeoTIFF tags.
struct ReadLayout {
    int width = 0;
    int height = 0;
    int channels = 1;
    int bits_per_sample = 0;
    bool is_float = false;
    bool tiled = false;
    int tile_width = 0;
    int tile_height = 0;
};

/// `any_band_count` widens the accepted sample count to 1..8 for every bit
/// depth. The pixel readers keep the historical 1/3/4 rule (8-bit) and 1..8
/// (16-bit); only the header-only info reader opts in, so a 2-band
/// multispectral source still yields its grid and CRS.
ReadLayout read_layout(TIFF* tif, const std::string& path, bool any_band_count = false) {
    ReadLayout out;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    if (TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &width) == 0 ||
        TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &height) == 0) {
        throw ProjectIOError("'" + path + "': TIFF has no image dimensions");
    }
    if (width == 0 || height == 0) {
        throw ProjectIOError("'" + path + "': TIFF has zero size");
    }
    std::uint16_t bits = 1;
    std::uint16_t samples = 1;
    std::uint16_t planar = PLANARCONFIG_CONTIG;
    std::uint16_t sample_format = SAMPLEFORMAT_UINT;
    TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &bits);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &samples);
    TIFFGetFieldDefaulted(tif, TIFFTAG_PLANARCONFIG, &planar);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &sample_format);

    if (planar != PLANARCONFIG_CONTIG) {
        throw ProjectIOError("'" + path + "': only planar-contiguous TIFF is supported");
    }
    {
        // JPEG-in-TIFF stores YCbCr; ask libtiff to hand back RGB.
        std::uint16_t codec = COMPRESSION_NONE;
        TIFFGetFieldDefaulted(tif, TIFFTAG_COMPRESSION, &codec);
        if (codec == COMPRESSION_JPEG && samples == 3) {
            TIFFSetField(tif, TIFFTAG_JPEGCOLORMODE, JPEGCOLORMODE_RGB);
        }
    }
    if (bits != 8 && bits != 16 && bits != 32) {
        throw ProjectIOError("'" + path + "': only 8-, 16- and 32-bit samples are supported (got " +
                             std::to_string(bits) + ")");
    }
    if (bits == 32 && sample_format != SAMPLEFORMAT_IEEEFP) {
        throw ProjectIOError("'" + path + "': 32-bit samples must be IEEE float");
    }
    if (bits == 8 && sample_format != SAMPLEFORMAT_UINT && sample_format != SAMPLEFORMAT_VOID) {
        throw ProjectIOError("'" + path + "': 8-bit samples must be unsigned integer");
    }
    if (bits == 16 && sample_format != SAMPLEFORMAT_UINT && sample_format != SAMPLEFORMAT_VOID) {
        throw ProjectIOError("'" + path + "': 16-bit samples must be unsigned integer");
    }
    // 8-bit rasters are grey, RGB or RGBA; a 16-bit raster may carry 1..8
    // spectral bands. Anything else is rejected before a buffer is sized.
    // The header-only info reader accepts 1..8 at any depth.
    const bool samples_ok = any_band_count ? (samples >= 1 && samples <= 8)
                            : bits == 16     ? (samples >= 1 && samples <= 8)
                                             : (samples == 1 || samples == 3 || samples == 4);
    if (!samples_ok) {
        throw ProjectIOError("'" + path + "': unsupported sample count (" +
                             std::to_string(samples) + ")");
    }
    // Guard against a malicious header before any buffer is sized from it.
    // A sidecar entry is bounded by the archive, but a GeoTIFF's dimensions
    // live in fixed-width tags, so a 40-byte file can still claim 2^32-1 per
    // side. The per-side limit keeps width*height*channels*bytes far from
    // overflow and from any allocation the process could not honour; the byte
    // limit then bounds the whole raster.
    constexpr std::uint64_t kMaxSide = 1U << 20U;
    if (width > kMaxSide || height > kMaxSide) {
        throw ProjectIOError("'" + path + "': TIFF declares an implausible size");
    }
    const std::uint64_t pixels = static_cast<std::uint64_t>(width) *
                                 static_cast<std::uint64_t>(height);
    const std::uint64_t bytes = pixels * samples * (bits / 8U);
    if (bytes > (std::uint64_t{4} << 30)) {
        throw ProjectIOError("'" + path + "': TIFF declares an implausible size");
    }
    // A GeoTIFF payload cannot be much larger than the file that carries it:
    // even at Deflate's theoretical best, storage expands by at most 1032:1
    // (the same bound the zip layer enforces). Reject a geometry the file is far
    // too small to hold, rather than allocating it. A size we cannot read is not
    // evidence of corruption, so that passes.
    constexpr std::uint64_t kMaxDeflateRatio = 1032;
    std::error_code size_ec;
    const std::uintmax_t file_bytes = std::filesystem::file_size(path, size_ec);
    if (!size_ec && static_cast<std::uint64_t>(file_bytes) < bytes / kMaxDeflateRatio) {
        throw ProjectIOError("'" + path +
                             "': TIFF declares a raster larger than its file can hold");
    }

    out.width = static_cast<int>(width);
    out.height = static_cast<int>(height);
    out.channels = samples;
    out.bits_per_sample = bits;
    out.is_float = bits == 32;
    if (TIFFIsTiled(tif) != 0) {
        out.tiled = true;
        std::uint32_t tw = 0;
        std::uint32_t th = 0;
        TIFFGetField(tif, TIFFTAG_TILEWIDTH, &tw);
        TIFFGetField(tif, TIFFTAG_TILELENGTH, &th);
        if (tw == 0 || th == 0) {
            throw ProjectIOError("'" + path + "': tiled TIFF with zero tile size");
        }
        out.tile_width = static_cast<int>(tw);
        out.tile_height = static_cast<int>(th);
    }
    return out;
}

RasterGrid read_grid(TIFF* tif, const std::string& path, int width, int height) {
    // ModelTiepointTag: {i,j,k, x,y,z}; with PixelIsArea the (0,0,0) tie maps
    // to the outer top-left corner, which is exactly RasterGrid::origin_*.
    std::uint16_t tp_count = 0;
    double* tp = nullptr;
    double origin_x = 0.0;
    double origin_y = 0.0;
    if (TIFFGetField(tif, kTagModelTiepoint, &tp_count, &tp) != 0 && tp != nullptr && tp_count >= 6) {
        origin_x = tp[3];
        origin_y = tp[4];
    }
    double psx = 1.0;
    double psy = 1.0;
    std::uint16_t ps_count = 0;
    double* ps = nullptr;
    if (TIFFGetField(tif, kTagModelPixelScale, &ps_count, &ps) != 0 && ps != nullptr && ps_count >= 2) {
        psx = ps[0];
        psy = ps[1];
    }
    if (!(psx > 0.0) || !(psy > 0.0)) {
        throw ProjectIOError("'" + path + "': pixel scale must be positive");
    }
    RasterGrid grid;
    grid.width = width;
    grid.height = height;
    grid.origin_x = origin_x;
    grid.origin_y = origin_y;
    grid.pixel_size_x = psx;
    grid.pixel_size_y = psy;
    return grid;
}

/// The GeoKeys the reader cares about, decoded from the GeoKeyDirectory.
struct GeoKeys {
    std::uint16_t model_type = kModelUserDefined;
    int epsg = 0;
    std::optional<std::string> citation;  // CRS name or, for a custom CRS, WKT
    int vertical_epsg = 0;
    bool vertical_user_defined = false;
    std::string vertical_citation;
    int vertical_units = 0;
};

/// The `count` characters at `offset` of a GeoAsciiParams string, minus the
/// `|` separator and any NUL padding. Empty when the key does not point there
/// or the range is out of bounds.
std::string ascii_value(const char* ascii, std::size_t ascii_len,
                        std::uint16_t location, std::uint16_t count,
                        std::uint16_t offset) {
    if (location != kTagGeoAsciiParams || ascii == nullptr ||
        static_cast<std::size_t>(offset) >= ascii_len) {
        return {};
    }
    const std::size_t n = std::min<std::size_t>(count, ascii_len - offset);
    std::string value(ascii + offset, n);
    while (!value.empty() && (value.back() == '|' || value.back() == '\0')) {
        value.pop_back();
    }
    return value;
}

/// Reads the directories and resolves the primary type key. An EPSG key wins;
/// a user-defined (32767) or absent one leaves `epsg` 0 and exposes the
/// citation so the caller can try to parse WKT from it.
GeoKeys read_geo_keys(TIFF* tif) {
    GeoKeys out;
    std::uint16_t count = 0;
    std::uint16_t* keys = nullptr;
    if (TIFFGetField(tif, kTagGeoKeyDirectory, &count, &keys) == 0 || keys == nullptr ||
        count < 4) {
        return out;
    }
    const std::uint16_t entries = keys[3];
    // Each entry is 4 SHORTs, following the 4-SHORT header.
    if (static_cast<std::uint32_t>(4) + static_cast<std::uint32_t>(entries) * 4U > count) {
        return out;
    }
    const char* ascii = nullptr;
    TIFFGetField(tif, kTagGeoAsciiParams, &ascii);
    const std::size_t ascii_len = ascii != nullptr ? std::strlen(ascii) : 0U;
    std::uint16_t geographic_type = 0;
    std::uint16_t projected_type = 0;
    std::optional<std::string> geog_citation;
    std::optional<std::string> pcs_citation;
    std::optional<std::string> gt_citation;
    for (std::uint16_t i = 0; i < entries; ++i) {
        const std::size_t base = 4 + static_cast<std::size_t>(i) * 4;
        const std::uint16_t key_id = keys[base];
        const std::uint16_t location = keys[base + 1];
        const std::uint16_t n = keys[base + 2];
        const std::uint16_t value = keys[base + 3];
        switch (key_id) {
            case kKeyGtModelType:
                if (location == 0 && n >= 1) {
                    out.model_type = value;
                }
                break;
            case kKeyGeographicType:
                if (location == 0 && n >= 1) {
                    geographic_type = value;
                }
                break;
            case kKeyProjectedCstType:
                if (location == 0 && n >= 1) {
                    projected_type = value;
                }
                break;
            case kKeyVerticalCsType:
                if (location == 0 && n >= 1 && value != kModelUserDefined) {
                    out.vertical_epsg = static_cast<int>(value);
                } else if (location == 0 && n >= 1) {
                    out.vertical_user_defined = true;
                }
                break;
            case kKeyVerticalCitation:
                out.vertical_citation = ascii_value(ascii, ascii_len, location, n, value);
                break;
            case kKeyVerticalUnits:
                if (location == 0 && n >= 1) {
                    out.vertical_units = static_cast<int>(value);
                }
                break;
            case kKeyGeogCitation: {
                std::string s = ascii_value(ascii, ascii_len, location, n, value);
                if (!s.empty()) {
                    geog_citation = std::move(s);
                }
                break;
            }
            case kKeyPcsCitation: {
                std::string s = ascii_value(ascii, ascii_len, location, n, value);
                if (!s.empty()) {
                    pcs_citation = std::move(s);
                }
                break;
            }
            case kKeyGtCitation: {
                std::string s = ascii_value(ascii, ascii_len, location, n, value);
                if (!s.empty()) {
                    gt_citation = std::move(s);
                }
                break;
            }
            default:
                break;
        }
    }
    // 32767 is "user-defined", not an EPSG code. Prefer a real (non-user-
    // defined) projected code, then a real geographic one: a file may carry
    // both, and a vertical code must never be mistaken for either.
    const auto real = [](std::uint16_t code) {
        return code != 0 && code != kModelUserDefined ? code : std::uint16_t{0};
    };
    const std::uint16_t projected_code = real(projected_type);
    const std::uint16_t geographic_code = real(geographic_type);
    const std::uint16_t type = projected_code != 0 ? projected_code : geographic_code;
    out.epsg = static_cast<int>(type);
    // Citation priority: PCS, then geographic, then the general GTCitation.
    if (pcs_citation.has_value()) {
        out.citation = std::move(pcs_citation);
    } else if (geog_citation.has_value()) {
        out.citation = std::move(geog_citation);
    } else if (gt_citation.has_value()) {
        out.citation = std::move(gt_citation);
    }
    return out;
}

/// The CRS a file records: EPSG key first, then WKT in the citation, then the
/// local frame. Always populated in a PROJ-enabled build; a build without the
/// CRS engine returns the EPSG number only.
struct ReadCrsInfo {
    int epsg = 0;
    std::optional<crs::CoordinateSystem> crs;
};

ReadCrsInfo read_crs(TIFF* tif) {
    const GeoKeys keys = read_geo_keys(tif);
    ReadCrsInfo out;
    out.epsg = keys.epsg;
#if defined(ALPHASHAPE_USE_PROJ)
    if (keys.epsg != 0) {
        try {
            out.crs = crs::CoordinateSystem::from_epsg(keys.epsg);
            return out;
        } catch (const ValueError&) {
            // A code this PROJ build does not know: try the citation instead.
        }
    }
    if (keys.citation.has_value() && !keys.citation->empty()) {
        // ArcGIS writes its WKT as "ESRI PE String = <WKT>" in GTCitation;
        // strip the marker before handing the text to PROJ.
        constexpr const char* kEsriPrefix = "ESRI PE String = ";
        std::string wkt = *keys.citation;
        if (wkt.rfind(kEsriPrefix, 0) == 0) {
            wkt.erase(0, std::strlen(kEsriPrefix));
        }
        try {
            out.crs = crs::CoordinateSystem::from_wkt(wkt);
            return out;
        } catch (const ValueError&) {
            // The citation is a plain name (or malformed WKT): fall back local.
        }
    }
    out.crs = crs::CoordinateSystem::local();
#else
    (void)tif;
#endif
    return out;
}

std::optional<double> read_nodata(TIFF* tif) {
    char* text = nullptr;
    if (TIFFGetField(tif, kTagGdalNodata, &text) == 0 || text == nullptr) {
        return std::nullopt;
    }
    char* end = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text) {
        return std::nullopt;  // not parseable
    }
    return value;
}

/// Reads every pixel into `out`, handling tiled and stripped files. The
/// destination is sized and zero/nodata-padded by the caller.
void read_pixels(TIFF* tif, const ReadLayout& layout, const std::string& path,
                 std::uint8_t* out, std::size_t out_row_bytes) {
    const std::size_t sample_bytes = static_cast<std::size_t>(layout.bits_per_sample) / 8U;
    const std::size_t pixel_bytes =
        static_cast<std::size_t>(layout.channels) * sample_bytes;
    if (layout.tiled) {
        const tmsize_t tile_size = TIFFTileSize(tif);
        const tmsize_t tile_row = TIFFTileRowSize(tif);
        if (tile_size <= 0 || tile_row <= 0) {
            throw ProjectIOError("'" + path + "': tiled TIFF with unusable tile size");
        }
        if (static_cast<std::size_t>(tile_row) <
            static_cast<std::size_t>(layout.tile_width) * pixel_bytes) {
            throw ProjectIOError("'" + path + "': tile row is smaller than its pixels");
        }
        std::vector<std::uint8_t> tile(static_cast<std::size_t>(tile_size));
        for (int y = 0; y < layout.height; y += layout.tile_height) {
            for (int x = 0; x < layout.width; x += layout.tile_width) {
                if (TIFFReadTile(tif, tile.data(), static_cast<std::uint32_t>(x),
                                 static_cast<std::uint32_t>(y), 0, 0) < 0) {
                    throw ProjectIOError("'" + path + "': failed to read a tile");
                }
                const int copy_w = std::min(layout.tile_width, layout.width - x);
                const int copy_h = std::min(layout.tile_height, layout.height - y);
                const std::size_t copy_bytes =
                    static_cast<std::size_t>(copy_w) * pixel_bytes;
                for (int ty = 0; ty < copy_h; ++ty) {
                    const std::uint8_t* src =
                        tile.data() + static_cast<std::size_t>(ty) *
                                          static_cast<std::size_t>(tile_row);
                    std::uint8_t* dst = out +
                                        static_cast<std::size_t>(y + ty) * out_row_bytes +
                                        static_cast<std::size_t>(x) * pixel_bytes;
                    std::memcpy(dst, src, copy_bytes);
                }
            }
        }
        return;
    }

    const tmsize_t scanline = TIFFScanlineSize(tif);
    if (scanline <= 0 || static_cast<std::size_t>(scanline) > out_row_bytes) {
        throw ProjectIOError("'" + path + "': unusable scanline size");
    }
    for (int y = 0; y < layout.height; ++y) {
        std::uint8_t* dst = out + static_cast<std::size_t>(y) * out_row_bytes;
        if (TIFFReadScanline(tif, dst, static_cast<std::uint32_t>(y), 0) < 0) {
            throw ProjectIOError("'" + path + "': failed to read scanline " + std::to_string(y));
        }
    }
}

}  // namespace

GeoTiffInfo read_geotiff_info(const std::string& path) {
    TiffOpener opener;
    TiffCloser close;
    close.tif = opener.open(path, "r");
    TIFF* tif = close.tif;

    const ReadLayout layout = read_layout(tif, path, /*any_band_count=*/true);
    GeoTiffInfo info;
    info.grid = read_grid(tif, path, layout.width, layout.height);
    info.channels = layout.channels;
    info.bits_per_sample = layout.bits_per_sample;
    info.is_float = layout.is_float;
    ReadCrsInfo crs_info = read_crs(tif);
    info.epsg = crs_info.epsg;
    const GeoKeys geo_keys = read_geo_keys(tif);
    info.vertical_epsg = geo_keys.vertical_epsg;
    info.vertical_user_defined = geo_keys.vertical_user_defined;
    info.vertical_citation = geo_keys.vertical_citation;
    info.vertical_units = geo_keys.vertical_units;
    info.crs = std::move(crs_info.crs);
    info.tiled = layout.tiled;
    info.nodata = read_nodata(tif);
    return info;
}

GeoRaster<float> read_geotiff_float(const std::string& path) {
    TiffOpener opener;
    TiffCloser close;
    close.tif = opener.open(path, "r");
    TIFF* tif = close.tif;

    const ReadLayout layout = read_layout(tif, path);
    if (!layout.is_float) {
        throw ProjectIOError("'" + path + "': not a 32-bit float GeoTIFF (bits=" +
                             std::to_string(layout.bits_per_sample) + ")");
    }
    if (layout.channels != 1) {
        throw ProjectIOError("'" + path + "': float GeoTIFF must have exactly one band");
    }

    GeoRaster<float> raster;
    raster.grid = read_grid(tif, path, layout.width, layout.height);
    raster.channels = 1;
    raster.data.assign(static_cast<std::size_t>(layout.width) *
                           static_cast<std::size_t>(layout.height),
                       0.0F);
    const std::size_t row_bytes = static_cast<std::size_t>(layout.width) * sizeof(float);
    read_pixels(tif, layout, path, reinterpret_cast<std::uint8_t*>(raster.data.data()), row_bytes);
    return raster;
}

GeoTiffInfo read_geotiff_float_streaming(const std::string& path,
                                         const GeoTiffWindowWriter& write_window) {
    if (!write_window) {
        throw ValueError("GeoTIFF: a streaming read needs a window writer");
    }
    TiffOpener opener;
    TiffCloser close;
    close.tif = opener.open(path, "r");
    TIFF* tif = close.tif;

    const ReadLayout layout = read_layout(tif, path);
    if (!layout.is_float) {
        throw ProjectIOError("'" + path + "': not a 32-bit float GeoTIFF (bits=" +
                             std::to_string(layout.bits_per_sample) + ")");
    }
    if (layout.channels != 1) {
        throw ProjectIOError("'" + path + "': float GeoTIFF must have exactly one band");
    }
    GeoTiffInfo info = read_geotiff_info(path);
    if (!info.is_float || info.channels != 1) {
        throw ProjectIOError("'" + path + "': float GeoTIFF must be a single-band float raster");
    }

    if (layout.tiled) {
        const tmsize_t tile_size = TIFFTileSize(tif);
        const tmsize_t tile_row = TIFFTileRowSize(tif);
        if (tile_size <= 0 || tile_row <= 0) {
            throw ProjectIOError("'" + path + "': tiled TIFF with unusable tile size");
        }
        std::vector<std::uint8_t> tile(static_cast<std::size_t>(tile_size));
        std::vector<float> window;
        for (int y = 0; y < layout.height; y += layout.tile_height) {
            for (int x = 0; x < layout.width; x += layout.tile_width) {
                if (TIFFReadTile(tif, tile.data(), static_cast<std::uint32_t>(x),
                                 static_cast<std::uint32_t>(y), 0, 0) < 0) {
                    throw ProjectIOError("'" + path + "': failed to read a tile");
                }
                const int copy_w = std::min(layout.tile_width, layout.width - x);
                const int copy_h = std::min(layout.tile_height, layout.height - y);
                window.assign(static_cast<std::size_t>(copy_w) * static_cast<std::size_t>(copy_h),
                              0.0F);
                for (int ty = 0; ty < copy_h; ++ty) {
                    const std::uint8_t* src =
                        tile.data() + static_cast<std::size_t>(ty) *
                                          static_cast<std::size_t>(tile_row);
                    std::memcpy(window.data() + static_cast<std::size_t>(ty) *
                                                    static_cast<std::size_t>(copy_w),
                                src, static_cast<std::size_t>(copy_w) * sizeof(float));
                }
                write_window(x, y, copy_w, copy_h, window.data());
            }
        }
    } else {
        const tmsize_t scanline = TIFFScanlineSize(tif);
        if (scanline <= 0 ||
            static_cast<std::size_t>(scanline) <
                static_cast<std::size_t>(layout.width) * sizeof(float)) {
            throw ProjectIOError("'" + path + "': unusable scanline size");
        }
        std::vector<float> row(static_cast<std::size_t>(layout.width));
        for (int y = 0; y < layout.height; ++y) {
            if (TIFFReadScanline(tif, row.data(), static_cast<std::uint32_t>(y), 0) < 0) {
                throw ProjectIOError("'" + path + "': failed to read scanline " +
                                     std::to_string(y));
            }
            write_window(0, y, layout.width, 1, row.data());
        }
    }
    return info;
}

GeoRaster<std::uint8_t> read_geotiff_u8(const std::string& path) {
    TiffOpener opener;
    TiffCloser close;
    close.tif = opener.open(path, "r");
    TIFF* tif = close.tif;

    const ReadLayout layout = read_layout(tif, path);
    if (layout.is_float || layout.bits_per_sample != 8) {
        throw ProjectIOError("'" + path + "': not an 8-bit GeoTIFF");
    }

    GeoRaster<std::uint8_t> raster;
    raster.grid = read_grid(tif, path, layout.width, layout.height);
    raster.channels = layout.channels;
    raster.data.assign(static_cast<std::size_t>(layout.width) *
                           static_cast<std::size_t>(layout.height) *
                           static_cast<std::size_t>(layout.channels),
                       0);
    const std::size_t row_bytes = static_cast<std::size_t>(layout.width) *
                                  static_cast<std::size_t>(layout.channels);
    read_pixels(tif, layout, path, raster.data.data(), row_bytes);
    return raster;
}

GeoTiffInfo read_geotiff_u8_streaming(const std::string& path,
                                      const GeoTiffU8WindowWriter& write_window) {
    if (!write_window) {
        throw ValueError("GeoTIFF: a streaming read needs a window writer");
    }
    TiffOpener opener;
    TiffCloser close;
    close.tif = opener.open(path, "r");
    TIFF* tif = close.tif;

    const ReadLayout layout = read_layout(tif, path);
    if (layout.is_float || layout.bits_per_sample != 8) {
        throw ProjectIOError("'" + path + "': not an 8-bit GeoTIFF");
    }
    const GeoTiffInfo info = read_geotiff_info(path);
    const std::size_t pixel_bytes = static_cast<std::size_t>(layout.channels);

    if (layout.tiled) {
        const tmsize_t tile_size = TIFFTileSize(tif);
        const tmsize_t tile_row = TIFFTileRowSize(tif);
        if (tile_size <= 0 || tile_row <= 0) {
            throw ProjectIOError("'" + path + "': tiled TIFF with unusable tile size");
        }
        if (static_cast<std::size_t>(tile_row) <
            static_cast<std::size_t>(layout.tile_width) * pixel_bytes) {
            throw ProjectIOError("'" + path + "': tile row is smaller than its pixels");
        }
        std::vector<std::uint8_t> tile(static_cast<std::size_t>(tile_size));
        std::vector<std::uint8_t> window;
        for (int y = 0; y < layout.height; y += layout.tile_height) {
            for (int x = 0; x < layout.width; x += layout.tile_width) {
                if (TIFFReadTile(tif, tile.data(), static_cast<std::uint32_t>(x),
                                 static_cast<std::uint32_t>(y), 0, 0) < 0) {
                    throw ProjectIOError("'" + path + "': failed to read a tile");
                }
                const int copy_w = std::min(layout.tile_width, layout.width - x);
                const int copy_h = std::min(layout.tile_height, layout.height - y);
                const std::size_t copy_bytes = static_cast<std::size_t>(copy_w) * pixel_bytes;
                window.assign(copy_bytes * static_cast<std::size_t>(copy_h), 0);
                for (int ty = 0; ty < copy_h; ++ty) {
                    std::memcpy(window.data() + static_cast<std::size_t>(ty) * copy_bytes,
                                tile.data() + static_cast<std::size_t>(ty) *
                                                  static_cast<std::size_t>(tile_row),
                                copy_bytes);
                }
                write_window(x, y, copy_w, copy_h, window.data());
            }
        }
        return info;
    }

    const tmsize_t scanline = TIFFScanlineSize(tif);
    const std::size_t row_bytes = static_cast<std::size_t>(layout.width) * pixel_bytes;
    if (scanline <= 0 || static_cast<std::size_t>(scanline) > row_bytes) {
        throw ProjectIOError("'" + path + "': unusable scanline size");
    }
    // Deliver the rows in bands of about 4 MiB: a window per row would make the
    // store rewrite each of its tiles once per row.
    const int band_rows = static_cast<int>(std::clamp<std::size_t>(
        (std::size_t{4} << 20U) / std::max<std::size_t>(row_bytes, 1U), 1U,
        static_cast<std::size_t>(layout.height)));
    std::vector<std::uint8_t> band(row_bytes * static_cast<std::size_t>(band_rows));
    for (int y = 0; y < layout.height; y += band_rows) {
        const int rows = std::min(band_rows, layout.height - y);
        for (int r = 0; r < rows; ++r) {
            if (TIFFReadScanline(tif, band.data() + static_cast<std::size_t>(r) * row_bytes,
                                 static_cast<std::uint32_t>(y + r), 0) < 0) {
                throw ProjectIOError("'" + path + "': failed to read scanline " +
                                     std::to_string(y + r));
            }
        }
        write_window(0, y, layout.width, rows, band.data());
    }
    return info;
}

GeoRaster<std::uint16_t> read_geotiff_u16(const std::string& path) {
    TiffOpener opener;
    TiffCloser close;
    close.tif = opener.open(path, "r");
    TIFF* tif = close.tif;

    const ReadLayout layout = read_layout(tif, path);
    if (layout.is_float || layout.bits_per_sample != 16) {
        throw ProjectIOError("'" + path + "': not a 16-bit GeoTIFF");
    }

    GeoRaster<std::uint16_t> raster;
    raster.grid = read_grid(tif, path, layout.width, layout.height);
    raster.channels = layout.channels;
    raster.data.assign(static_cast<std::size_t>(layout.width) *
                           static_cast<std::size_t>(layout.height) *
                           static_cast<std::size_t>(layout.channels),
                       0);
    const std::size_t row_bytes = static_cast<std::size_t>(layout.width) *
                                  static_cast<std::size_t>(layout.channels) * sizeof(std::uint16_t);
    read_pixels(tif, layout, path, reinterpret_cast<std::uint8_t*>(raster.data.data()), row_bytes);
    return raster;
}

void write_world_file(const std::string& path, const RasterGrid& grid) {
    if (grid.width <= 0 || grid.height <= 0) {
        throw ValueError("world file: grid has non-positive dimensions");
    }
    if (!(grid.pixel_size_x > 0.0) || !(grid.pixel_size_y > 0.0)) {
        throw ValueError("world file: grid has non-positive pixel size");
    }
    const Eigen::Vector2d top_left = grid.pixel_center(0, 0);
    std::ofstream out(path);
    if (!out) {
        throw ProjectIOError("world file: cannot open '" + path + "' for writing");
    }
    // Six lines: A, D, B, E, C, F in the ESRI convention. "%.17g" round-trips
    // an IEEE double exactly.
    out.precision(17);
    out << grid.pixel_size_x << '\n'
        << 0.0 << '\n'
        << 0.0 << '\n'
        << -grid.pixel_size_y << '\n'
        << top_left.x() << '\n'
        << top_left.y() << '\n';
    if (!out) {
        throw ProjectIOError("world file: failed to write '" + path + "'");
    }
}

}  // namespace alphashape
