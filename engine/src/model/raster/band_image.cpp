#include "model/raster/band_image.hpp"

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <tiffio.h>

#include "base/io/geotiff_tags.hpp"
#include "base/utils/error.hpp"

namespace alphashape {
namespace {

/// Per-handle silent error/warning handlers, so a corrupt file throws instead
/// of printing. Mirrors the GeoTIFF reader's approach: the handlers are local
/// to the handle, never the process-global ones, so two threads can decode at
/// once.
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
        return 1;
    }

    TIFF* open(const std::string& path) {
        if (options == nullptr) {
            throw ProjectIOError("BandImage: cannot allocate TIFF open options");
        }
        install_geotiff_tags();
        TIFFOpenOptionsSetErrorHandlerExtR(options, handler, this);
        TIFFOpenOptionsSetWarningHandlerExtR(options, handler, this);
        TIFF* tif = TIFFOpenExt(path.c_str(), "r", options);
        if (tif == nullptr) {
            throw ProjectIOError("BandImage: cannot open '" + path + "'" +
                                 (last_message.empty() ? "" : " (" + last_message + ")"));
        }
        return tif;
    }
};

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

/// The first IFD's pixel layout, validated against what this reader supports.
struct Layout {
    int width = 0;
    int height = 0;
    int bands = 1;
    int bits = 8;
    bool is_float = false;
    bool tiled = false;
    int tile_width = 0;
    int tile_height = 0;
};

Layout read_layout(TIFF* tif, const std::string& path) {
    Layout out;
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

    if (planar == PLANARCONFIG_SEPARATE) {
        throw ProjectIOError("'" + path +
                             "': planar-separate TIFF is not supported; only chunky "
                             "(interleaved) multiband files can be read");
    }
    if (planar != PLANARCONFIG_CONTIG) {
        throw ProjectIOError("'" + path + "': unknown planar configuration");
    }
    if (samples < 1 || samples > 8) {
        throw ProjectIOError("'" + path + "': unsupported band count (" +
                             std::to_string(samples) + "); 1 to 8 bands are supported");
    }
    if (bits != 8 && bits != 16 && bits != 32) {
        throw ProjectIOError("'" + path + "': only 8-, 16- and 32-bit samples are supported (got " +
                             std::to_string(bits) + ")");
    }
    if (bits == 32) {
        if (sample_format != SAMPLEFORMAT_IEEEFP) {
            throw ProjectIOError("'" + path + "': 32-bit samples must be IEEE float");
        }
        out.is_float = true;
    } else if (sample_format != SAMPLEFORMAT_UINT && sample_format != SAMPLEFORMAT_VOID &&
               sample_format != SAMPLEFORMAT_INT) {
        throw ProjectIOError("'" + path + "': unsupported sample format");
    }

    // Bound the geometry before any buffer is sized from it.
    constexpr std::uint64_t kMaxSide = 1U << 20U;
    if (width > kMaxSide || height > kMaxSide) {
        throw ProjectIOError("'" + path + "': TIFF declares an implausible size");
    }
    const std::uint64_t bytes = static_cast<std::uint64_t>(width) *
                                static_cast<std::uint64_t>(height) *
                                static_cast<std::uint64_t>(samples) *
                                static_cast<std::uint64_t>(bits / 8U);
    if (bytes > (std::uint64_t{4} << 30)) {
        throw ProjectIOError("'" + path + "': TIFF declares an implausible size");
    }

    out.width = static_cast<int>(width);
    out.height = static_cast<int>(height);
    out.bands = static_cast<int>(samples);
    out.bits = static_cast<int>(bits);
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

/// The georeferencing tags, or a unit-pixel grid at the origin when absent.
RasterGrid read_grid(TIFF* tif, const Layout& layout) {
    double origin_x = 0.0;
    double origin_y = 0.0;
    std::uint16_t tp_count = 0;
    double* tp = nullptr;
    if (TIFFGetField(tif, kTagModelTiepoint, &tp_count, &tp) != 0 && tp != nullptr &&
        tp_count >= 6) {
        origin_x = tp[3];
        origin_y = tp[4];
    }
    double psx = 1.0;
    double psy = 1.0;
    std::uint16_t ps_count = 0;
    double* ps = nullptr;
    if (TIFFGetField(tif, kTagModelPixelScale, &ps_count, &ps) != 0 && ps != nullptr &&
        ps_count >= 2) {
        psx = ps[0];
        psy = ps[1];
    }
    if (!(psx > 0.0) || !(psy > 0.0)) {
        psx = 1.0;
        psy = 1.0;
    }
    RasterGrid grid;
    grid.width = layout.width;
    grid.height = layout.height;
    grid.origin_x = origin_x;
    grid.origin_y = origin_y;
    grid.pixel_size_x = psx;
    grid.pixel_size_y = psy;
    return grid;
}

/// Reads every pixel into `raw` in the file's native sample width, chunky.
void read_raw_pixels(TIFF* tif, const Layout& layout, const std::string& path,
                     std::vector<std::uint8_t>& raw) {
    const std::size_t sample_bytes = static_cast<std::size_t>(layout.bits) / 8U;
    const std::size_t pixel_bytes = static_cast<std::size_t>(layout.bands) * sample_bytes;
    raw.assign(static_cast<std::size_t>(layout.width) * static_cast<std::size_t>(layout.height) *
                   pixel_bytes,
               0);
    const std::size_t row_stride = static_cast<std::size_t>(layout.width) * pixel_bytes;

    if (layout.tiled) {
        const tmsize_t tile_size = TIFFTileSize(tif);
        const tmsize_t tile_row = TIFFTileRowSize(tif);
        if (tile_size <= 0 || tile_row <= 0) {
            throw ProjectIOError("'" + path + "': tiled TIFF with unusable tile size");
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
                const std::size_t copy_bytes = static_cast<std::size_t>(copy_w) * pixel_bytes;
                if (copy_bytes > static_cast<std::size_t>(tile_row)) {
                    throw ProjectIOError("'" + path + "': tile row is smaller than its pixels");
                }
                for (int ty = 0; ty < copy_h; ++ty) {
                    const std::uint8_t* src =
                        tile.data() + static_cast<std::size_t>(ty) *
                                          static_cast<std::size_t>(tile_row);
                    std::uint8_t* dst = raw.data() +
                                        static_cast<std::size_t>(y + ty) * row_stride +
                                        static_cast<std::size_t>(x) * pixel_bytes;
                    std::memcpy(dst, src, copy_bytes);
                }
            }
        }
        return;
    }

    const tmsize_t scanline = TIFFScanlineSize(tif);
    if (scanline <= 0 || static_cast<std::size_t>(scanline) < row_stride) {
        throw ProjectIOError("'" + path + "': unusable scanline size");
    }
    std::vector<std::uint8_t> row(static_cast<std::size_t>(scanline));
    for (int y = 0; y < layout.height; ++y) {
        if (TIFFReadScanline(tif, row.data(), static_cast<std::uint32_t>(y), 0) < 0) {
            throw ProjectIOError("'" + path + "': failed to read scanline " +
                                 std::to_string(y));
        }
        std::memcpy(raw.data() + static_cast<std::size_t>(y) * row_stride, row.data(),
                    row_stride);
    }
}

/// One sample widened to float. libtiff hands back host-order samples.
float load_sample(const std::uint8_t* p, const Layout& layout) {
    if (layout.is_float) {
        float value = 0.0F;
        std::memcpy(&value, p, sizeof(value));
        return value;
    }
    if (layout.bits == 8) {
        return static_cast<float>(p[0]);
    }
    if (layout.bits == 16) {
        std::uint16_t value = 0;
        std::memcpy(&value, p, sizeof(value));
        return static_cast<float>(value);
    }
    std::uint32_t value = 0;
    std::memcpy(&value, p, sizeof(value));
    return static_cast<float>(value);
}

}  // namespace

BandImageInfo read_band_image_info(const std::string& path) {
    TiffOpener opener;
    TiffCloser close;
    close.tif = opener.open(path);
    TIFF* tif = close.tif;
    const Layout layout = read_layout(tif, path);
    BandImageInfo info;
    info.bands = layout.bands;
    info.bits = layout.bits;
    info.width = layout.width;
    info.height = layout.height;
    info.is_float = layout.is_float;
    return info;
}

BandImage read_band_image(const std::string& path) {
    TiffOpener opener;
    TiffCloser close;
    close.tif = opener.open(path);
    TIFF* tif = close.tif;

    const Layout layout = read_layout(tif, path);
    std::vector<std::uint8_t> raw;
    read_raw_pixels(tif, layout, path, raw);

    BandImage out;
    out.bands = layout.bands;
    out.bits = layout.bits;
    const RasterGrid grid = read_grid(tif, layout);
    const std::size_t cells =
        static_cast<std::size_t>(layout.width) * static_cast<std::size_t>(layout.height);
    const std::size_t sample_bytes = static_cast<std::size_t>(layout.bits) / 8U;
    const std::size_t pixel_bytes = static_cast<std::size_t>(layout.bands) * sample_bytes;

    out.planes.resize(static_cast<std::size_t>(layout.bands));
    for (GeoRaster<float>& plane : out.planes) {
        plane.grid = grid;
        plane.channels = 1;
        plane.data.assign(cells, 0.0F);
    }
    for (int row = 0; row < layout.height; ++row) {
        const std::uint8_t* src =
            raw.data() + static_cast<std::size_t>(row) * static_cast<std::size_t>(layout.width) *
                             pixel_bytes;
        for (int col = 0; col < layout.width; ++col) {
            const std::uint8_t* pixel = src + static_cast<std::size_t>(col) * pixel_bytes;
            const std::size_t cell = static_cast<std::size_t>(row) *
                                         static_cast<std::size_t>(layout.width) +
                                     static_cast<std::size_t>(col);
            for (int band = 0; band < layout.bands; ++band) {
                out.planes[static_cast<std::size_t>(band)].data[cell] = load_sample(
                    pixel + static_cast<std::size_t>(band) * sample_bytes, layout);
            }
        }
    }
    return out;
}

}  // namespace alphashape
