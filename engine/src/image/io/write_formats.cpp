#include "image/io/write_formats.hpp"

#include <algorithm>
#include <cctype>
#include <csetjmp>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <jerror.h>
#include <jpeglib.h>
#include <tiffio.h>

#include "base/utils/error.hpp"
#include "image/io/codec.hpp"

namespace alphashape {
namespace {

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](char c) {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    });
    return text;
}

/// The pixels as an interleaved buffer: the image's own channels, or RGBA when
/// an alpha plane is given. `channels` receives the sample count.
std::vector<std::uint8_t> interleave(const Image& image,
                                     const std::vector<std::uint8_t>* alpha,
                                     int& channels) {
    const std::size_t pixels =
        static_cast<std::size_t>(image.width()) * static_cast<std::size_t>(image.height());
    const std::size_t source_channels = static_cast<std::size_t>(image.channels());
    if (alpha == nullptr) {
        channels = image.channels();
        return std::vector<std::uint8_t>(image.data(), image.data() + image.size_bytes());
    }
    if (alpha->size() != pixels) {
        throw ValueError("write_image_file: alpha plane size does not match the image");
    }
    channels = 4;
    std::vector<std::uint8_t> out(pixels * 4U);
    for (std::size_t i = 0; i < pixels; ++i) {
        for (std::size_t c = 0; c < 3U; ++c) {
            out[i * 4U + c] = image.data()[i * source_channels + (source_channels == 1U ? 0U : c)];
        }
        out[i * 4U + 3U] = (*alpha)[i];
    }
    return out;
}

void write_bytes(const std::string& path, const std::uint8_t* data, std::size_t size) {
    std::FILE* file = std::fopen(path.c_str(), "wb");
    if (file == nullptr) {
        throw ProjectIOError("cannot open '" + path + "' for writing");
    }
    const std::size_t written = size == 0 ? 0 : std::fwrite(data, 1, size, file);
    const int closed = std::fclose(file);
    if (written != size || closed != 0) {
        throw ProjectIOError("failed to write '" + path + "'");
    }
}

void put16(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
}

void put32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    put16(out, v & 0xFFFFU);
    put16(out, (v >> 16U) & 0xFFFFU);
}

// ---- BMP ------------------------------------------------------------------
// BITMAPFILEHEADER + BITMAPINFOHEADER, uncompressed, bottom-up rows padded to
// 4 bytes. Grey is an 8-bit paletted image with a 256-entry grey palette; RGB
// is 24-bit BGR; RGBA is 32-bit BGRA.
std::vector<std::uint8_t> encode_bmp(int width, int height, int channels,
                                     const std::vector<std::uint8_t>& px) {
    const std::uint32_t bits = channels == 1 ? 8U : (channels == 3 ? 24U : 32U);
    const std::size_t w = static_cast<std::size_t>(width);
    const std::size_t row_bytes = (w * bits / 8U + 3U) & ~static_cast<std::size_t>(3);
    const std::size_t palette = channels == 1 ? 1024U : 0U;
    const std::size_t data_offset = 14U + 40U + palette;
    const std::size_t data_size = row_bytes * static_cast<std::size_t>(height);
    if (data_offset + data_size > 0xFFFFFFFFULL) {
        throw ValueError("BMP: image is too large for the format");
    }
    std::vector<std::uint8_t> out;
    out.reserve(data_offset + data_size);
    out.push_back('B');
    out.push_back('M');
    put32(out, static_cast<std::uint32_t>(data_offset + data_size));
    put32(out, 0);
    put32(out, static_cast<std::uint32_t>(data_offset));
    put32(out, 40);
    put32(out, static_cast<std::uint32_t>(width));
    put32(out, static_cast<std::uint32_t>(height));  // positive: bottom-up
    put16(out, 1);
    put16(out, bits);
    put32(out, 0);  // BI_RGB
    put32(out, static_cast<std::uint32_t>(data_size));
    put32(out, 2835);
    put32(out, 2835);
    put32(out, channels == 1 ? 256U : 0U);
    put32(out, 0);
    if (channels == 1) {
        for (std::uint32_t i = 0; i < 256U; ++i) {
            out.push_back(static_cast<std::uint8_t>(i));
            out.push_back(static_cast<std::uint8_t>(i));
            out.push_back(static_cast<std::uint8_t>(i));
            out.push_back(0);
        }
    }
    const std::size_t ch = static_cast<std::size_t>(channels);
    for (int y = height - 1; y >= 0; --y) {
        const std::uint8_t* row = px.data() + static_cast<std::size_t>(y) * w * ch;
        std::size_t used = 0;
        for (std::size_t x = 0; x < w; ++x) {
            if (channels == 1) {
                out.push_back(row[x]);
                used += 1;
            } else {
                out.push_back(row[x * ch + 2U]);
                out.push_back(row[x * ch + 1U]);
                out.push_back(row[x * ch]);
                used += 3;
                if (channels == 4) {
                    out.push_back(row[x * ch + 3U]);
                    used += 1;
                }
            }
        }
        for (; used < row_bytes; ++used) {
            out.push_back(0);
        }
    }
    return out;
}

// ---- TGA ------------------------------------------------------------------
// Uncompressed, top-left origin: type 3 (grey) or type 2 (BGR / BGRA).
std::vector<std::uint8_t> encode_tga(int width, int height, int channels,
                                     const std::vector<std::uint8_t>& px) {
    if (width > 65535 || height > 65535) {
        throw ValueError("TGA: image sides are limited to 65535 pixels");
    }
    std::vector<std::uint8_t> out;
    out.reserve(18U + px.size());
    out.push_back(0);                                   // id length
    out.push_back(0);                                   // no colour map
    out.push_back(channels == 1 ? 3 : 2);               // image type
    for (int i = 0; i < 5; ++i) out.push_back(0);       // colour map spec
    put16(out, 0);                                      // x origin
    put16(out, 0);                                      // y origin
    put16(out, static_cast<std::uint32_t>(width));
    put16(out, static_cast<std::uint32_t>(height));
    out.push_back(static_cast<std::uint8_t>(channels == 1 ? 8 : channels * 8));
    out.push_back(static_cast<std::uint8_t>((channels == 4 ? 8U : 0U) | 0x20U));  // top-left
    const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    const std::size_t ch = static_cast<std::size_t>(channels);
    for (std::size_t i = 0; i < count; ++i) {
        if (channels == 1) {
            out.push_back(px[i]);
        } else {
            out.push_back(px[i * ch + 2U]);
            out.push_back(px[i * ch + 1U]);
            out.push_back(px[i * ch]);
            if (channels == 4) out.push_back(px[i * ch + 3U]);
        }
    }
    return out;
}

// ---- JPEG -----------------------------------------------------------------
struct JpegWriteError {
    jpeg_error_mgr base;
    jmp_buf jump;
    char message[JMSG_LENGTH_MAX];
};

void jpeg_write_error_exit(j_common_ptr cinfo) {
    JpegWriteError* err = reinterpret_cast<JpegWriteError*>(cinfo->err);
    (*cinfo->err->format_message)(cinfo, err->message);
    std::longjmp(err->jump, 1);
}

void jpeg_write_emit(j_common_ptr, int) {}

struct JpegWriteState {
    JpegWriteState() {
        std::memset(&cinfo, 0, sizeof(cinfo));
        err.message[0] = '\0';
        cinfo.err = jpeg_std_error(&err.base);
        err.base.error_exit = jpeg_write_error_exit;
        err.base.emit_message = jpeg_write_emit;
    }
    ~JpegWriteState() {
        if (created) {
            jpeg_destroy_compress(&cinfo);
        }
        std::free(buffer);
    }
    jpeg_compress_struct cinfo{};
    JpegWriteError err{};
    bool created = false;
    unsigned char* buffer = nullptr;
    unsigned long size = 0;
};

std::vector<std::uint8_t> encode_jpeg(int width, int height, int channels,
                                      const std::vector<std::uint8_t>& px, int quality) {
    if (channels == 4) {
        throw ValueError("JPEG cannot store an alpha channel; use png, tif, bmp or tga");
    }
    const std::unique_ptr<JpegWriteState> state(new JpegWriteState());
    if (setjmp(state->err.jump) != 0) {
        throw ProjectIOError("JPEG: " + std::string(state->err.message));
    }
    jpeg_create_compress(&state->cinfo);
    state->created = true;
    jpeg_mem_dest(&state->cinfo, &state->buffer, &state->size);
    state->cinfo.image_width = static_cast<JDIMENSION>(width);
    state->cinfo.image_height = static_cast<JDIMENSION>(height);
    state->cinfo.input_components = channels;
    state->cinfo.in_color_space = channels == 1 ? JCS_GRAYSCALE : JCS_RGB;
    jpeg_set_defaults(&state->cinfo);
    jpeg_set_quality(&state->cinfo, quality, TRUE);
    jpeg_start_compress(&state->cinfo, TRUE);
    const std::size_t row_bytes =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(channels);
    while (state->cinfo.next_scanline < state->cinfo.image_height) {
        JSAMPROW row = const_cast<JSAMPROW>(px.data() + state->cinfo.next_scanline * row_bytes);
        jpeg_write_scanlines(&state->cinfo, &row, 1);
    }
    jpeg_finish_compress(&state->cinfo);
    return std::vector<std::uint8_t>(state->buffer, state->buffer + state->size);
}

// ---- TIFF -----------------------------------------------------------------
int swallow(TIFF*, void*, const char*, const char*, va_list) { return 1; }

class SilentOptions {
public:
    SilentOptions() : options_(TIFFOpenOptionsAlloc()) {
        if (options_ != nullptr) {
            TIFFOpenOptionsSetErrorHandlerExtR(options_, swallow, nullptr);
            TIFFOpenOptionsSetWarningHandlerExtR(options_, swallow, nullptr);
        }
    }
    ~SilentOptions() {
        if (options_ != nullptr) {
            TIFFOpenOptionsFree(options_);
        }
    }
    SilentOptions(const SilentOptions&) = delete;
    SilentOptions& operator=(const SilentOptions&) = delete;
    TIFFOpenOptions* get() const { return options_; }

private:
    TIFFOpenOptions* options_ = nullptr;
};

void write_tiff(const std::string& path, int width, int height, int channels,
                const std::vector<std::uint8_t>& px, const std::string& compression_name) {
    const std::string name = lower(compression_name);
    std::uint16_t compression = COMPRESSION_LZW;
    if (name == "none") {
        compression = COMPRESSION_NONE;
    } else if (name == "deflate" || name == "zip") {
        compression = COMPRESSION_ADOBE_DEFLATE;
    } else if (name != "lzw" && !name.empty()) {
        throw ValueError("unknown TIFF compression '" + compression_name +
                         "'; use None, LZW or Deflate");
    }
    SilentOptions options;
    if (options.get() == nullptr) {
        throw ProjectIOError("TIFF: cannot allocate open options");
    }
    TIFF* raw = TIFFOpenExt(path.c_str(), "w", options.get());
    if (raw == nullptr) {
        throw ProjectIOError("TIFF: cannot open '" + path + "' for writing");
    }
    const std::unique_ptr<TIFF, decltype(&TIFFClose)> tif(raw, &TIFFClose);
    bool ok = true;
    auto set = [&ok, &tif](std::uint32_t tag, auto value) {
        if (TIFFSetField(tif.get(), tag, value) != 1) {
            ok = false;
        }
    };
    set(TIFFTAG_IMAGEWIDTH, static_cast<std::uint32_t>(width));
    set(TIFFTAG_IMAGELENGTH, static_cast<std::uint32_t>(height));
    set(TIFFTAG_SAMPLESPERPIXEL, static_cast<std::uint16_t>(channels));
    set(TIFFTAG_BITSPERSAMPLE, static_cast<std::uint16_t>(8));
    set(TIFFTAG_SAMPLEFORMAT, static_cast<std::uint16_t>(SAMPLEFORMAT_UINT));
    set(TIFFTAG_PHOTOMETRIC, static_cast<std::uint16_t>(channels == 1 ? PHOTOMETRIC_MINISBLACK
                                                                      : PHOTOMETRIC_RGB));
    set(TIFFTAG_PLANARCONFIG, static_cast<std::uint16_t>(PLANARCONFIG_CONTIG));
    set(TIFFTAG_ORIENTATION, static_cast<std::uint16_t>(ORIENTATION_TOPLEFT));
    set(TIFFTAG_COMPRESSION, compression);
    if (channels == 4) {
        std::uint16_t extra = EXTRASAMPLE_UNASSALPHA;
        if (TIFFSetField(tif.get(), TIFFTAG_EXTRASAMPLES, 1, &extra) != 1) {
            ok = false;
        }
    }
    const std::size_t row_bytes =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(channels);
    set(TIFFTAG_ROWSPERSTRIP, static_cast<std::uint32_t>(TIFFDefaultStripSize(tif.get(), 0)));
    if (!ok) {
        throw ProjectIOError("TIFF: cannot configure '" + path + "'");
    }
    std::vector<std::uint8_t> row(row_bytes);
    for (int y = 0; y < height && ok; ++y) {
        std::memcpy(row.data(), px.data() + static_cast<std::size_t>(y) * row_bytes, row_bytes);
        if (TIFFWriteScanline(tif.get(), row.data(), static_cast<std::uint32_t>(y), 0) < 0) {
            ok = false;
        }
    }
    if (!ok) {
        throw ProjectIOError("TIFF: writing '" + path + "' failed");
    }
}

}  // namespace

std::vector<std::uint8_t> encode_jpeg_bytes(int width, int height, int channels,
                                            const std::uint8_t* pixels, int quality) {
    if (channels != 1 && channels != 3) {
        throw ValueError("JPEG encoding needs 1 or 3 channels");
    }
    if (width <= 0 || height <= 0 || pixels == nullptr || quality < 1 || quality > 100) {
        throw ValueError("JPEG encoding: invalid size or quality");
    }
    const std::vector<std::uint8_t> px(
        pixels, pixels + static_cast<std::size_t>(width) * static_cast<std::size_t>(height) *
                             static_cast<std::size_t>(channels));
    return encode_jpeg(width, height, channels, px, quality);
}

bool parse_output_format(const std::string& text, OutputFormat& format) {
    const std::string name = lower(text);
    if (name == "tif" || name == "tiff") {
        format = OutputFormat::Tiff;
    } else if (name == "png") {
        format = OutputFormat::Png;
    } else if (name == "jpg" || name == "jpeg") {
        format = OutputFormat::Jpeg;
    } else if (name == "bmp") {
        format = OutputFormat::Bmp;
    } else if (name == "tga") {
        format = OutputFormat::Tga;
    } else {
        return false;
    }
    return true;
}

std::string output_format_error(const std::string& text) {
    if (lower(text) == "exr") {
        return "image format 'exr' is not available: this build has no OpenEXR support; "
               "use tif, png, jpg, bmp or tga";
    }
    return "unknown image format '" + text + "'; use tif, png, jpg, bmp or tga";
}

const char* output_format_extension(OutputFormat format) {
    switch (format) {
        case OutputFormat::Tiff: return "tif";
        case OutputFormat::Png: return "png";
        case OutputFormat::Jpeg: return "jpg";
        case OutputFormat::Bmp: return "bmp";
        case OutputFormat::Tga: return "tga";
    }
    return "tif";
}

void write_image_file(const std::string& path, const Image& image,
                      const std::vector<std::uint8_t>* alpha, OutputFormat format,
                      const WriteOptions& options) {
    if (image.empty()) {
        throw ValueError("write_image_file: empty image");
    }
    if (options.jpeg_quality < 1 || options.jpeg_quality > 100) {
        throw ValueError("write_image_file: jpeg quality must be 1..100");
    }
    int channels = 0;
    const std::vector<std::uint8_t> px = interleave(image, alpha, channels);
    const int w = image.width();
    const int h = image.height();
    switch (format) {
        case OutputFormat::Tiff:
            write_tiff(path, w, h, channels, px, options.tiff_compression);
            return;
        case OutputFormat::Png: {
            const std::vector<std::uint8_t> bytes =
                image_detail::png_encode_raw(w, h, channels, px.data());
            write_bytes(path, bytes.data(), bytes.size());
            return;
        }
        case OutputFormat::Jpeg: {
            const std::vector<std::uint8_t> bytes =
                encode_jpeg(w, h, channels, px, options.jpeg_quality);
            write_bytes(path, bytes.data(), bytes.size());
            return;
        }
        case OutputFormat::Bmp: {
            const std::vector<std::uint8_t> bytes = encode_bmp(w, h, channels, px);
            write_bytes(path, bytes.data(), bytes.size());
            return;
        }
        case OutputFormat::Tga: {
            const std::vector<std::uint8_t> bytes = encode_tga(w, h, channels, px);
            write_bytes(path, bytes.data(), bytes.size());
            return;
        }
    }
}

}  // namespace alphashape
