#include "image/io/image_io.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstddef>
#include <filesystem>
#include <string>
#include <limits>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "image/io/codec.hpp"
#include "image/io/pnm.hpp"

namespace alphashape {

namespace {

bool starts_with(const std::vector<std::uint8_t>& bytes, const char* magic, std::size_t len) {
    if (bytes.size() < len) {
        return false;
    }
    for (std::size_t i = 0; i < len; ++i) {
        if (bytes[i] != static_cast<std::uint8_t>(magic[i])) {
            return false;
        }
    }
    return true;
}

/// The magic-byte sniff, shared by detect_image_format and the two readers so
/// the file is only ever opened once per public call.
ImageFormat detect_from_bytes(const std::vector<std::uint8_t>& bytes) {
    if (starts_with(bytes, "\xff\xd8\xff", 3)) {
        return ImageFormat::Jpeg;
    }
    static const std::uint8_t png_sig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    if (bytes.size() >= 8) {
        bool png = true;
        for (std::size_t i = 0; i < 8; ++i) {
            if (bytes[i] != png_sig[i]) {
                png = false;
                break;
            }
        }
        if (png) {
            return ImageFormat::Png;
        }
    }
    if (starts_with(bytes, "II*\0", 4) || starts_with(bytes, "MM\0*", 4)) {
        return ImageFormat::Tiff;
    }
    if (starts_with(bytes, "P5", 2) || starts_with(bytes, "P6", 2)) {
        return ImageFormat::Pnm;
    }
    return ImageFormat::Unknown;
}

/// The number of leading bytes every signature needs. 8 covers PNG's eight-byte
/// signature and the six-byte "Exif\0\0" a JPEG APP1 would start with; nothing
/// here needs more.
constexpr std::size_t kSignatureBytes = 8;

/// Box-downsample `src` by an integer factor: each output pixel is the mean of
/// the `denom` x `denom` source block it covers, with the last row/column of
/// blocks clipped to the image. Output dimensions are ceil(w/denom) x
/// ceil(h/denom), matching libjpeg's DCT-scaled size so a JPEG and a
/// box-downsampled PNG of the same source land on the same grid.
Image box_downsample(const Image& src, int denom) {
    const int out_w = (src.width() + denom - 1) / denom;
    const int out_h = (src.height() + denom - 1) / denom;
    const int channels = src.channels();
    Image out(out_w, out_h, channels);
    for (int oy = 0; oy < out_h; ++oy) {
        const int y0 = oy * denom;
        const int y1 = std::min(src.height(), y0 + denom);
        for (int ox = 0; ox < out_w; ++ox) {
            const int x0 = ox * denom;
            const int x1 = std::min(src.width(), x0 + denom);
            const int count = (x1 - x0) * (y1 - y0);
            for (int c = 0; c < channels; ++c) {
                int sum = 0;
                for (int y = y0; y < y1; ++y) {
                    for (int x = x0; x < x1; ++x) {
                        sum += src.at(x, y, c);
                    }
                }
                // Round to nearest so the mean does not drift dark.
                out.at(ox, oy, c) =
                    static_cast<std::uint8_t>((sum + count / 2) / count);
            }
        }
    }
    return out;
}

}  // namespace

bool has_supported_image_extension(const std::string& path) {
    std::string ext = std::filesystem::path(path).extension().string();
    if (!ext.empty() && ext.front() == '.') {
        ext.erase(ext.begin());
    }
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    // One entry per decoder in this file: JPEG, PNG, TIFF and the binary PNM
    // family. The PNM decoder reads P5/P6 only, so ".pbm" is deliberately
    // absent even though it is a Netpbm extension; listing it would make a
    // recursive import fail later at decode time instead of skipping it here.
    static const char* const kExtensions[] = {"jpg", "jpeg", "png", "tif", "tiff",
                                              "pnm", "pgm",  "ppm"};
    for (const char* known : kExtensions) {
        if (ext == known) {
            return true;
        }
    }
    return false;
}

ImageFormat detect_image_format(const std::string& path) {
    try {
        return detect_from_bytes(image_detail::read_file_prefix(path, kSignatureBytes));
    } catch (const Error&) {
        // A file that cannot be opened has no format; detection never throws.
        return ImageFormat::Unknown;
    }
}

ImageInfo read_image_info(const std::string& path) {
    const std::vector<std::uint8_t> bytes = image_detail::read_file_bytes(path);
    switch (detect_from_bytes(bytes)) {
        case ImageFormat::Jpeg:
            return image_detail::jpeg_info(bytes.data(), bytes.size());
        case ImageFormat::Png:
            return image_detail::png_info(bytes.data(), bytes.size());
        case ImageFormat::Tiff:
            return image_detail::tiff_info(path);
        case ImageFormat::Pnm:
            return image_detail::pnm_info(bytes.data(), bytes.size());
        case ImageFormat::Unknown:
            break;
    }
    throw ProjectIOError("'" + path + "': unrecognised image format");
}

Image read_image(const std::string& path) {
    const std::vector<std::uint8_t> bytes = image_detail::read_file_bytes(path);
    switch (detect_from_bytes(bytes)) {
        case ImageFormat::Jpeg:
            return image_detail::jpeg_decode(bytes.data(), bytes.size());
        case ImageFormat::Png:
            return image_detail::png_decode(bytes.data(), bytes.size());
        case ImageFormat::Tiff:
            return image_detail::tiff_decode(path);
        case ImageFormat::Pnm:
            // PNM pixel decoding already exists; reuse it rather than growing a
            // second implementation that could drift.
            return read_pnm(path);
        case ImageFormat::Unknown:
            break;
    }
    throw ProjectIOError("'" + path + "': unrecognised image format");
}

Image read_image_channel(const std::string& path, int channel) {
    if (channel < 0) {
        throw ValueError("read_image_channel: channel must be >= 0");
    }
    const std::vector<std::uint8_t> bytes = image_detail::read_file_bytes(path);
    if (detect_from_bytes(bytes) != ImageFormat::Tiff) {
        throw ProjectIOError("'" + path +
                             "': channel selection needs a TIFF; other formats have no "
                             "multiband samples");
    }
    return image_detail::tiff_decode_channel(path, channel);
}

ScaledImage read_image_scaled(const std::string& path, int denom) {
    // Only the power-of-two ratios are universally supported by libjpeg's DCT
    // scaling; anything else falls back to full resolution so the caller's
    // geometry (which divides by the returned denom) stays correct.
    if (denom != 2 && denom != 4 && denom != 8) {
        denom = 1;
    }
    const std::vector<std::uint8_t> bytes = image_detail::read_file_bytes(path);
    const ImageFormat format = detect_from_bytes(bytes);
    if (format == ImageFormat::Jpeg) {
        return ScaledImage{image_detail::jpeg_decode_scaled(bytes.data(), bytes.size(), denom),
                           denom};
    }
    // Every other format decodes in full; the box downsample still shrinks the
    // resident frame by denom^2, which is what the photo cache is bounded by.
    // Decode from the bytes already read rather than re-opening the file.
    Image full;
    switch (format) {
        case ImageFormat::Png:
            full = image_detail::png_decode(bytes.data(), bytes.size());
            break;
        case ImageFormat::Tiff:
            full = image_detail::tiff_decode(path);
            break;
        case ImageFormat::Pnm:
            full = read_pnm(path);
            break;
        case ImageFormat::Jpeg:
        case ImageFormat::Unknown:
            throw ProjectIOError("'" + path + "': unrecognised image format");
    }
    if (denom == 1) {
        return ScaledImage{std::move(full), 1};
    }
    return ScaledImage{box_downsample(full, denom), denom};
}

std::vector<std::uint8_t> encode_png(const Image& image) {
    return image_detail::png_encode(image);
}

void write_png(const std::string& path, const Image& image) {
    const std::vector<std::uint8_t> bytes = image_detail::png_encode(image);
    std::FILE* file = std::fopen(path.c_str(), "wb");
    if (file == nullptr) {
        throw ProjectIOError("write_png: cannot open '" + path + "' for writing");
    }
    std::size_t written = 0;
    if (!bytes.empty()) {
        written = std::fwrite(bytes.data(), 1, bytes.size(), file);
    }
    const int close_result = std::fclose(file);
    if (written != bytes.size() || close_result != 0) {
        throw ProjectIOError("write_png: failed to write '" + path + "'");
    }
}

}  // namespace alphashape
