#pragma once

/// @file write_formats.hpp
/// @brief Encoders for the output formats ConvertImages offers (WP-15.12):
/// TIFF, PNG, JPEG, BMP and TGA, all 8-bit.
///
/// One entry point, write_image_file(), takes an Image (1 or 3 channels) plus
/// an optional alpha plane. With an alpha plane the file is written as RGBA
/// (a grey image is expanded to RGB first, so every format that stores alpha
/// stores it the same way). JPEG has no alpha channel; asking for one is a
/// ValueError rather than a silently dropped plane.
///
/// OpenEXR is not built (it arrives with the M19 dependency set), so `exr` is
/// not a member of OutputFormat; parse_output_format() reports it with a clear
/// message through output_format_error().

#include <cstdint>
#include <string>
#include <vector>

#include "image/image.hpp"

namespace alphashape {

enum class OutputFormat { Tiff, Png, Jpeg, Bmp, Tga };

struct WriteOptions {
    /// JPEG quality, 1..100.
    int jpeg_quality = 90;
    /// TIFF compression: "None", "LZW" or "Deflate" (case-insensitive).
    std::string tiff_compression = "LZW";
};

/// Parse a format name ("tif", "tiff", "png", "jpg", "jpeg", "bmp", "tga";
/// case-insensitive). Returns false for any other text, including "exr".
bool parse_output_format(const std::string& text, OutputFormat& format);

/// The text to put in an error for a format name parse_output_format refused:
/// names the accepted choices, and says why "exr" is unavailable.
std::string output_format_error(const std::string& text);

/// File extension without the dot: "tif", "png", "jpg", "bmp" or "tga".
const char* output_format_extension(OutputFormat format);

/// Encode a tightly packed 8-bit grey (1) or RGB (3) buffer as a JPEG byte stream.
/// Throws ValueError for another channel count or a quality outside 1..100 and
/// ProjectIOError when libjpeg fails.
std::vector<std::uint8_t> encode_jpeg_bytes(int width, int height, int channels,
                                            const std::uint8_t* pixels, int quality);

/// Encode `image` (and `alpha`, when non-null, one byte per pixel with the
/// image's width * height entries) and write it to `path`. Throws ValueError
/// for an invalid argument and ProjectIOError when the file cannot be written.
void write_image_file(const std::string& path, const Image& image,
                      const std::vector<std::uint8_t>* alpha, OutputFormat format,
                      const WriteOptions& options = WriteOptions{});

}  // namespace alphashape
