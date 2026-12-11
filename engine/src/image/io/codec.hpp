#pragma once

// Internal codec interface. Not installed and not included by anything outside
// src/image/: it exists so that each codec translation unit can pull in its own
// C library header (jpeglib.h / png.h / tiffio.h) without leaking those headers
// into image_io.hpp's consumers.
//
// Every function here obeys the decode contract documented in image_io.hpp:
// the result is 1- or 3-channel 8-bit data, alpha dropped, palette expanded,
// 16-bit rounded down to 8, and unsupported layouts rejected with Error.
//
// JPEG and PNG are handed the bytes of the whole file because both libraries
// expose a memory source (jpeg_mem_src, png_set_read_fn). TIFF is handed a path
// because libtiff's per-handle error handler is only reachable through
// TIFFOpenExt, and threading its client-callback form through a byte span buys
// nothing here.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "base/utils/error.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"

namespace alphashape::image_detail {

/// The largest dimension, in pixels, a decode will accept. A corrupt header can
/// easily claim 2^32-16 in a 4-byte width field; refusing anything beyond a
/// million per side keeps the pixel-buffer arithmetic away from overflow and
/// stops a hostile file from driving the process into the OOM killer.
inline constexpr std::uint32_t kMaxDimension = 1U << 20;  // 1,048,576
/// The largest total decoded buffer, in bytes. 4 GiB is far beyond any image
/// the pipeline will meet while still being small enough that a bogus size is
/// rejected instead of allocated.
inline constexpr std::uint64_t kMaxDecodeBytes = 4ULL << 30;

/// Validates dimensions and the size of a tightly packed buffer of
/// `bytes_per_pixel` each. Throws Error with `what` on any violation, so a
/// codec can call this before it allocates anything.
void check_decodable(std::uint64_t width, std::uint64_t height, std::uint64_t bytes_per_pixel,
                     const std::string& what);

/// Reads an entire file. Throws ProjectIOError if it cannot be opened or read.
std::vector<std::uint8_t> read_file_bytes(const std::string& path);

/// Reads at most `max_bytes` from the head of a file. Used for format sniffing
/// and header probes, so a 100 MB photo is never pulled into memory just to
/// learn it is a PNG. Throws ProjectIOError if the file cannot be opened.
std::vector<std::uint8_t> read_file_prefix(const std::string& path, std::size_t max_bytes);

ImageInfo jpeg_info(const std::uint8_t* data, std::size_t size);
Image jpeg_decode(const std::uint8_t* data, std::size_t size);
/// Decode at 1/`denom` of the stored resolution using libjpeg's DCT scaling.
/// `denom` must be 1, 2, 4 or 8; any other value decodes at full resolution.
/// The output dimensions are ceil(width/denom) x ceil(height/denom).
Image jpeg_decode_scaled(const std::uint8_t* data, std::size_t size, int denom);

ImageInfo png_info(const std::uint8_t* data, std::size_t size);
Image png_decode(const std::uint8_t* data, std::size_t size);
/// As png_decode, and also returns the alpha plane (width * height bytes) in
/// `alpha`; left empty when the file stores no alpha (grey+alpha, RGBA only).
Image png_decode_with_alpha(const std::uint8_t* data, std::size_t size,
                            std::vector<std::uint8_t>& alpha);

/// Encode an 8-bit Image as a PNG byte stream. Channel count selects the colour
/// type: 1 -> grey, 3 -> RGB, 4 -> RGBA (an Image only ever holds 1 or 3, the
/// 4-channel case exists so the encoder can serve a future RGBA page). The
/// returned bytes are a complete PNG file, no alignment or padding. Throws
/// Error on an unsupported channel count or a libpng failure.
std::vector<std::uint8_t> png_encode(const Image& image);

/// As png_encode, from a tightly packed interleaved 8-bit buffer of `channels`
/// (1, 3 or 4) samples per pixel. This is how an RGB image plus an alpha plane
/// reaches the encoder: an Image never holds 4 channels.
std::vector<std::uint8_t> png_encode_raw(int width, int height, int channels,
                                         const std::uint8_t* pixels);

ImageInfo tiff_info(const std::string& path);
Image tiff_decode(const std::string& path);
/// As tiff_decode, plus the alpha plane when the file stores one (else empty).
Image tiff_decode_with_alpha(const std::string& path, std::vector<std::uint8_t>& alpha);
/// Decodes one stored sample of a multiband TIFF as a single-channel grey
/// image. `channel` is 0-based; a value outside the file's sample count throws
/// ProjectIOError. This is how a multispectral band stack (up to 8 samples)
/// reaches the 8-bit pipeline; the default decode is unchanged.
Image tiff_decode_channel(const std::string& path, int channel);

/// The PNM header probe reused by read_image_info; the pixels are still read by
/// the existing read_pnm().
ImageInfo pnm_info(const std::uint8_t* data, std::size_t size);

/// Decode `path` and box-downsample it by `factor` in one pass, producing
/// exactly what decode-full-then-box_downsample(factor) produces, but without
/// holding the full-resolution frame where the codec allows it. PNG accumulates
/// `factor` rows at a time; TIFF reads strip by strip; JPEG decodes at full
/// resolution row by row (libjpeg's DCT scaling is NOT a box filter, so it is
/// not used). Anything unsupported falls back to the two-step path. `factor`
/// must be a power of two >= 1. The output is (width/factor) x (height/factor),
/// matching downsample_box's floor geometry.
Image read_image_downscaled(const std::string& path, int factor);

/// A row sink for the streaming decoders. `row` points at one decoded row of
/// `width` pixels, `channels` interleaved 8-bit samples, valid only for the
/// duration of the call. `y` is the row's index in the full-resolution image.
using RowSink = std::function<void(int y, const std::uint8_t* row, int width, int channels)>;

/// Decode a PNG row by row, handing each converted 8-bit row to `sink`. The
/// conversion matches png_decode (alpha dropped, palette expanded, 16-bit
/// rounded). Returns the decoded geometry. Throws Error on a malformed file.
ImageInfo png_decode_rows(const std::uint8_t* data, std::size_t size, const RowSink& sink);

/// Decode a JPEG row by row at full resolution (no DCT scaling), handing each
/// converted 8-bit row to `sink`. Returns the decoded geometry.
ImageInfo jpeg_decode_rows(const std::uint8_t* data, std::size_t size, const RowSink& sink);

/// Decode a TIFF row by row, handing each converted 8-bit row to `sink`.
/// Returns the decoded geometry.
ImageInfo tiff_decode_rows(const std::string& path, const RowSink& sink);

}  // namespace alphashape::image_detail
