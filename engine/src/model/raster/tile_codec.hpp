#pragma once

// One tile of a tiled raster store: a fixed 24-byte little-endian header
// followed by a zlib stream of little-endian samples.
//
// Header layout (24 bytes, every field little-endian):
//
//   offset  size  field
//   0       4     magic, the ASCII bytes "TRS1"
//   4       1     level (0 = base resolution, 1.. = overviews)
//   5       1     dtype (0 = 32-bit IEEE float, 1 = unsigned 8-bit)
//   6       2     channels (1..65535)
//   8       4     tile column index (signed)
//   12      4     tile row index (signed)
//   16      2     tile width in pixels (1..65535)
//   18      2     tile height in pixels (1..65535)
//   20      4     payload length in bytes (the compressed stream that follows)
//
// The samples are row-major and channel-interleaved, exactly as a GeoRaster
// stores them, and are written in the host's byte order. The format is defined
// as little-endian; the implementation asserts a little-endian host at compile
// time rather than byte-swapping every sample.
//
// The payload is a zlib stream (RFC 1950) produced by compress2(). A
// compression level of 0 disables compression (zlib stored blocks) but keeps
// the same container, so a reader never has to know which level wrote a tile.
// Decoding validates the magic, the field ranges, the declared payload length
// and the inflated size, and throws ProjectIOError on any mismatch; it never
// reads past the supplied buffer.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace alphashape {

/// The sample type a tile carries. The numeric values are the on-disk dtype
/// byte, so they must not be renumbered.
enum class TileDType : std::uint8_t {
    Float32 = 0,
    UInt8 = 1,
};

/// The decoded header of a tile. `payload_bytes` is the compressed length that
/// was read from the file; the other fields describe the samples.
struct TileHeader {
    std::uint8_t level = 0;
    TileDType dtype = TileDType::Float32;
    std::uint16_t channels = 1;
    std::int32_t tx = 0;
    std::int32_t ty = 0;
    std::uint16_t width = 0;
    std::uint16_t height = 0;
    std::uint32_t payload_bytes = 0;
};

/// Bytes per sample for a dtype (4 for float, 1 for uint8).
std::size_t tile_element_size(TileDType dtype);

/// Encode one tile. `samples` points at `sample_bytes` bytes of row-major,
/// channel-interleaved samples; `compression` is a zlib level (0..9, or a
/// negative value for the library default). Returns the header followed by the
/// compressed payload.
std::vector<std::uint8_t> encode_tile(const TileHeader& header, const void* samples,
                                      std::size_t sample_bytes, int compression);

/// Decode one tile. `data`/`size` is the whole file image. On success the
/// header is returned and `samples` holds the inflated sample bytes (its size
/// is width * height * channels * element size). Throws ProjectIOError when the
/// buffer is truncated, the magic is wrong, a field is out of range, the
/// declared payload length does not match the buffer, or the stream does not
/// inflate to the expected size.
TileHeader decode_tile(const std::uint8_t* data, std::size_t size,
                       std::vector<std::uint8_t>& samples);

}  // namespace alphashape
