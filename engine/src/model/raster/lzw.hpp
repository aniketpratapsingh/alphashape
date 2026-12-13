/// TIFF LZW (compression 5) encoder and decoder, written from the TIFF 6.0
/// specification (section 13): MSB-first variable-width codes of 9 to 12 bits,
/// ClearCode 256, EndOfInformation 257, first table entry 258, and the "early
/// change" switch of the code width (one code before the table fills the
/// current width).
///
/// The encoder always starts a strip with a Clear code and resets the table
/// before it would overflow 12 bits, so its output is a valid LZW strip for
/// any TIFF reader.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace alphashape::lzw {

/// Compresses `size` bytes into one self-contained TIFF LZW stream
/// (Clear ... EndOfInformation).
std::vector<std::uint8_t> encode(const std::uint8_t* data, std::size_t size);

/// Decompresses one TIFF LZW stream. `expected_size` is the number of bytes the
/// strip must hold: when non-zero, decoding stops there and a shorter result is
/// an error. Throws ProjectIOError on a corrupt stream (a code that is not in
/// the table, an early end of data).
std::vector<std::uint8_t> decode(const std::uint8_t* data, std::size_t size,
                                 std::size_t expected_size = 0);

}  // namespace alphashape::lzw
