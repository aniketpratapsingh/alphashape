#include "model/raster/tile_codec.hpp"

#include <cstring>
#include <limits>
#include <string>

#include <zlib.h>

#include "base/utils/error.hpp"

namespace alphashape {

namespace {

constexpr std::size_t kHeaderBytes = 24;
constexpr char kMagic[4] = {'T', 'R', 'S', '1'};

// The format is little-endian and the samples are written in host order, so a
// big-endian host would silently produce a file no other machine reads. Refuse
// to compile there instead of adding a byte-swap path nothing exercises.
static_assert(sizeof(float) == 4, "tile samples assume 32-bit float");
static_assert(sizeof(std::uint16_t) == 2, "tile header assumes 16-bit u16");
static_assert(sizeof(std::uint32_t) == 4, "tile header assumes 32-bit u32");
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__)
static_assert(__BYTE_ORDER__ != __ORDER_BIG_ENDIAN__,
              "tile store assumes a little-endian host");
#endif

void put_u16(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xFFU);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFU);
}

void put_u32(std::uint8_t* p, std::uint32_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xFFU);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFU);
    p[2] = static_cast<std::uint8_t>((v >> 16) & 0xFFU);
    p[3] = static_cast<std::uint8_t>((v >> 24) & 0xFFU);
}

std::uint16_t get_u16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[0]) |
                                      (static_cast<std::uint16_t>(p[1]) << 8));
}

std::uint32_t get_u32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

std::int32_t get_i32(const std::uint8_t* p) {
    const std::uint32_t u = get_u32(p);
    std::int32_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

}  // namespace

std::size_t tile_element_size(TileDType dtype) {
    switch (dtype) {
        case TileDType::Float32:
            return sizeof(float);
        case TileDType::UInt8:
            return sizeof(std::uint8_t);
    }
    throw ProjectIOError("tile: unknown dtype");
}

std::vector<std::uint8_t> encode_tile(const TileHeader& header, const void* samples,
                                      std::size_t sample_bytes, int compression) {
    if (header.width == 0 || header.height == 0) {
        throw ValueError("tile: zero-sized tile");
    }
    if (header.channels == 0) {
        throw ValueError("tile: zero channels");
    }
    const std::size_t expected =
        static_cast<std::size_t>(header.width) * static_cast<std::size_t>(header.height) *
        static_cast<std::size_t>(header.channels) * tile_element_size(header.dtype);
    if (sample_bytes != expected) {
        throw ValueError("tile: sample byte count does not match the header");
    }
    if (sample_bytes > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw ValueError("tile: payload too large for the header");
    }

    // compress2() takes a uLongf length; the sample count is bounded above by
    // the u32 payload field, so it fits a 32-bit uLong on every platform.
    uLongf out_len = compressBound(static_cast<uLong>(sample_bytes));
    std::vector<std::uint8_t> payload(static_cast<std::size_t>(out_len));
    const int level = compression < 0 ? Z_DEFAULT_COMPRESSION : compression;
    const int rc = compress2(payload.data(), &out_len,
                             static_cast<const Bytef*>(samples),
                             static_cast<uLong>(sample_bytes), level);
    if (rc != Z_OK) {
        throw ProjectIOError("tile: compression failed");
    }
    payload.resize(static_cast<std::size_t>(out_len));

    std::vector<std::uint8_t> out(kHeaderBytes + payload.size());
    std::uint8_t* p = out.data();
    std::memcpy(p, kMagic, sizeof(kMagic));
    p[4] = header.level;
    p[5] = static_cast<std::uint8_t>(header.dtype);
    put_u16(p + 6, header.channels);
    put_u32(p + 8, static_cast<std::uint32_t>(header.tx));
    put_u32(p + 12, static_cast<std::uint32_t>(header.ty));
    put_u16(p + 16, header.width);
    put_u16(p + 18, header.height);
    put_u32(p + 20, static_cast<std::uint32_t>(payload.size()));
    if (!payload.empty()) {
        std::memcpy(p + kHeaderBytes, payload.data(), payload.size());
    }
    return out;
}

TileHeader decode_tile(const std::uint8_t* data, std::size_t size,
                       std::vector<std::uint8_t>& samples) {
    if (data == nullptr || size < kHeaderBytes) {
        throw ProjectIOError("tile: truncated header");
    }
    if (std::memcmp(data, kMagic, sizeof(kMagic)) != 0) {
        throw ProjectIOError("tile: bad magic");
    }
    TileHeader header;
    header.level = data[4];
    const std::uint8_t dtype_byte = data[5];
    if (dtype_byte != static_cast<std::uint8_t>(TileDType::Float32) &&
        dtype_byte != static_cast<std::uint8_t>(TileDType::UInt8)) {
        throw ProjectIOError("tile: unknown dtype byte");
    }
    header.dtype = static_cast<TileDType>(dtype_byte);
    header.channels = get_u16(data + 6);
    header.tx = get_i32(data + 8);
    header.ty = get_i32(data + 12);
    header.width = get_u16(data + 16);
    header.height = get_u16(data + 18);
    header.payload_bytes = get_u32(data + 20);

    if (header.channels == 0) {
        throw ProjectIOError("tile: zero channels");
    }
    if (header.width == 0 || header.height == 0) {
        throw ProjectIOError("tile: zero-sized tile");
    }
    if (header.payload_bytes != size - kHeaderBytes) {
        throw ProjectIOError("tile: payload length does not match the file size");
    }

    const std::size_t expected =
        static_cast<std::size_t>(header.width) * static_cast<std::size_t>(header.height) *
        static_cast<std::size_t>(header.channels) * tile_element_size(header.dtype);
    if (expected > static_cast<std::size_t>(std::numeric_limits<uLongf>::max())) {
        throw ProjectIOError("tile: inflated size too large");
    }

    samples.assign(expected, std::uint8_t{0});
    uLongf out_len = static_cast<uLongf>(expected);
    const int rc = uncompress(samples.data(), &out_len, data + kHeaderBytes,
                              static_cast<uLong>(header.payload_bytes));
    if (rc != Z_OK) {
        throw ProjectIOError("tile: corrupt compressed payload");
    }
    if (static_cast<std::size_t>(out_len) != expected) {
        throw ProjectIOError("tile: inflated size does not match the header");
    }
    return header;
}

}  // namespace alphashape
