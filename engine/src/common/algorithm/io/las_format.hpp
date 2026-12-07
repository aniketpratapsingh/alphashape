#pragma once

// Byte-level facts about the LAS file family (versions 1.0 to 1.4, point data record
// formats 0 to 10) shared by the reader, the writer and the LAZ glue: header sizes,
// record layouts and little-endian field access. Nothing here touches the file system.

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace alphashape::las {

/// Size of the public header block of a file of the given minor version.
inline std::size_t header_size_for_minor(int minor) {
    if (minor <= 2) {
        return 227;
    }
    return minor == 3 ? 235 : 375;
}

inline bool valid_point_format(int format) { return format >= 0 && format <= 10; }

/// Formats 6..10 are the LAS 1.4 "extended" records.
inline bool is_extended_format(int format) { return format >= 6; }

inline bool format_has_gps(int format) {
    return format == 1 || format == 3 || format == 4 || format == 5 || format >= 6;
}
inline bool format_has_rgb(int format) {
    return format == 2 || format == 3 || format == 5 || format == 7 || format == 8 ||
           format == 10;
}
inline bool format_has_nir(int format) { return format == 8 || format == 10; }
inline bool format_has_wave(int format) {
    return format == 4 || format == 5 || format == 9 || format == 10;
}

/// Record length of a format with no extra bytes.
inline std::size_t base_record_length(int format) {
    switch (format) {
        case 0: return 20;
        case 1: return 28;
        case 2: return 26;
        case 3: return 34;
        case 4: return 57;
        case 5: return 63;
        case 6: return 30;
        case 7: return 36;
        case 8: return 38;
        case 9: return 59;
        case 10: return 67;
        default: return 0;
    }
}

/// Byte offsets of the optional fields inside one record of `format`.
struct RecordLayout {
    std::size_t gps = 0;
    std::size_t rgb = 0;
    std::size_t nir = 0;
    bool has_gps = false;
    bool has_rgb = false;
    bool has_nir = false;
};

inline RecordLayout record_layout(int format) {
    RecordLayout layout;
    layout.has_gps = format_has_gps(format);
    layout.has_rgb = format_has_rgb(format);
    layout.has_nir = format_has_nir(format);
    if (!is_extended_format(format)) {
        layout.gps = 20;
        if (format == 2) {
            layout.rgb = 20;
        } else if (format == 3 || format == 5) {
            layout.rgb = 28;
        }
    } else {
        layout.gps = 22;
        layout.rgb = 30;
        layout.nir = 36;
    }
    return layout;
}

// Bits of the unified per-point flag byte (LasAttributes::flags).
constexpr std::uint8_t kFlagSynthetic = 1U << 0;
constexpr std::uint8_t kFlagKeyPoint = 1U << 1;
constexpr std::uint8_t kFlagWithheld = 1U << 2;
constexpr std::uint8_t kFlagOverlap = 1U << 3;
constexpr std::uint8_t kFlagScanDirection = 1U << 4;
constexpr std::uint8_t kFlagEdge = 1U << 5;

/// Scan-angle resolution of the extended formats, degrees per count.
constexpr double kExtendedScanAngleStep = 0.006;

// Little-endian access, independent of the host byte order.
inline std::uint16_t get_u16(const unsigned char* p) {
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}
inline std::uint32_t get_u32(const unsigned char* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}
inline std::uint64_t get_u64(const unsigned char* p) {
    return static_cast<std::uint64_t>(get_u32(p)) |
           (static_cast<std::uint64_t>(get_u32(p + 4)) << 32);
}
inline double get_f64(const unsigned char* p) {
    const std::uint64_t bits = get_u64(p);
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}
inline void put_u16(unsigned char* p, std::uint16_t v) {
    p[0] = static_cast<unsigned char>(v & 0xFFU);
    p[1] = static_cast<unsigned char>((v >> 8) & 0xFFU);
}
inline void put_u32(unsigned char* p, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        p[i] = static_cast<unsigned char>((v >> (8 * i)) & 0xFFU);
    }
}
inline void put_u64(unsigned char* p, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<unsigned char>((v >> (8 * i)) & 0xFFU);
    }
}
inline void put_f64(unsigned char* p, double v) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    put_u64(p, bits);
}

}  // namespace alphashape::las
