#pragma once

// A minimal LAS reader for classifier training only (WP-15.14). Reads positions and
// the classification byte of LAS 1.2-1.4 files, point formats 0-10, uncompressed. It
// ignores everything else (colour, intensity, VLRs, waveforms). M18's full reader
// replaces it for the application; this one is deliberately not shipped.

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace alphashape::tools {

struct LasPoints {
    std::vector<Eigen::Vector3d> points;
    std::vector<std::uint8_t> las_class;  ///< ASPRS code (low 5 bits for formats 0-5)
};

namespace las_detail {

template <class T>
T read_le(const std::vector<char>& buffer, std::size_t offset) {
    T value{};
    if (offset + sizeof(T) > buffer.size()) {
        throw std::runtime_error("las: truncated file");
    }
    std::memcpy(&value, buffer.data() + offset, sizeof(T));  // little-endian host assumed
    return value;
}

}  // namespace las_detail

inline LasPoints read_las_min(const std::string& path) {
    using las_detail::read_le;
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("las: cannot open " + path);
    }
    std::vector<char> header(375);
    in.read(header.data(), static_cast<std::streamsize>(header.size()));
    header.resize(static_cast<std::size_t>(in.gcount()));
    if (header.size() < 227 || std::memcmp(header.data(), "LASF", 4) != 0) {
        throw std::runtime_error("las: not a LAS file: " + path);
    }
    const std::uint8_t minor = static_cast<std::uint8_t>(header[25]);
    const std::uint32_t data_offset = read_le<std::uint32_t>(header, 96);
    const std::uint8_t format_byte = static_cast<std::uint8_t>(header[104]);
    const std::uint16_t record_length = read_le<std::uint16_t>(header, 105);
    std::uint64_t count = read_le<std::uint32_t>(header, 107);
    if (minor >= 4 && header.size() >= 375) {
        const std::uint64_t wide = read_le<std::uint64_t>(header, 247);
        if (wide != 0) {
            count = wide;
        }
    }
    if ((format_byte & 0x80U) != 0U) {
        throw std::runtime_error("las: compressed (LAZ) files are not supported");
    }
    const unsigned format = format_byte & 0x3FU;
    if (format > 10 || record_length < 20) {
        throw std::runtime_error("las: unsupported point format " + std::to_string(format));
    }
    const double scale[3] = {read_le<double>(header, 131), read_le<double>(header, 139),
                             read_le<double>(header, 147)};
    const double offset[3] = {read_le<double>(header, 155), read_le<double>(header, 163),
                              read_le<double>(header, 171)};
    const std::size_t class_at = format >= 6 ? 16 : 15;
    if (class_at >= record_length) {
        throw std::runtime_error("las: point record too short");
    }

    in.seekg(static_cast<std::streamoff>(data_offset), std::ios::beg);
    LasPoints out;
    out.points.reserve(static_cast<std::size_t>(count));
    out.las_class.reserve(static_cast<std::size_t>(count));
    std::vector<char> record(record_length);
    for (std::uint64_t i = 0; i < count; ++i) {
        in.read(record.data(), static_cast<std::streamsize>(record.size()));
        if (in.gcount() != static_cast<std::streamsize>(record.size())) {
            throw std::runtime_error("las: truncated point data in " + path);
        }
        const double x = static_cast<double>(read_le<std::int32_t>(record, 0)) * scale[0] + offset[0];
        const double y = static_cast<double>(read_le<std::int32_t>(record, 4)) * scale[1] + offset[1];
        const double z = static_cast<double>(read_le<std::int32_t>(record, 8)) * scale[2] + offset[2];
        out.points.emplace_back(x, y, z);
        const std::uint8_t raw = static_cast<std::uint8_t>(record[class_at]);
        out.las_class.push_back(format >= 6 ? raw : static_cast<std::uint8_t>(raw & 0x1FU));
    }
    return out;
}

}  // namespace alphashape::tools
