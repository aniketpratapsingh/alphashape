#include "common/algorithm/io/las_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <optional>
#include <utility>
#include <string>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/io/las_crs.hpp"
#include "common/algorithm/io/las_format.hpp"
#include "common/algorithm/io/laz_codec.hpp"
#include "model/cloud/point_attributes.hpp"

namespace alphashape {
namespace {

constexpr std::size_t kMinHeaderSize = 227;
constexpr std::uint64_t kMaxVlrPayload = 16ULL << 20;  // larger records are skipped

std::uint8_t class_from_code(std::uint8_t code, LasVersion version) {
    const std::optional<PointClass> mapped = from_las_class(code, version);
    return class_index(mapped.value_or(PointClass::Unclassified));
}

}  // namespace

struct LasReader::Impl {
    std::string path;
    std::ifstream file;
    std::unique_ptr<LazDecoder> laz;
    LasMetadata meta;
    std::vector<LasVlr> vlrs;
    std::size_t record_length = 0;
    std::uint64_t remaining = 0;
    std::uint64_t consumed = 0;
    las::RecordLayout layout;
    int format = 0;
    bool extended = false;
    // Decided on the first block: do the 16-bit colour channels hold 8-bit values?
    bool colour_depth_known = false;
    bool colour_is_8bit = false;
    std::vector<unsigned char> block;

    void parse_header();
    void read_vlrs(std::uint64_t file_size, std::uint32_t vlr_count, std::size_t header_size,
                   std::uint64_t point_offset);
    void read_evlrs(std::uint64_t file_size, const unsigned char* header);
    void decode(const unsigned char* records, std::size_t count, PointCloud& cloud);
};

void LasReader::Impl::parse_header() {
    file.open(path, std::ios::binary);
    if (!file) {
        throw Error("cannot open '" + path + "' for reading");
    }
    file.seekg(0, std::ios::end);
    const std::streamoff end = file.tellg();
    file.seekg(0, std::ios::beg);
    if (end < 0) {
        throw Error("cannot determine the size of '" + path + "'");
    }
    const std::uint64_t file_size = static_cast<std::uint64_t>(end);
    if (file_size < kMinHeaderSize) {
        throw ValueError("LAS: '" + path + "' is too small to hold a header");
    }

    unsigned char head[375] = {};
    const std::size_t want = static_cast<std::size_t>(std::min<std::uint64_t>(file_size, sizeof(head)));
    file.read(reinterpret_cast<char*>(head), static_cast<std::streamsize>(want));
    if (static_cast<std::size_t>(file.gcount()) != want) {
        throw Error("cannot read the header of '" + path + "'");
    }
    if (head[0] != 'L' || head[1] != 'A' || head[2] != 'S' || head[3] != 'F') {
        throw ValueError("LAS: '" + path + "' does not start with the LASF signature");
    }
    if (head[24] != 1 || head[25] > 4) {
        throw ValueError("LAS: unsupported version " + std::to_string(head[24]) + "." +
                         std::to_string(head[25]) + " in '" + path + "'");
    }
    meta.version_minor = head[25];

    const std::size_t expected_header = las::header_size_for_minor(meta.version_minor);
    const std::size_t header_size = las::get_u16(head + 94);
    if (header_size < expected_header || header_size > file_size) {
        throw ValueError("LAS: header size " + std::to_string(header_size) +
                         " is invalid for version 1." + std::to_string(meta.version_minor));
    }
    const std::uint64_t point_offset = las::get_u32(head + 96);
    if (point_offset < header_size || point_offset > file_size) {
        throw ValueError("LAS: offset to point data " + std::to_string(point_offset) +
                         " lies outside the file");
    }
    const std::uint32_t vlr_count = las::get_u32(head + 100);

    const unsigned char raw_format = head[104];
    meta.compressed = (raw_format & 0x80U) != 0;
    format = raw_format & 0x3FU;
    if (!las::valid_point_format(format)) {
        throw ValueError("LAS: unknown point data record format " + std::to_string(format));
    }
    if (las::is_extended_format(format) && meta.version_minor < 4) {
        throw ValueError("LAS: point format " + std::to_string(format) +
                         " needs LAS 1.4 but the file is 1." + std::to_string(meta.version_minor));
    }
    meta.point_format = static_cast<std::uint8_t>(format);
    extended = las::is_extended_format(format);
    layout = las::record_layout(format);

    record_length = las::get_u16(head + 105);
    if (record_length < las::base_record_length(format)) {
        throw ValueError("LAS: record length " + std::to_string(record_length) +
                         " is shorter than point format " + std::to_string(format) + " needs");
    }

    std::uint64_t count = las::get_u32(head + 107);
    if (meta.version_minor >= 4 && header_size >= 375) {
        const std::uint64_t wide = las::get_u64(head + 247);
        if (wide != 0 || count == 0) {
            count = wide;
        }
    }
    meta.point_count = count;
    remaining = count;

    for (int i = 0; i < 3; ++i) {
        meta.scale[i] = las::get_f64(head + 131 + 8 * i);
        meta.offset[i] = las::get_f64(head + 155 + 8 * i);
        if (!std::isfinite(meta.scale[i]) || meta.scale[i] == 0.0 || !std::isfinite(meta.offset[i])) {
            throw ValueError("LAS: header scale/offset are not usable");
        }
    }
    // Header order is max x, min x, max y, min y, max z, min z.
    for (int i = 0; i < 3; ++i) {
        meta.max[i] = las::get_f64(head + 179 + 16 * i);
        meta.min[i] = las::get_f64(head + 187 + 16 * i);
    }

    if (!meta.compressed) {
        // Checked against the file so a lying count cannot ask for gigabytes of memory.
        const std::uint64_t available = (file_size - point_offset) / record_length;
        if (count > available) {
            throw ValueError("LAS: header declares " + std::to_string(count) +
                             " points but the file holds only " + std::to_string(available));
        }
    }

    read_vlrs(file_size, vlr_count, header_size, point_offset);
    if (meta.version_minor >= 4 && header_size >= 375) {
        read_evlrs(file_size, head);
    }
    meta.crs = crs_from_vlrs(vlrs);
    meta.heights = heights_from_vlrs(vlrs, meta.crs);

    if (!meta.compressed) {
        file.clear();
        file.seekg(static_cast<std::streamoff>(point_offset));
    } else {
        file.close();
        laz = std::make_unique<LazDecoder>(path);
    }
}

void LasReader::Impl::read_vlrs(std::uint64_t file_size, std::uint32_t vlr_count,
                                std::size_t header_size, std::uint64_t point_offset) {
    (void)file_size;
    std::uint64_t at = header_size;
    for (std::uint32_t i = 0; i < vlr_count; ++i) {
        if (at + kLasVlrHeaderSize > point_offset) {
            throw ValueError("LAS: variable length record " + std::to_string(i) +
                             " runs past the start of the point data");
        }
        unsigned char vh[kLasVlrHeaderSize];
        file.clear();
        file.seekg(static_cast<std::streamoff>(at));
        file.read(reinterpret_cast<char*>(vh), static_cast<std::streamsize>(sizeof(vh)));
        if (static_cast<std::size_t>(file.gcount()) != sizeof(vh)) {
            throw ValueError("LAS: truncated variable length record header");
        }
        const std::uint64_t length = las::get_u16(vh + 20);
        if (at + kLasVlrHeaderSize + length > point_offset) {
            throw ValueError("LAS: variable length record " + std::to_string(i) +
                             " runs past the start of the point data");
        }
        LasVlr vlr;
        vlr.user_id.assign(reinterpret_cast<const char*>(vh + 2), 16);
        vlr.user_id.resize(std::char_traits<char>::length(vlr.user_id.c_str()));
        vlr.record_id = las::get_u16(vh + 18);
        vlr.data.resize(static_cast<std::size_t>(length));
        if (length > 0) {
            file.read(reinterpret_cast<char*>(vlr.data.data()), static_cast<std::streamsize>(length));
            if (static_cast<std::uint64_t>(file.gcount()) != length) {
                throw ValueError("LAS: truncated variable length record payload");
            }
        }
        vlrs.push_back(std::move(vlr));
        at += kLasVlrHeaderSize + length;
    }
}

void LasReader::Impl::read_evlrs(std::uint64_t file_size, const unsigned char* header) {
    const std::uint64_t start = las::get_u64(header + 235);
    const std::uint32_t count = las::get_u32(header + 243);
    std::uint64_t at = start;
    for (std::uint32_t i = 0; i < count && at != 0; ++i) {
        if (at + 60 > file_size) {
            return;  // an unreadable EVLR block only loses optional metadata
        }
        unsigned char eh[60];
        file.clear();
        file.seekg(static_cast<std::streamoff>(at));
        file.read(reinterpret_cast<char*>(eh), static_cast<std::streamsize>(sizeof(eh)));
        if (static_cast<std::size_t>(file.gcount()) != sizeof(eh)) {
            return;
        }
        const std::uint64_t length = las::get_u64(eh + 20);
        if (length > file_size || at + 60 + length > file_size) {
            return;
        }
        if (length <= kMaxVlrPayload) {
            LasVlr vlr;
            vlr.user_id.assign(reinterpret_cast<const char*>(eh + 2), 16);
            vlr.user_id.resize(std::char_traits<char>::length(vlr.user_id.c_str()));
            vlr.record_id = las::get_u16(eh + 18);
            vlr.data.resize(static_cast<std::size_t>(length));
            if (length > 0) {
                file.read(reinterpret_cast<char*>(vlr.data.data()),
                          static_cast<std::streamsize>(length));
                if (static_cast<std::uint64_t>(file.gcount()) != length) {
                    return;
                }
            }
            vlrs.push_back(std::move(vlr));
        }
        at += 60 + length;
    }
}

void LasReader::Impl::decode(const unsigned char* records, std::size_t count, PointCloud& cloud) {
    LasAttributes& attr = cloud.las_attributes;
    const bool want_colour = layout.has_rgb;

    if (want_colour && !colour_depth_known) {
        unsigned int highest = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const unsigned char* p = records + i * record_length + layout.rgb;
            highest = std::max({highest, static_cast<unsigned int>(las::get_u16(p)),
                                static_cast<unsigned int>(las::get_u16(p + 2)),
                                static_cast<unsigned int>(las::get_u16(p + 4))});
        }
        colour_is_8bit = highest <= 255U;
        colour_depth_known = true;
    }

    const LasVersion version = extended ? LasVersion::V1_4 : LasVersion::V1_2;
    for (std::size_t i = 0; i < count; ++i) {
        const unsigned char* p = records + i * record_length;
        const double x = static_cast<double>(static_cast<std::int32_t>(las::get_u32(p)));
        const double y = static_cast<double>(static_cast<std::int32_t>(las::get_u32(p + 4)));
        const double z = static_cast<double>(static_cast<std::int32_t>(las::get_u32(p + 8)));
        cloud.points.emplace_back(x * meta.scale[0] + meta.offset[0],
                                  y * meta.scale[1] + meta.offset[1],
                                  z * meta.scale[2] + meta.offset[2]);
        attr.intensity.push_back(las::get_u16(p + 12));

        std::uint8_t flags = 0;
        std::uint8_t code = 0;
        if (!extended) {
            const std::uint8_t bits = p[14];
            attr.return_number.push_back(static_cast<std::uint8_t>(bits & 0x07U));
            attr.number_of_returns.push_back(static_cast<std::uint8_t>((bits >> 3U) & 0x07U));
            if ((bits & 0x40U) != 0) {
                flags = static_cast<std::uint8_t>(flags | las::kFlagScanDirection);
            }
            if ((bits & 0x80U) != 0) {
                flags = static_cast<std::uint8_t>(flags | las::kFlagEdge);
            }
            const std::uint8_t cls = p[15];
            code = static_cast<std::uint8_t>(cls & 0x1FU);
            if ((cls & 0x20U) != 0) {
                flags = static_cast<std::uint8_t>(flags | las::kFlagSynthetic);
            }
            if ((cls & 0x40U) != 0) {
                flags = static_cast<std::uint8_t>(flags | las::kFlagKeyPoint);
            }
            if ((cls & 0x80U) != 0) {
                flags = static_cast<std::uint8_t>(flags | las::kFlagWithheld);
            }
            attr.scan_angle.push_back(static_cast<float>(static_cast<std::int8_t>(p[16])));
            attr.user_data.push_back(p[17]);
            attr.point_source_id.push_back(las::get_u16(p + 18));
        } else {
            attr.return_number.push_back(static_cast<std::uint8_t>(p[14] & 0x0FU));
            attr.number_of_returns.push_back(static_cast<std::uint8_t>(p[14] >> 4U));
            const std::uint8_t fl = p[15];
            flags = static_cast<std::uint8_t>(fl & 0x0FU);
            if ((fl & 0x40U) != 0) {
                flags = static_cast<std::uint8_t>(flags | las::kFlagScanDirection);
            }
            if ((fl & 0x80U) != 0) {
                flags = static_cast<std::uint8_t>(flags | las::kFlagEdge);
            }
            attr.scanner_channel.push_back(static_cast<std::uint8_t>((fl >> 4U) & 0x03U));
            code = p[16];
            attr.user_data.push_back(p[17]);
            const std::int16_t angle = static_cast<std::int16_t>(las::get_u16(p + 18));
            attr.scan_angle.push_back(
                static_cast<float>(static_cast<double>(angle) * las::kExtendedScanAngleStep));
            attr.point_source_id.push_back(las::get_u16(p + 20));
        }
        attr.flags.push_back(flags);
        cloud.classes.push_back(class_from_code(code, version));

        if (layout.has_gps) {
            attr.gps_time.push_back(las::get_f64(p + layout.gps));
        }
        if (want_colour) {
            for (std::size_t c = 0; c < 3; ++c) {
                const std::uint16_t v = las::get_u16(p + layout.rgb + 2 * c);
                cloud.colours.push_back(colour_is_8bit ? static_cast<std::uint8_t>(v)
                                                       : static_cast<std::uint8_t>(v >> 8U));
            }
        }
        if (layout.has_nir) {
            attr.nir.push_back(las::get_u16(p + layout.nir));
        }
    }
}

LasReader::LasReader(const std::string& path) : impl_(std::make_unique<Impl>()) {
    impl_->path = path;
    impl_->parse_header();
}

LasReader::~LasReader() = default;

const LasMetadata& LasReader::metadata() const { return impl_->meta; }

std::uint64_t LasReader::remaining() const { return impl_->remaining; }

std::size_t LasReader::read_block(PointCloud& cloud, std::size_t max_points) {
    Impl& r = *impl_;
    std::size_t total = 0;
    if (cloud.points.empty() && r.remaining > 0) {
        // One reservation up front: the cloud is the only large allocation of a read.
        const std::size_t n = static_cast<std::size_t>(
            std::min<std::uint64_t>(r.remaining, static_cast<std::uint64_t>(max_points)));
        cloud.points.reserve(n);
        cloud.classes.reserve(n);
        if (r.layout.has_rgb) {
            cloud.colours.reserve(n * 3);
        }
    }
    while (total < max_points && r.remaining > 0) {
        const std::size_t step = static_cast<std::size_t>(std::min<std::uint64_t>(
            {r.remaining, static_cast<std::uint64_t>(max_points - total),
             static_cast<std::uint64_t>(kLasBlockPoints)}));
        r.block.resize(step * r.record_length);
        if (r.laz) {
            for (std::size_t i = 0; i < step; ++i) {
                r.laz->read_point(r.block.data() + i * r.record_length);
            }
        } else {
            r.file.read(reinterpret_cast<char*>(r.block.data()),
                        static_cast<std::streamsize>(r.block.size()));
            if (static_cast<std::size_t>(r.file.gcount()) != r.block.size()) {
                throw ValueError("LAS: '" + r.path + "' ends before point " +
                                 std::to_string(r.consumed) + " of " +
                                 std::to_string(r.meta.point_count));
            }
        }
        r.decode(r.block.data(), step, cloud);
        r.remaining -= step;
        r.consumed += step;
        total += step;
    }
    return total;
}

PointCloud read_las(const std::string& path, LasMetadata* metadata) {
    LasReader reader(path);
    PointCloud cloud;
    while (reader.read_block(cloud, kLasBlockPoints) > 0) {
    }
    if (metadata != nullptr) {
        *metadata = reader.metadata();
    }
    return cloud;
}

}  // namespace alphashape
