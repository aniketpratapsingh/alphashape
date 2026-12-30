#include "common/algorithm/io/las_writer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/io/las_crs.hpp"
#include "common/algorithm/io/las_format.hpp"
#include "common/algorithm/io/laz_codec.hpp"
#include "model/cloud/point_attributes.hpp"

namespace alphashape {
namespace {

constexpr double kInt32Limit = 2147483647.0;

bool is_geographic(const LasCrs& system) {
    return system.is_set() && (system.kind() == crs::CrsKind::Geographic2D ||
                               system.kind() == crs::CrsKind::Geographic3D);
}

/// Day of the year and year of the current UTC date, computed without gmtime so the call
/// is thread-safe and needs no platform variant.
void creation_date(std::uint16_t& day_of_year, std::uint16_t& year) {
    std::int64_t days = static_cast<std::int64_t>(std::time(nullptr)) / 86400;
    std::int64_t y = 1970;
    for (;;) {
        const bool leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
        const std::int64_t length = leap ? 366 : 365;
        if (days < length) {
            break;
        }
        days -= length;
        ++y;
    }
    day_of_year = static_cast<std::uint16_t>(days + 1);
    year = static_cast<std::uint16_t>(y);
}

void put_text(unsigned char* dst, std::size_t capacity, const std::string& text) {
    for (std::size_t i = 0; i < capacity && i < text.size(); ++i) {
        dst[i] = static_cast<unsigned char>(text[i]);
    }
}

std::int32_t quantise(double value, double offset, double scale) {
    const double q = std::round((value - offset) / scale);
    if (!(q >= -kInt32Limit - 1.0 && q <= kInt32Limit)) {
        throw ValueError("LAS: a coordinate does not fit the 32-bit lattice (scale " +
                         std::to_string(scale) + "); use a larger scale");
    }
    return static_cast<std::int32_t>(q);
}

std::uint8_t clamp_u8(std::uint8_t value, std::uint8_t limit) { return std::min(value, limit); }

}  // namespace

LasWriteOptions resolve_las_options(const PointCloud& cloud, const LasWriteOptions& options) {
    alphashape::cloud::validate_attributes(cloud);
    LasWriteOptions out = options;
    const std::size_t n = cloud.points.size();
    const bool has_colours = options.save_colours && n > 0 && cloud.colours.size() == 3 * n;
    const bool has_classes = options.save_classes && n > 0 && cloud.classes.size() == n;

    int minor = options.version_minor;
    if (minor == 0) {
        minor = (has_classes && !has_colours) ? 4 : 2;
    }
    if (minor < 2 || minor > 4) {
        throw ValueError("LAS: writing supports versions 1.2, 1.3 and 1.4");
    }
    int format = options.point_format;
    if (format < 0) {
        if (minor == 4) {
            format = has_colours ? 7 : 6;
        } else {
            format = has_colours ? 3 : 1;
        }
    }
    if (!las::valid_point_format(format)) {
        throw ValueError("LAS: point format must be within 0..10");
    }
    if (las::is_extended_format(format) && minor < 4) {
        throw ValueError("LAS: point formats 6..10 need LAS 1.4");
    }
    if ((format == 4 || format == 5) && minor < 3) {
        throw ValueError("LAS: point formats 4 and 5 need LAS 1.3 or later");
    }
    out.version_minor = minor;
    out.point_format = format;

    double lo[3] = {0.0, 0.0, 0.0};
    double hi[3] = {0.0, 0.0, 0.0};
    if (n > 0) {
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::numeric_limits<double>::infinity();
            hi[a] = -std::numeric_limits<double>::infinity();
        }
        for (const Eigen::Vector3d& p : cloud.points) {
            for (int a = 0; a < 3; ++a) {
                const double v = p[a];
                if (!std::isfinite(v)) {
                    throw ValueError("LAS: the cloud has a non-finite coordinate");
                }
                lo[a] = std::min(lo[a], v);
                hi[a] = std::max(hi[a], v);
            }
        }
    }
    const bool geographic = is_geographic(options.crs);
    for (int a = 0; a < 3; ++a) {
        const bool scale_given = options.scale[a] > 0.0;
        double scale = scale_given ? options.scale[a] : ((geographic && a < 2) ? 1e-7 : 1e-3);
        const double offset = options.offset_given ? options.offset[a] : std::floor(lo[a]);
        if (!scale_given) {
            while (scale < 1e12 && ((hi[a] - offset) / scale > 2.0e9 ||
                                    (lo[a] - offset) / scale < -2.0e9)) {
                scale *= 10.0;
            }
        }
        out.scale[a] = scale;
        out.offset[a] = offset;
    }
    out.offset_given = true;
    return out;
}

struct LasWriter::Impl {
    std::string path;
    LasWriteOptions options;
    LasMetadata meta;
    std::size_t record_length = 0;
    bool extended = false;
    las::RecordLayout layout;
    std::vector<LasVlr> vlrs;
    std::size_t vlr_bytes = 0;
    bool wkt = false;

    std::ofstream file;
    std::unique_ptr<LazEncoder> laz;
    bool finished = false;

    std::uint64_t count = 0;
    std::uint64_t by_return[15] = {};
    double lo[3] = {0.0, 0.0, 0.0};
    double hi[3] = {0.0, 0.0, 0.0};

    std::vector<unsigned char> block;

    std::size_t header_size() const { return las::header_size_for_minor(meta.version_minor); }
    void write_header();
    void encode(const PointCloud& cloud, std::size_t i, unsigned char* p);
    void flush(std::size_t records);
};

void LasWriter::Impl::write_header() {
    const std::size_t size = header_size();
    std::vector<unsigned char> h(size, 0);
    h[0] = 'L';
    h[1] = 'A';
    h[2] = 'S';
    h[3] = 'F';
    std::uint16_t encoding = 0;
    if (meta.version_minor == 4 && wkt) {
        encoding = static_cast<std::uint16_t>(encoding | 0x10U);
    }
    las::put_u16(h.data() + 6, encoding);
    h[24] = 1;
    h[25] = static_cast<unsigned char>(meta.version_minor);
    put_text(h.data() + 26, 31, "alphashape");
    put_text(h.data() + 58, 31, "alphashape");
    std::uint16_t day = 1;
    std::uint16_t year = 2000;
    creation_date(day, year);
    las::put_u16(h.data() + 90, day);
    las::put_u16(h.data() + 92, year);
    las::put_u16(h.data() + 94, static_cast<std::uint16_t>(size));
    las::put_u32(h.data() + 96, static_cast<std::uint32_t>(size + vlr_bytes));
    las::put_u32(h.data() + 100, static_cast<std::uint32_t>(vlrs.size()));
    h[104] = meta.point_format;
    las::put_u16(h.data() + 105, static_cast<std::uint16_t>(record_length));

    // The 32-bit count and per-return fields of formats 6..10 must read zero.
    const bool legacy_fields = !extended;
    if (legacy_fields && count <= std::numeric_limits<std::uint32_t>::max()) {
        las::put_u32(h.data() + 107, static_cast<std::uint32_t>(count));
        for (std::size_t r = 0; r < 5; ++r) {
            las::put_u32(h.data() + 111 + 4 * r,
                         static_cast<std::uint32_t>(std::min<std::uint64_t>(
                             by_return[r], std::numeric_limits<std::uint32_t>::max())));
        }
    }
    for (int a = 0; a < 3; ++a) {
        las::put_f64(h.data() + 131 + 8 * a, meta.scale[a]);
        las::put_f64(h.data() + 155 + 8 * a, meta.offset[a]);
        const double mn = count > 0 ? lo[a] : 0.0;
        const double mx = count > 0 ? hi[a] : 0.0;
        las::put_f64(h.data() + 179 + 16 * a, mx);
        las::put_f64(h.data() + 187 + 16 * a, mn);
    }
    if (meta.version_minor >= 4) {
        las::put_u64(h.data() + 247, count);
        for (std::size_t r = 0; r < 15; ++r) {
            las::put_u64(h.data() + 255 + 8 * r, by_return[r]);
        }
    }
    file.seekp(0);
    file.write(reinterpret_cast<const char*>(h.data()), static_cast<std::streamsize>(h.size()));
}

void LasWriter::Impl::encode(const PointCloud& cloud, std::size_t i, unsigned char* p) {
    std::fill(p, p + record_length, static_cast<unsigned char>(0));
    const Eigen::Vector3d& pt = cloud.points[i];
    std::int32_t q[3];
    for (int a = 0; a < 3; ++a) {
        q[a] = quantise(pt[a], meta.offset[a], meta.scale[a]);
        las::put_u32(p + 4 * a, static_cast<std::uint32_t>(q[a]));
        const double stored = static_cast<double>(q[a]) * meta.scale[a] + meta.offset[a];
        if (count == 0) {
            lo[a] = stored;
            hi[a] = stored;
        } else {
            lo[a] = std::min(lo[a], stored);
            hi[a] = std::max(hi[a], stored);
        }
    }

    const LasAttributes& attr = cloud.las_attributes;
    if (!attr.intensity.empty()) {
        las::put_u16(p + 12, attr.intensity[i]);
    }
    std::uint8_t ret = attr.return_number.empty() ? std::uint8_t{1} : attr.return_number[i];
    std::uint8_t nret = attr.number_of_returns.empty() ? std::uint8_t{1} : attr.number_of_returns[i];
    const std::uint8_t flags = attr.flags.empty() ? std::uint8_t{0} : attr.flags[i];
    const bool scan_dir = (flags & las::kFlagScanDirection) != 0;
    const bool edge = (flags & las::kFlagEdge) != 0;

    std::uint8_t code = 0;
    if (options.save_classes && !cloud.classes.empty()) {
        const std::uint8_t c = cloud.classes[i];
        const PointClass pc =
            c < kPointClassCount ? static_cast<PointClass>(c) : PointClass::Unclassified;
        code = to_las_class(pc, extended ? LasVersion::V1_4 : LasVersion::V1_2);
    }

    float angle = attr.scan_angle.empty() ? 0.0F : attr.scan_angle[i];
    if (!std::isfinite(angle)) {
        angle = 0.0F;
    }

    if (!extended) {
        ret = clamp_u8(ret, 7);
        nret = clamp_u8(nret, 7);
        std::uint8_t bits = static_cast<std::uint8_t>(ret | (nret << 3U));
        if (scan_dir) {
            bits = static_cast<std::uint8_t>(bits | 0x40U);
        }
        if (edge) {
            bits = static_cast<std::uint8_t>(bits | 0x80U);
        }
        p[14] = bits;
        std::uint8_t cls = static_cast<std::uint8_t>(code & 0x1FU);
        if ((flags & las::kFlagSynthetic) != 0) {
            cls = static_cast<std::uint8_t>(cls | 0x20U);
        }
        if ((flags & las::kFlagKeyPoint) != 0) {
            cls = static_cast<std::uint8_t>(cls | 0x40U);
        }
        if ((flags & las::kFlagWithheld) != 0) {
            cls = static_cast<std::uint8_t>(cls | 0x80U);
        }
        p[15] = cls;
        const long rounded = std::lround(static_cast<double>(angle));
        p[16] = static_cast<unsigned char>(
            static_cast<std::int8_t>(std::max(-128L, std::min(127L, rounded))));
        if (!attr.user_data.empty()) {
            p[17] = attr.user_data[i];
        }
        if (!attr.point_source_id.empty()) {
            las::put_u16(p + 18, attr.point_source_id[i]);
        }
    } else {
        ret = clamp_u8(ret, 15);
        nret = clamp_u8(nret, 15);
        p[14] = static_cast<std::uint8_t>(ret | (nret << 4U));
        std::uint8_t fl = static_cast<std::uint8_t>(flags & 0x0FU);
        if (!attr.scanner_channel.empty()) {
            fl = static_cast<std::uint8_t>(fl | ((attr.scanner_channel[i] & 0x03U) << 4U));
        }
        if (scan_dir) {
            fl = static_cast<std::uint8_t>(fl | 0x40U);
        }
        if (edge) {
            fl = static_cast<std::uint8_t>(fl | 0x80U);
        }
        p[15] = fl;
        p[16] = code;
        if (!attr.user_data.empty()) {
            p[17] = attr.user_data[i];
        }
        const long long counts = std::llround(static_cast<double>(angle) / las::kExtendedScanAngleStep);
        const long long limited = std::max(-32768LL, std::min(32767LL, counts));
        las::put_u16(p + 18, static_cast<std::uint16_t>(static_cast<std::int16_t>(limited)));
        if (!attr.point_source_id.empty()) {
            las::put_u16(p + 20, attr.point_source_id[i]);
        }
    }

    if (layout.has_gps && !attr.gps_time.empty()) {
        las::put_f64(p + layout.gps, attr.gps_time[i]);
    }
    if (layout.has_rgb && options.save_colours && !cloud.colours.empty()) {
        for (std::size_t c = 0; c < 3; ++c) {
            las::put_u16(p + layout.rgb + 2 * c,
                         static_cast<std::uint16_t>(cloud.colours[3 * i + c] * 257U));
        }
    }
    if (layout.has_nir && !attr.nir.empty()) {
        las::put_u16(p + layout.nir, attr.nir[i]);
    }

    if (ret >= 1) {
        const std::size_t slot = std::min<std::size_t>(ret, 15) - 1;
        ++by_return[slot];
    }
    ++count;
}

void LasWriter::Impl::flush(std::size_t records) {
    if (records == 0) {
        return;
    }
    if (laz) {
        for (std::size_t i = 0; i < records; ++i) {
            laz->write_point(block.data() + i * record_length);
        }
    } else {
        file.write(reinterpret_cast<const char*>(block.data()),
                   static_cast<std::streamsize>(records * record_length));
        if (!file) {
            throw Error("LAS: write to '" + path + "' failed (disk full?)");
        }
    }
}

LasWriter::LasWriter(const std::string& path, const LasWriteOptions& options)
    : impl_(std::make_unique<Impl>()) {
    Impl& w = *impl_;
    w.path = path;
    w.options = options;
    if (options.version_minor < 2 || options.version_minor > 4 ||
        !las::valid_point_format(options.point_format)) {
        throw ValueError("LasWriter: options are not resolved (call resolve_las_options)");
    }
    w.meta.version_minor = options.version_minor;
    w.meta.point_format = static_cast<std::uint8_t>(options.point_format);
    w.meta.compressed = options.compress;
    w.meta.crs = options.crs;
    w.meta.heights = options.heights;
    for (int a = 0; a < 3; ++a) {
        w.meta.scale[a] = options.scale[a];
        w.meta.offset[a] = options.offset[a];
    }
    w.extended = las::is_extended_format(options.point_format);
    w.layout = las::record_layout(options.point_format);
    w.record_length = las::base_record_length(options.point_format);

    const bool allow_geotiff = !(options.version_minor == 4 && w.extended);
    w.vlrs = crs_to_vlrs(options.crs, allow_geotiff, options.heights);
    w.wkt = vlrs_contain_wkt(w.vlrs);
    for (const LasVlr& vlr : w.vlrs) {
        w.vlr_bytes += kLasVlrHeaderSize + vlr.data.size();
    }

    if (options.compress) {
        require_laz("writing " + path);
        w.laz = std::make_unique<LazEncoder>(path, options.version_minor, options.point_format,
                                             w.meta.scale, w.meta.offset);
    } else {
        w.file.open(path, std::ios::binary | std::ios::trunc);
        if (!w.file) {
            throw Error("cannot open '" + path + "' for writing");
        }
        w.write_header();
        for (const LasVlr& vlr : w.vlrs) {
            const std::vector<unsigned char> bytes = serialise_vlr(vlr);
            w.file.write(reinterpret_cast<const char*>(bytes.data()),
                         static_cast<std::streamsize>(bytes.size()));
        }
    }
}

LasWriter::~LasWriter() = default;

void LasWriter::write_block(const PointCloud& cloud, std::size_t begin, std::size_t end) {
    Impl& w = *impl_;
    if (w.finished) {
        throw Error("LasWriter: write after finish");
    }
    end = std::min(end, cloud.points.size());
    while (begin < end) {
        const std::size_t step = std::min(end - begin, kLasBlockPoints);
        w.block.assign(step * w.record_length, 0);
        for (std::size_t i = 0; i < step; ++i) {
            w.encode(cloud, begin + i, w.block.data() + i * w.record_length);
        }
        w.flush(step);
        begin += step;
    }
}

void LasWriter::finish() {
    Impl& w = *impl_;
    if (w.finished) {
        return;
    }
    w.finished = true;
    w.meta.point_count = w.count;
    for (int a = 0; a < 3; ++a) {
        w.meta.min[a] = w.lo[a];
        w.meta.max[a] = w.hi[a];
    }
    if (w.laz) {
        w.laz->close();
        w.laz.reset();
        std::vector<unsigned char> bytes;
        for (const LasVlr& vlr : w.vlrs) {
            const std::vector<unsigned char> one = serialise_vlr(vlr);
            bytes.insert(bytes.end(), one.begin(), one.end());
        }
        laz_add_vlrs(w.path, w.path + ".part", bytes, static_cast<std::uint32_t>(w.vlrs.size()));
        return;
    }
    w.write_header();
    w.file.flush();
    if (!w.file) {
        throw Error("LAS: finishing '" + w.path + "' failed");
    }
    w.file.close();
}

const LasMetadata& LasWriter::metadata() const { return impl_->meta; }

void write_las(const std::string& path, const PointCloud& cloud, const LasWriteOptions& options) {
    const LasWriteOptions resolved = resolve_las_options(cloud, options);
    LasWriter writer(path, resolved);
    writer.write_block(cloud, 0, cloud.points.size());
    writer.finish();
}

}  // namespace alphashape
