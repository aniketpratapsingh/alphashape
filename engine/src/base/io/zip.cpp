#include "base/io/zip.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>

#include <zlib.h>

#include "base/platform/env.hpp"
#include "base/utils/error.hpp"

// Layout follows the PKWARE APPNOTE: per entry a local file header + data,
// then a central directory, then the end-of-central-directory record. Method 8
// is raw deflate (zlib with negative window bits). Integers are little-endian.
//
// Zip64 (APPNOTE 4.5.3, sections 4.3.14-4.3.16) is used only where a value does
// not fit its classic field: a size or offset of 0xFFFFFFFF or more, or an entry
// count of 0xFFFF or more. The overflowing 32/16-bit field then holds the
// sentinel and the real value moves into a Zip64 extended-information extra
// field (header ID 0x0001) or the Zip64 end-of-central-directory records. An
// archive that fits the classic fields is written exactly as before.

namespace alphashape {

namespace {

constexpr std::uint32_t kLocalHeaderSig = 0x04034b50;
constexpr std::uint32_t kCentralHeaderSig = 0x02014b50;
constexpr std::uint32_t kEndOfCentralSig = 0x06054b50;
constexpr std::uint32_t kZip64EndOfCentralSig = 0x06064b50;
constexpr std::uint32_t kZip64LocatorSig = 0x07064b50;
constexpr std::uint16_t kZip64ExtraId = 0x0001;
constexpr std::uint16_t kVersion = 20;       // 2.0: deflate
constexpr std::uint16_t kVersionZip64 = 45;  // 4.5: Zip64
constexpr std::uint16_t kMethodStore = 0;
constexpr std::uint16_t kMethodDeflate = 8;
constexpr std::uint16_t kDosDate = 0x21;     // 1980-01-01: fixed, so output is reproducible
constexpr std::uint32_t kMax32 = 0xFFFFFFFFU;  // sentinel: value lives in Zip64 extra
constexpr std::uint16_t kMax16 = 0xFFFFU;      // sentinel: value lives in Zip64 EOCD

void put16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
}

void put32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (unsigned shift = 0; shift < 32; shift += 8) {
        out.push_back(static_cast<std::uint8_t>((v >> shift) & 0xFFU));
    }
}

void put64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (unsigned shift = 0; shift < 64; shift += 8) {
        out.push_back(static_cast<std::uint8_t>((v >> shift) & 0xFFU));
    }
}

class Reader {
public:
    explicit Reader(const std::vector<std::uint8_t>& bytes) : bytes_(bytes) {}

    void seek(std::size_t pos) {
        if (pos > bytes_.size()) {
            throw ProjectIOError("zip: offset out of range");
        }
        pos_ = pos;
    }
    std::size_t pos() const { return pos_; }

    std::uint16_t u16() {
        need(2);
        const auto v = static_cast<std::uint16_t>(bytes_[pos_] | (bytes_[pos_ + 1] << 8U));
        pos_ += 2;
        return v;
    }
    std::uint32_t u32() {
        need(4);
        std::uint32_t v = 0;
        for (unsigned i = 0; i < 4; ++i) {
            v |= static_cast<std::uint32_t>(bytes_[pos_ + i]) << (8U * i);
        }
        pos_ += 4;
        return v;
    }
    std::uint64_t u64() {
        need(8);
        std::uint64_t v = 0;
        for (unsigned i = 0; i < 8; ++i) {
            v |= static_cast<std::uint64_t>(bytes_[pos_ + i]) << (8U * i);
        }
        pos_ += 8;
        return v;
    }
    std::string str(std::size_t n) {
        need(n);
        std::string s(reinterpret_cast<const char*>(bytes_.data() + pos_), n);
        pos_ += n;
        return s;
    }
    const std::uint8_t* take(std::size_t n) {
        need(n);
        const std::uint8_t* p = bytes_.data() + pos_;
        pos_ += n;
        return p;
    }
    void skip(std::size_t n) {
        need(n);
        pos_ += n;
    }

private:
    void need(std::size_t n) const {
        if (n > bytes_.size() - pos_) {
            throw ProjectIOError("zip: truncated archive");
        }
    }
    const std::vector<std::uint8_t>& bytes_;
    std::size_t pos_ = 0;
};

// zlib's uInt is 32-bit (and uLong is 32-bit on Windows), so every call that
// takes a length is fed at most this many bytes at a time. 1 GiB is well below
// the 4 GiB a uInt can hold and keeps the arithmetic in 32 bits on every
// platform.
constexpr std::size_t kZlibChunk = std::size_t(1) << 30;

std::uint32_t crc_of(const std::uint8_t* data, std::size_t size) {
    uLong crc = crc32(0L, Z_NULL, 0);
    std::size_t pos = 0;
    while (pos < size) {
        const std::size_t n = std::min(kZlibChunk, size - pos);
        crc = crc32(crc, data + pos, static_cast<uInt>(n));
        pos += n;
    }
    return static_cast<std::uint32_t>(crc);
}

std::vector<std::uint8_t> deflate_raw(const std::vector<std::uint8_t>& in) {
    z_stream zs{};
    if (deflateInit2(&zs, Z_DEFAULT_COMPRESSION, Z_DEFLATED, -MAX_WBITS, 8,
                     Z_DEFAULT_STRATEGY) != Z_OK) {
        throw ProjectIOError("zip: deflateInit failed");
    }
    // An input that fits one chunk is compressed in a single Z_FINISH call, the
    // way it always was, so the bytes are unchanged. deflateBound takes a uLong
    // (32-bit on Windows) and a uInt (32-bit everywhere) bounds avail_in, so
    // only a larger input needs the chunked loop below.
    if (in.size() <= kZlibChunk) {
        std::vector<std::uint8_t> out(deflateBound(&zs, static_cast<uLong>(in.size())));
        zs.next_in = const_cast<Bytef*>(in.data());
        zs.avail_in = static_cast<uInt>(in.size());
        zs.next_out = out.data();
        zs.avail_out = static_cast<uInt>(out.size());
        const int rc = deflate(&zs, Z_FINISH);
        const std::size_t produced = zs.total_out;
        deflateEnd(&zs);
        if (rc != Z_STREAM_END) {
            throw ProjectIOError("zip: deflate failed");
        }
        out.resize(produced);
        return out;
    }

    // Larger than one chunk: feed the input a chunk at a time with Z_NO_FLUSH
    // and finish once it is all in. The output grows as it is produced, because
    // deflateBound cannot size a >4 GiB input on Windows. The reserve is capped
    // so a large, highly compressible entry does not reserve its full input size
    // up front; vector growth is amortised, so the cap only trades a few
    // reallocations for a smaller peak.
    std::vector<std::uint8_t> out;
    constexpr std::size_t kReserveCap = std::size_t(64) << 20;
    out.reserve(std::min(in.size(), kReserveCap) + 64);
    constexpr std::size_t kOutChunk = std::size_t(256) << 10;
    std::vector<std::uint8_t> buffer(kOutChunk);
    std::size_t in_pos = 0;
    int rc = Z_OK;
    while (rc != Z_STREAM_END) {
        if (zs.avail_in == 0 && in_pos < in.size()) {
            const std::size_t n = std::min(kZlibChunk, in.size() - in_pos);
            zs.next_in = const_cast<Bytef*>(in.data() + in_pos);
            zs.avail_in = static_cast<uInt>(n);
            in_pos += n;
        }
        zs.next_out = buffer.data();
        zs.avail_out = static_cast<uInt>(buffer.size());
        const int flush = (in_pos >= in.size() && zs.avail_in == 0) ? Z_FINISH : Z_NO_FLUSH;
        rc = deflate(&zs, flush);
        if (rc != Z_OK && rc != Z_STREAM_END) {
            deflateEnd(&zs);
            throw ProjectIOError("zip: deflate failed");
        }
        const std::size_t produced = buffer.size() - zs.avail_out;
        out.insert(out.end(), buffer.data(), buffer.data() + produced);
    }
    deflateEnd(&zs);
    return out;
}

std::vector<std::uint8_t> inflate_raw(const std::uint8_t* in, std::size_t in_size,
                                      std::size_t out_size) {
    std::vector<std::uint8_t> out(out_size);
    z_stream zs{};
    if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) {
        throw ProjectIOError("zip: inflateInit failed");
    }
    // A stream and its output that both fit one chunk are inflated in a single
    // Z_FINISH call, as before. Only a larger entry needs the chunked loop; a
    // zero-length output also takes it, because inflate with avail_out == 0
    // cannot report the end of the stream.
    if (out_size > 0 && in_size <= kZlibChunk && out_size <= kZlibChunk) {
        zs.next_in = const_cast<Bytef*>(in);
        zs.avail_in = static_cast<uInt>(in_size);
        zs.next_out = out.data();
        zs.avail_out = static_cast<uInt>(out_size);
        const int rc = inflate(&zs, Z_FINISH);
        const std::size_t produced = zs.total_out;
        inflateEnd(&zs);
        if (rc != Z_STREAM_END || produced != out_size) {
            throw ProjectIOError("zip: corrupt deflate stream");
        }
        return out;
    }

    std::size_t in_pos = 0;
    std::size_t produced = 0;
    std::uint8_t scratch = 0;  // one byte for a zero-length entry's stream
    int rc = Z_OK;
    while (rc != Z_STREAM_END) {
        if (zs.avail_in == 0 && in_pos < in_size) {
            const std::size_t n = std::min(kZlibChunk, in_size - in_pos);
            zs.next_in = const_cast<Bytef*>(in + in_pos);
            zs.avail_in = static_cast<uInt>(n);
            in_pos += n;
        }
        if (zs.avail_out == 0) {
            if (produced < out_size) {
                const std::size_t n = std::min(kZlibChunk, out_size - produced);
                zs.next_out = out.data() + produced;
                zs.avail_out = static_cast<uInt>(n);
            } else {
                // The declared size is exhausted; give zlib one scratch byte so
                // it can reach the end of the stream. A byte written there means
                // the declared size was too small.
                zs.next_out = &scratch;
                zs.avail_out = 1;
            }
        }
        const uInt before = zs.avail_out;
        rc = inflate(&zs, Z_NO_FLUSH);
        const std::size_t wrote = static_cast<std::size_t>(before - zs.avail_out);
        if (produced + wrote > out_size) {
            inflateEnd(&zs);
            throw ProjectIOError("zip: corrupt deflate stream");
        }
        produced += wrote;
        if (rc != Z_OK && rc != Z_STREAM_END) {
            inflateEnd(&zs);
            throw ProjectIOError("zip: corrupt deflate stream");
        }
    }
    inflateEnd(&zs);
    if (produced != out_size) {
        throw ProjectIOError("zip: corrupt deflate stream");
    }
    return out;
}

// Walk a central-directory extra-field block for the Zip64 extended-information
// field (ID 0x0001) and read the 64-bit values it carries. The field holds only
// the values whose classic slot was the 0xFFFFFFFF sentinel, in the fixed order
// uncompressed size, compressed size, local header offset, disk start. Each
// requested value is read in turn; a field too short for one is an error.
void parse_zip64_extra(const std::uint8_t* extra, std::size_t extra_len, bool want_size,
                       bool want_packed, bool want_offset, std::uint64_t& size,
                       std::uint64_t& packed, std::uint64_t& offset) {
    std::size_t pos = 0;
    while (pos + 4 <= extra_len) {
        const std::uint16_t id = static_cast<std::uint16_t>(extra[pos] | (extra[pos + 1] << 8U));
        const std::uint16_t len =
            static_cast<std::uint16_t>(extra[pos + 2] | (extra[pos + 3] << 8U));
        pos += 4;
        const std::size_t field_len = len;
        if (pos + field_len > extra_len) {
            throw ProjectIOError("zip: truncated extra field");
        }
        if (id == kZip64ExtraId) {
            std::size_t p = pos;
            const std::size_t end = pos + field_len;
            const auto read64 = [&]() -> std::uint64_t {
                if (p + 8 > end) {
                    throw ProjectIOError("zip: Zip64 extra field too short");
                }
                std::uint64_t v = 0;
                for (unsigned i = 0; i < 8; ++i) {
                    v |= static_cast<std::uint64_t>(extra[p + i]) << (8U * i);
                }
                p += 8;
                return v;
            };
            if (want_size) {
                size = read64();
            }
            if (want_packed) {
                packed = read64();
            }
            if (want_offset) {
                offset = read64();
            }
            return;
        }
        pos += field_len;
    }
    throw ProjectIOError("zip: Zip64 extra field missing");
}

}  // namespace

void ZipArchive::add(std::string name, const std::vector<std::uint8_t>& data) {
    for (auto& entry : entries_) {
        if (entry.name == name) {
            entry.data = data;
            return;
        }
    }
    entries_.push_back(ZipEntry{std::move(name), data});
}

void ZipArchive::add(std::string name, const std::string& text) {
    add(std::move(name), std::vector<std::uint8_t>(text.begin(), text.end()));
}

bool ZipArchive::contains(const std::string& name) const {
    for (const auto& entry : entries_) {
        if (entry.name == name) {
            return true;
        }
    }
    return false;
}

std::uint64_t ZipArchive::entry_size(const std::string& name) const {
    return static_cast<std::uint64_t>(get(name).size());
}

const std::vector<std::uint8_t>& ZipArchive::get(const std::string& name) const {
    for (const auto& entry : entries_) {
        if (entry.name == name) {
            return entry.data;
        }
    }
    throw ProjectIOError("zip: no entry named '" + name + "'");
}

std::string ZipArchive::get_text(const std::string& name) const {
    const auto& data = get(name);
    return std::string(data.begin(), data.end());
}

void ZipArchive::add_file(std::string name, const std::string& path,
                          bool /*store_only*/) {
    std::ifstream in(platform::path_from_utf8(path), std::ios::binary);
    if (!in) {
        throw ProjectIOError("zip: cannot open '" + path + "'");
    }
    std::vector<std::uint8_t> data((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
    if (!in.eof() && in.fail()) {
        throw ProjectIOError("zip: cannot read '" + path + "'");
    }
    add(std::move(name), data);
}

void ZipArchive::add_stream(
    std::string name,
    std::function<std::size_t(std::uint8_t*, std::size_t)> producer) {
    std::vector<std::uint8_t> data;
    std::vector<std::uint8_t> buffer(64U << 10);
    for (;;) {
        const std::size_t n = producer(buffer.data(), buffer.size());
        if (n == 0) {
            break;
        }
        if (n > buffer.size()) {
            throw ProjectIOError("zip: stream producer overran its buffer");
        }
        data.insert(data.end(), buffer.data(), buffer.data() + n);
    }
    add(std::move(name), data);
}

std::vector<std::uint8_t> ZipArchive::read(const std::string& name) const {
    return get(name);
}

std::string ZipArchive::read_text(const std::string& name) const {
    return get_text(name);
}

void ZipArchive::extract_to_file(const std::string& name,
                                 const std::string& path) const {
    const auto& data = get(name);
    std::ofstream out(platform::path_from_utf8(path), std::ios::binary | std::ios::trunc);
    if (!out) {
        throw ProjectIOError("zip: cannot write '" + path + "'");
    }
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size()));
    if (!out) {
        throw ProjectIOError("zip: short write to '" + path + "'");
    }
}

void ZipArchive::for_each_chunk(
    const std::string& name,
    const std::function<void(const std::uint8_t*, std::size_t)>& on_chunk) const {
    const auto& data = get(name);
    if (!data.empty()) {
        on_chunk(data.data(), data.size());
    }
}

std::vector<std::uint8_t> ZipArchive::serialise(const ZipWriteOptions& options) const {
    std::vector<std::uint8_t> out;
    std::vector<std::uint8_t> central;

    for (const auto& entry : entries_) {
        const std::uint32_t crc = crc_of(entry.data.data(), entry.data.size());
        std::vector<std::uint8_t> packed = deflate_raw(entry.data);
        std::uint16_t method = kMethodDeflate;
        if (packed.size() >= entry.data.size()) {
            packed = entry.data;  // incompressible: store instead
            method = kMethodStore;
        }
        const std::uint64_t offset = out.size();
        if (entry.name.size() > std::numeric_limits<std::uint16_t>::max()) {
            throw ProjectIOError("zip: entry name longer than 65535 bytes");
        }
        const auto name_len = static_cast<std::uint16_t>(entry.name.size());

        // A value of 0xFFFFFFFF in a classic field is the Zip64 sentinel, so a
        // real value of exactly 0xFFFFFFFF must also move to the extra field.
        const bool size_zip64 = options.force_zip64 ||
                                packed.size() >= static_cast<std::size_t>(kMax32) ||
                                entry.data.size() >= static_cast<std::size_t>(kMax32);
        const bool offset_zip64 = options.force_zip64 ||
                                  offset >= static_cast<std::uint64_t>(kMax32);
        const bool entry_zip64 = size_zip64 || offset_zip64;
        const auto version = static_cast<std::uint16_t>(entry_zip64 ? kVersionZip64 : kVersion);

        // Local header. When either size overflows, both classic size fields
        // become the sentinel and the Zip64 extra carries both sizes, in the
        // APPNOTE's fixed order (uncompressed, then compressed).
        std::vector<std::uint8_t> local_extra;
        if (size_zip64) {
            put16(local_extra, kZip64ExtraId);
            put16(local_extra, 16U);  // two 8-byte sizes
            put64(local_extra, entry.data.size());
            put64(local_extra, packed.size());
        }

        put32(out, kLocalHeaderSig);
        put16(out, version);
        put16(out, 0);  // flags
        put16(out, method);
        put16(out, 0);  // time
        put16(out, kDosDate);
        put32(out, crc);
        put32(out, size_zip64 ? kMax32 : static_cast<std::uint32_t>(packed.size()));
        put32(out, size_zip64 ? kMax32 : static_cast<std::uint32_t>(entry.data.size()));
        put16(out, name_len);
        put16(out, static_cast<std::uint16_t>(local_extra.size()));
        out.insert(out.end(), entry.name.begin(), entry.name.end());
        out.insert(out.end(), local_extra.begin(), local_extra.end());
        out.insert(out.end(), packed.begin(), packed.end());

        // Central directory. The Zip64 extra carries only the fields whose
        // classic slot is the sentinel, in the fixed order: uncompressed size,
        // compressed size, local header offset.
        std::vector<std::uint8_t> central_extra;
        if (entry_zip64) {
            std::vector<std::uint8_t> values;
            if (size_zip64) {
                put64(values, entry.data.size());
                put64(values, packed.size());
            }
            if (offset_zip64) {
                put64(values, offset);
            }
            put16(central_extra, kZip64ExtraId);
            put16(central_extra, static_cast<std::uint16_t>(values.size()));
            central_extra.insert(central_extra.end(), values.begin(), values.end());
        }

        put32(central, kCentralHeaderSig);
        put16(central, version);  // made by
        put16(central, version);  // needed
        put16(central, 0);
        put16(central, method);
        put16(central, 0);
        put16(central, kDosDate);
        put32(central, crc);
        put32(central, size_zip64 ? kMax32 : static_cast<std::uint32_t>(packed.size()));
        put32(central, size_zip64 ? kMax32 : static_cast<std::uint32_t>(entry.data.size()));
        put16(central, name_len);
        put16(central, static_cast<std::uint16_t>(central_extra.size()));
        put16(central, 0);  // comment
        put16(central, 0);  // disk
        put16(central, 0);  // internal attrs
        put32(central, 0);  // external attrs
        put32(central, offset_zip64 ? kMax32 : static_cast<std::uint32_t>(offset));
        central.insert(central.end(), entry.name.begin(), entry.name.end());
        central.insert(central.end(), central_extra.begin(), central_extra.end());
    }

    const std::uint64_t central_offset = out.size();
    out.insert(out.end(), central.begin(), central.end());
    const std::uint64_t count = entries_.size();
    const std::uint64_t central_size = central.size();

    // The Zip64 end records are needed when the entry count, the central
    // directory size or its offset does not fit the classic fields.
    const bool eocd_zip64 = options.force_zip64 ||
                            count >= static_cast<std::uint64_t>(kMax16) ||
                            central_size >= static_cast<std::uint64_t>(kMax32) ||
                            central_offset >= static_cast<std::uint64_t>(kMax32);
    if (eocd_zip64) {
        const std::uint64_t zip64_eocd_offset = out.size();
        put32(out, kZip64EndOfCentralSig);
        put64(out, 44U);  // size of the rest of this record (no extensible data)
        put16(out, kVersionZip64);  // version made by
        put16(out, kVersionZip64);  // version needed
        put32(out, 0);  // this disk
        put32(out, 0);  // disk with the central directory
        put64(out, count);  // entries on this disk
        put64(out, count);  // entries total
        put64(out, central_size);
        put64(out, central_offset);

        put32(out, kZip64LocatorSig);
        put32(out, 0);  // disk with the Zip64 end record
        put64(out, zip64_eocd_offset);
        put32(out, 1);  // total disks
    }

    // When the Zip64 end records are present the classic EOCD carries the
    // sentinels, so a reader is directed to them; otherwise it carries the real
    // values and the archive is exactly the classic layout.
    const auto eocd_count = static_cast<std::uint16_t>(eocd_zip64 ? kMax16 : count);
    const auto eocd_size = static_cast<std::uint32_t>(eocd_zip64 ? kMax32 : central_size);
    const auto eocd_offset = static_cast<std::uint32_t>(eocd_zip64 ? kMax32 : central_offset);
    put32(out, kEndOfCentralSig);
    put16(out, 0);
    put16(out, 0);
    put16(out, eocd_count);
    put16(out, eocd_count);
    put32(out, eocd_size);
    put32(out, eocd_offset);
    put16(out, 0);  // comment length
    return out;
}

ZipArchive ZipArchive::parse(const std::vector<std::uint8_t>& bytes) {
    // The end record sits in the last 22 + (up to 65535 comment) bytes.
    constexpr std::size_t kEocdSize = 22;
    if (bytes.size() < kEocdSize) {
        throw ProjectIOError("zip: file too small");
    }
    std::size_t eocd = std::string::npos;
    const std::size_t lowest = bytes.size() > kEocdSize + 65535 ? bytes.size() - kEocdSize - 65535 : 0;
    for (std::size_t i = bytes.size() - kEocdSize + 1; i-- > lowest;) {
        if (bytes[i] == 0x50 && bytes[i + 1] == 0x4b && bytes[i + 2] == 0x05 && bytes[i + 3] == 0x06) {
            eocd = i;
            break;
        }
    }
    if (eocd == std::string::npos) {
        throw ProjectIOError("zip: end of central directory not found");
    }

    Reader r(bytes);
    r.seek(eocd + 10);
    std::uint64_t count = r.u16();
    std::uint64_t central_size = r.u32();
    std::uint64_t central_offset = r.u32();

    // A classic field holding its sentinel means the real value is in the Zip64
    // end-of-central-directory record, which the locator (20 bytes before the
    // classic EOCD) points at.
    if (count == static_cast<std::uint64_t>(kMax16) ||
        central_size == static_cast<std::uint64_t>(kMax32) ||
        central_offset == static_cast<std::uint64_t>(kMax32)) {
        if (eocd < 20) {
            throw ProjectIOError("zip: Zip64 locator missing");
        }
        r.seek(eocd - 20);
        if (r.u32() != kZip64LocatorSig) {
            throw ProjectIOError("zip: Zip64 locator missing");
        }
        r.skip(4);  // disk with the Zip64 end record
        const std::uint64_t zip64_eocd = r.u64();
        r.skip(4);  // total disks
        r.seek(static_cast<std::size_t>(zip64_eocd));
        if (r.u32() != kZip64EndOfCentralSig) {
            throw ProjectIOError("zip: bad Zip64 end of central directory");
        }
        r.skip(20);  // record size (8), versions (4), disk numbers (8)
        r.skip(8);   // entries on this disk (same as total for a single-disk archive)
        count = r.u64();
        r.skip(8);   // central directory size (not needed to walk the entries)
        central_offset = r.u64();
    }

    ZipArchive archive;
    r.seek(static_cast<std::size_t>(central_offset));
    for (std::uint64_t i = 0; i < count; ++i) {
        if (r.u32() != kCentralHeaderSig) {
            throw ProjectIOError("zip: bad central directory header");
        }
        r.skip(6);
        const std::uint16_t method = r.u16();
        r.skip(4);
        const std::uint32_t crc = r.u32();
        const std::uint32_t packed_size32 = r.u32();
        const std::uint32_t size32 = r.u32();
        const std::uint16_t name_len = r.u16();
        const std::uint16_t extra_len = r.u16();
        const std::uint16_t comment_len = r.u16();
        r.skip(8);
        const std::uint32_t local_offset32 = r.u32();
        std::string name = r.str(name_len);
        const std::uint8_t* extra = r.take(extra_len);
        r.skip(comment_len);
        const std::size_t next_central = r.pos();

        // Resolve the 64-bit values from the Zip64 extra field for whichever
        // classic fields are sentinels, in the APPNOTE's fixed order.
        std::uint64_t packed_size = packed_size32;
        std::uint64_t size = size32;
        std::uint64_t local_offset = local_offset32;
        if (packed_size32 == kMax32 || size32 == kMax32 || local_offset32 == kMax32) {
            parse_zip64_extra(extra, extra_len, size32 == kMax32, packed_size32 == kMax32,
                              local_offset32 == kMax32, size, packed_size, local_offset);
        }

        r.seek(static_cast<std::size_t>(local_offset));
        if (r.u32() != kLocalHeaderSig) {
            throw ProjectIOError("zip: bad local header for '" + name + "'");
        }
        r.skip(22);
        const std::uint16_t local_name_len = r.u16();
        const std::uint16_t local_extra_len = r.u16();
        r.skip(static_cast<std::size_t>(local_name_len) + local_extra_len);
        const std::uint8_t* packed = r.take(static_cast<std::size_t>(packed_size));

        std::vector<std::uint8_t> data;
        if (method == kMethodStore) {
            if (packed_size != size) {
                throw ProjectIOError("zip: stored entry size mismatch");
            }
            data.assign(packed, packed + static_cast<std::size_t>(packed_size));
        } else if (method == kMethodDeflate) {
            // raw deflate cannot expand by more than 1032:1 (the DEFLATE spec's
            // maximum match length of 258 bytes coded in two bits, plus the
            // literals). A corrupt central directory that claims a multi-
            // gigabyte entry from a few packed bytes would otherwise make
            // inflate_raw size a buffer from it before noticing the stream is
            // short, i.e. an unbounded allocation from hostile input.
            constexpr std::uint64_t kMaxDeflateRatio = 1032;
            constexpr std::uint64_t kDeflateSlack = 64;
            if (size > packed_size * kMaxDeflateRatio + kDeflateSlack) {
                throw ProjectIOError("zip: declared size of '" + name +
                                     "' is impossible for its compressed length");
            }
            data = inflate_raw(packed, static_cast<std::size_t>(packed_size),
                               static_cast<std::size_t>(size));
        } else {
            throw ProjectIOError("zip: unsupported compression method " + std::to_string(method));
        }
        if (crc_of(data.data(), data.size()) != crc) {
            throw ProjectIOError("zip: CRC mismatch for '" + name + "'");
        }
        archive.entries_.push_back(ZipEntry{std::move(name), std::move(data)});
        r.seek(next_central);
    }
    return archive;
}

// ---------------------------------------------------------------------------
// Streaming writer.
//
// Every entry's local header is written with the Zip64 sentinels and a reserved
// 0x0001 extra field carrying both sizes, so a >4 GiB entry can be patched in
// place after it has been streamed. The data is written, then the header is
// seeked back to and patched with the real CRC and sizes. No data descriptor
// (bit 3) is used, so the existing reader needs no change.
// ---------------------------------------------------------------------------

namespace {

constexpr std::size_t kStreamChunk = std::size_t(8) << 20;   // 8 MiB
constexpr std::size_t kDeflateOutChunk = std::size_t(256) << 10;

std::uint16_t read16_at(const std::vector<std::uint8_t>& b, std::size_t at) {
    return static_cast<std::uint16_t>(static_cast<unsigned>(b[at]) |
                                      (static_cast<unsigned>(b[at + 1]) << 8U));
}

std::uint32_t read32_at(const std::vector<std::uint8_t>& b, std::size_t at) {
    std::uint32_t v = 0;
    for (unsigned i = 0; i < 4; ++i) {
        v |= static_cast<std::uint32_t>(b[at + i]) << (8U * i);
    }
    return v;
}

std::uint64_t read64_at(const std::vector<std::uint8_t>& b, std::size_t at) {
    std::uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) {
        v |= static_cast<std::uint64_t>(b[at + i]) << (8U * i);
    }
    return v;
}

/// Read exactly `n` bytes at `pos` from an open file.
std::vector<std::uint8_t> read_at(std::ifstream& file, std::uint64_t pos,
                                  std::size_t n) {
    file.clear();
    file.seekg(static_cast<std::streamoff>(pos));
    if (!file) {
        throw ProjectIOError("zip: seek failed");
    }
    std::vector<std::uint8_t> buf(n);
    if (n > 0) {
        file.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n));
        if (static_cast<std::size_t>(file.gcount()) != n) {
            throw ProjectIOError("zip: truncated archive");
        }
    }
    return buf;
}

}  // namespace

ZipStreamWriter::ZipStreamWriter(std::string path, ZipWriteOptions options)
    : path_(std::move(path)), options_(options) {
    file_.open(platform::path_from_utf8(path_),
               std::ios::binary | std::ios::out | std::ios::trunc);
    if (!file_) {
        throw ProjectIOError("zip: cannot write '" + path_ + "'");
    }
}

ZipStreamWriter::~ZipStreamWriter() {
    if (!finished_) {
        try {
            finish();
        } catch (...) {
            // A destructor must not throw; the caller that wanted the archive
            // calls finish() itself and sees the error.
        }
    }
}

void ZipStreamWriter::write_bytes(const void* data, std::size_t size) {
    if (size == 0) {
        return;
    }
    file_.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    if (!file_) {
        throw ProjectIOError("zip: short write to '" + path_ + "'");
    }
    pos_ += size;
}

void ZipStreamWriter::write_u16(std::uint16_t v) {
    std::uint8_t b[2] = {static_cast<std::uint8_t>(v & 0xFFU),
                         static_cast<std::uint8_t>((v >> 8U) & 0xFFU)};
    write_bytes(b, 2);
}

void ZipStreamWriter::write_u32(std::uint32_t v) {
    std::uint8_t b[4];
    for (unsigned i = 0; i < 4; ++i) {
        b[i] = static_cast<std::uint8_t>((v >> (8U * i)) & 0xFFU);
    }
    write_bytes(b, 4);
}

void ZipStreamWriter::write_u64(std::uint64_t v) {
    std::uint8_t b[8];
    for (unsigned i = 0; i < 8; ++i) {
        b[i] = static_cast<std::uint8_t>((v >> (8U * i)) & 0xFFU);
    }
    write_bytes(b, 8);
}

void ZipStreamWriter::patch_u32(std::uint64_t at, std::uint32_t v) {
    file_.clear();
    file_.seekp(static_cast<std::streamoff>(at));
    if (!file_) {
        throw ProjectIOError("zip: seek failed");
    }
    std::uint8_t b[4];
    for (unsigned i = 0; i < 4; ++i) {
        b[i] = static_cast<std::uint8_t>((v >> (8U * i)) & 0xFFU);
    }
    file_.write(reinterpret_cast<const char*>(b), 4);
    if (!file_) {
        throw ProjectIOError("zip: short write to '" + path_ + "'");
    }
    file_.seekp(static_cast<std::streamoff>(pos_));
    if (!file_) {
        throw ProjectIOError("zip: seek failed");
    }
}

void ZipStreamWriter::patch_u64(std::uint64_t at, std::uint64_t v) {
    file_.clear();
    file_.seekp(static_cast<std::streamoff>(at));
    if (!file_) {
        throw ProjectIOError("zip: seek failed");
    }
    std::uint8_t b[8];
    for (unsigned i = 0; i < 8; ++i) {
        b[i] = static_cast<std::uint8_t>((v >> (8U * i)) & 0xFFU);
    }
    file_.write(reinterpret_cast<const char*>(b), 8);
    if (!file_) {
        throw ProjectIOError("zip: short write to '" + path_ + "'");
    }
    file_.seekp(static_cast<std::streamoff>(pos_));
    if (!file_) {
        throw ProjectIOError("zip: seek failed");
    }
}

ZipStreamWriter::OpenEntry ZipStreamWriter::begin_entry(const std::string& name,
                                                        std::uint16_t method) {
    if (name.size() > std::numeric_limits<std::uint16_t>::max()) {
        throw ProjectIOError("zip: entry name longer than 65535 bytes");
    }
    OpenEntry e;
    e.name = name;
    e.method = method;
    e.offset = pos_;
    const auto name_len = static_cast<std::uint16_t>(name.size());

    write_u32(kLocalHeaderSig);
    write_u16(kVersionZip64);  // version needed: Zip64
    write_u16(0);              // flags: no data descriptor
    write_u16(method);
    write_u16(0);              // time
    write_u16(kDosDate);
    e.crc_pos = pos_;
    write_u32(0);              // CRC, patched later
    write_u32(kMax32);         // compressed size sentinel
    write_u32(kMax32);         // uncompressed size sentinel
    write_u16(name_len);
    write_u16(20);             // extra: id(2) + len(2) + usize(8) + csize(8)
    write_bytes(name.data(), name.size());
    write_u16(kZip64ExtraId);
    write_u16(16);
    e.usize_pos = pos_;
    write_u64(0);
    e.csize_pos = pos_;
    write_u64(0);
    return e;
}

void ZipStreamWriter::end_entry(OpenEntry& e) {
    patch_u32(e.crc_pos, e.crc);
    patch_u64(e.usize_pos, e.uncompressed);
    patch_u64(e.csize_pos, e.compressed);

    Entry entry;
    entry.name = e.name;
    entry.method = e.method;
    entry.crc = e.crc;
    entry.compressed = e.compressed;
    entry.uncompressed = e.uncompressed;
    entry.offset = e.offset;
    // The local header always carries the Zip64 extra, so the central directory
    // does too: the two agree and any reader resolves the sizes the same way.
    entry.size_zip64 = true;
    entry.offset_zip64 = options_.force_zip64 ||
                         e.offset >= static_cast<std::uint64_t>(kMax32);
    entries_.push_back(std::move(entry));
}

void ZipStreamWriter::stream_store(
    const std::function<std::size_t(std::uint8_t*, std::size_t)>& producer,
    OpenEntry& e) {
    std::vector<std::uint8_t> buffer(kStreamChunk);
    peak_buffer_ = std::max<std::uint64_t>(peak_buffer_, buffer.size());
    uLong crc = crc32(0L, Z_NULL, 0);
    for (;;) {
        const std::size_t n = producer(buffer.data(), buffer.size());
        if (n == 0) {
            break;
        }
        if (n > buffer.size()) {
            throw ProjectIOError("zip: stream producer overran its buffer");
        }
        crc = crc32(crc, buffer.data(), static_cast<uInt>(n));
        write_bytes(buffer.data(), n);
        e.uncompressed += n;
        e.compressed += n;
    }
    e.crc = static_cast<std::uint32_t>(crc);
}

void ZipStreamWriter::stream_deflate(
    const std::function<std::size_t(std::uint8_t*, std::size_t)>& producer,
    OpenEntry& e) {
    z_stream zs{};
    if (deflateInit2(&zs, Z_DEFAULT_COMPRESSION, Z_DEFLATED, -MAX_WBITS, 8,
                     Z_DEFAULT_STRATEGY) != Z_OK) {
        throw ProjectIOError("zip: deflateInit failed");
    }
    std::vector<std::uint8_t> in(kStreamChunk);
    std::vector<std::uint8_t> out(kDeflateOutChunk);
    peak_buffer_ = std::max<std::uint64_t>(peak_buffer_, in.size() + out.size());
    uLong crc = crc32(0L, Z_NULL, 0);
    bool done = false;
    try {
        while (!done) {
            const std::size_t n = producer(in.data(), in.size());
            if (n > in.size()) {
                throw ProjectIOError("zip: stream producer overran its buffer");
            }
            crc = crc32(crc, in.data(), static_cast<uInt>(n));
            e.uncompressed += n;
            zs.next_in = in.data();
            zs.avail_in = static_cast<uInt>(n);
            const int flush = (n == 0) ? Z_FINISH : Z_NO_FLUSH;
            int rc = Z_OK;
            do {
                zs.next_out = out.data();
                zs.avail_out = static_cast<uInt>(out.size());
                rc = deflate(&zs, flush);
                if (rc != Z_OK && rc != Z_STREAM_END) {
                    throw ProjectIOError("zip: deflate failed");
                }
                const std::size_t produced = out.size() - zs.avail_out;
                if (produced > 0) {
                    write_bytes(out.data(), produced);
                    e.compressed += produced;
                }
            } while (zs.avail_out == 0 && rc != Z_STREAM_END);
            if (flush == Z_FINISH) {
                if (rc != Z_STREAM_END) {
                    throw ProjectIOError("zip: deflate failed");
                }
                done = true;
            }
        }
    } catch (...) {
        deflateEnd(&zs);
        throw;
    }
    deflateEnd(&zs);
    e.crc = static_cast<std::uint32_t>(crc);
}

void ZipStreamWriter::add_stream_impl(
    std::string name,
    std::function<std::size_t(std::uint8_t*, std::size_t)> producer,
    std::uint16_t method) {
    OpenEntry e = begin_entry(name, method);
    if (method == kMethodStore) {
        stream_store(producer, e);
    } else {
        stream_deflate(producer, e);
    }
    end_entry(e);
}

void ZipStreamWriter::add(std::string name, const std::vector<std::uint8_t>& data) {
    // Small entries: compress in memory, then choose store vs deflate exactly
    // as serialise() does, so the entry content is identical either way.
    std::vector<std::uint8_t> packed = deflate_raw(data);
    const bool store = packed.size() >= data.size();
    OpenEntry e = begin_entry(name, store ? kMethodStore : kMethodDeflate);
    if (store) {
        write_bytes(data.data(), data.size());
        e.compressed = data.size();
    } else {
        write_bytes(packed.data(), packed.size());
        e.compressed = packed.size();
    }
    e.crc = crc_of(data.data(), data.size());
    e.uncompressed = data.size();
    end_entry(e);
}

void ZipStreamWriter::add(std::string name, const std::string& text) {
    add(std::move(name), std::vector<std::uint8_t>(text.begin(), text.end()));
}

void ZipStreamWriter::add_file(std::string name, const std::string& path,
                               bool store_only) {
    std::ifstream in(platform::path_from_utf8(path), std::ios::binary);
    if (!in) {
        throw ProjectIOError("zip: cannot open '" + path + "'");
    }
    auto producer = [&in](std::uint8_t* buf, std::size_t cap) -> std::size_t {
        in.read(reinterpret_cast<char*>(buf), static_cast<std::streamsize>(cap));
        return static_cast<std::size_t>(in.gcount());
    };
    add_stream_impl(std::move(name), producer,
                    store_only ? kMethodStore : kMethodDeflate);
}

void ZipStreamWriter::add_stream(
    std::string name,
    std::function<std::size_t(std::uint8_t*, std::size_t)> producer) {
    add_stream_impl(std::move(name), std::move(producer), kMethodDeflate);
}

void ZipSink::add_copy(std::string name, const ZipSource& source,
                       const std::string& source_name) {
    add(std::move(name), source.read(source_name));
}

void ZipStreamWriter::add_copy(std::string name, const ZipSource& source,
                               const std::string& source_name) {
    const auto* reader = dynamic_cast<const ZipFileReader*>(&source);
    if (reader == nullptr) {
        ZipSink::add_copy(std::move(name), source, source_name);
        return;
    }
    const ZipFileReader::RawInfo info = reader->raw_info(source_name);
    if (info.method != kMethodStore && info.method != kMethodDeflate) {
        ZipSink::add_copy(std::move(name), source, source_name);
        return;
    }
    if (verifies_raw_copies()) {
        reader->verify(source_name);
    }
    OpenEntry e = begin_entry(name, info.method);
    reader->for_each_raw_chunk(source_name, [this](const std::uint8_t* data, std::size_t n) {
        write_bytes(data, n);
    });
    e.crc = info.crc;
    e.compressed = info.compressed;
    e.uncompressed = info.uncompressed;
    end_entry(e);
}

// A raw copy skips the decode and the re-deflate a normal save pays for, but it
// also skips the CRC-32 check every ordinary read performs. Verifying costs one
// inflate pass over the entry (to a null sink). ZipRawCopyVerifyCost in
// test_project_lazy_load.cpp times that pass against the work the copy saves on
// a large payload; the constant below records the outcome of that measurement.
// On a CI Linux x86-64 runner with a 96 MiB DEM-like payload (80 MiB deflated),
// verifying took 0.75-0.98 s against 10.1-11.9 s for inflate plus re-deflate
// alone (the raw read is 10 ms): 7-8% of the time the copy saves, before the
// payload's own decode and encode are counted. That is under the 10% bar, so
// every raw copy is verified.
namespace {
constexpr bool kVerifyRawCopies = true;
}  // namespace

bool ZipStreamWriter::verifies_raw_copies() { return kVerifyRawCopies; }

bool ZipStreamWriter::contains(const std::string& name) const {
    for (const auto& entry : entries_) {
        if (entry.name == name) {
            return true;
        }
    }
    return false;
}

void ZipStreamWriter::write_central_directory() {
    const std::uint64_t central_offset = pos_;
    for (const auto& entry : entries_) {
        const auto name_len = static_cast<std::uint16_t>(entry.name.size());

        std::vector<std::uint8_t> values;
        if (entry.size_zip64) {
            put64(values, entry.uncompressed);
            put64(values, entry.compressed);
        }
        if (entry.offset_zip64) {
            put64(values, entry.offset);
        }
        std::vector<std::uint8_t> extra;
        if (!values.empty()) {
            put16(extra, kZip64ExtraId);
            put16(extra, static_cast<std::uint16_t>(values.size()));
            extra.insert(extra.end(), values.begin(), values.end());
        }
        const auto version = static_cast<std::uint16_t>(
            (entry.size_zip64 || entry.offset_zip64) ? kVersionZip64 : kVersion);

        write_u32(kCentralHeaderSig);
        write_u16(version);  // made by
        write_u16(version);  // needed
        write_u16(0);
        write_u16(entry.method);
        write_u16(0);
        write_u16(kDosDate);
        write_u32(entry.crc);
        write_u32(entry.size_zip64 ? kMax32
                                   : static_cast<std::uint32_t>(entry.compressed));
        write_u32(entry.size_zip64 ? kMax32
                                   : static_cast<std::uint32_t>(entry.uncompressed));
        write_u16(name_len);
        write_u16(static_cast<std::uint16_t>(extra.size()));
        write_u16(0);  // comment
        write_u16(0);  // disk
        write_u16(0);  // internal attrs
        write_u32(0);  // external attrs
        write_u32(entry.offset_zip64 ? kMax32
                                     : static_cast<std::uint32_t>(entry.offset));
        write_bytes(entry.name.data(), entry.name.size());
        if (!extra.empty()) {
            write_bytes(extra.data(), extra.size());
        }
    }

    const std::uint64_t central_size = pos_ - central_offset;
    const std::uint64_t count = entries_.size();
    const bool eocd_zip64 = options_.force_zip64 ||
                            count >= static_cast<std::uint64_t>(kMax16) ||
                            central_size >= static_cast<std::uint64_t>(kMax32) ||
                            central_offset >= static_cast<std::uint64_t>(kMax32);
    if (eocd_zip64) {
        const std::uint64_t zip64_eocd_offset = pos_;
        write_u32(kZip64EndOfCentralSig);
        write_u64(44U);
        write_u16(kVersionZip64);
        write_u16(kVersionZip64);
        write_u32(0);
        write_u32(0);
        write_u64(count);
        write_u64(count);
        write_u64(central_size);
        write_u64(central_offset);

        write_u32(kZip64LocatorSig);
        write_u32(0);
        write_u64(zip64_eocd_offset);
        write_u32(1);
    }

    write_u32(kEndOfCentralSig);
    write_u16(0);
    write_u16(0);
    write_u16(eocd_zip64 ? kMax16 : static_cast<std::uint16_t>(count));
    write_u16(eocd_zip64 ? kMax16 : static_cast<std::uint16_t>(count));
    write_u32(eocd_zip64 ? kMax32 : static_cast<std::uint32_t>(central_size));
    write_u32(eocd_zip64 ? kMax32 : static_cast<std::uint32_t>(central_offset));
    write_u16(0);  // comment length
}

void ZipStreamWriter::finish() {
    if (finished_) {
        return;
    }
    write_central_directory();
    file_.flush();
    if (!file_) {
        throw ProjectIOError("zip: short write to '" + path_ + "'");
    }
    file_.close();
    finished_ = true;
}

// ---------------------------------------------------------------------------
// Lazy reader.
//
// Only the central directory is parsed up front; an entry's data is inflated on
// demand, one at a time, so a large project never holds the whole archive.
// ---------------------------------------------------------------------------

ZipFileReader::ZipFileReader(const std::string& path) : path_(path) {
    file_.open(platform::path_from_utf8(path_), std::ios::binary);
    if (!file_) {
        throw ProjectIOError("zip: cannot open '" + path_ + "'");
    }
    parse_central_directory();
}

ZipFileReader::~ZipFileReader() = default;

void ZipFileReader::parse_central_directory() {
    file_.seekg(0, std::ios::end);
    const std::streamoff end = file_.tellg();
    if (end < 0) {
        throw ProjectIOError("zip: cannot size '" + path_ + "'");
    }
    const std::uint64_t size = static_cast<std::uint64_t>(end);
    constexpr std::size_t kEocdSize = 22;
    if (size < kEocdSize) {
        throw ProjectIOError("zip: file too small");
    }
    const std::size_t tail_len = static_cast<std::size_t>(
        std::min<std::uint64_t>(size, kEocdSize + 65535));
    const std::vector<std::uint8_t> tail =
        read_at(file_, size - tail_len, tail_len);

    std::size_t eocd = std::string::npos;
    for (std::size_t i = tail_len - kEocdSize + 1; i-- > 0;) {
        if (tail[i] == 0x50 && tail[i + 1] == 0x4b && tail[i + 2] == 0x05 &&
            tail[i + 3] == 0x06) {
            eocd = i;
            break;
        }
    }
    if (eocd == std::string::npos) {
        throw ProjectIOError("zip: end of central directory not found");
    }

    std::uint64_t count = read16_at(tail, eocd + 10);
    std::uint64_t central_size = read32_at(tail, eocd + 12);
    std::uint64_t central_offset = read32_at(tail, eocd + 16);

    if (count == static_cast<std::uint64_t>(kMax16) ||
        central_size == static_cast<std::uint64_t>(kMax32) ||
        central_offset == static_cast<std::uint64_t>(kMax32)) {
        if (eocd < 20) {
            throw ProjectIOError("zip: Zip64 locator missing");
        }
        if (read32_at(tail, eocd - 20) != kZip64LocatorSig) {
            throw ProjectIOError("zip: Zip64 locator missing");
        }
        const std::uint64_t zip64_eocd = read64_at(tail, eocd - 20 + 8);
        const std::vector<std::uint8_t> rec = read_at(file_, zip64_eocd, 56);
        if (read32_at(rec, 0) != kZip64EndOfCentralSig) {
            throw ProjectIOError("zip: bad Zip64 end of central directory");
        }
        count = read64_at(rec, 32);
        central_size = read64_at(rec, 40);
        central_offset = read64_at(rec, 48);
    }

    const std::vector<std::uint8_t> central =
        read_at(file_, central_offset, static_cast<std::size_t>(central_size));
    Reader r(central);
    for (std::uint64_t i = 0; i < count; ++i) {
        if (r.u32() != kCentralHeaderSig) {
            throw ProjectIOError("zip: bad central directory header");
        }
        r.skip(6);
        const std::uint16_t method = r.u16();
        r.skip(4);
        const std::uint32_t crc = r.u32();
        const std::uint32_t packed_size32 = r.u32();
        const std::uint32_t size32 = r.u32();
        const std::uint16_t name_len = r.u16();
        const std::uint16_t extra_len = r.u16();
        const std::uint16_t comment_len = r.u16();
        r.skip(8);
        const std::uint32_t local_offset32 = r.u32();
        std::string name = r.str(name_len);
        const std::uint8_t* extra = r.take(extra_len);
        r.skip(comment_len);

        std::uint64_t packed_size = packed_size32;
        std::uint64_t uncompressed = size32;
        std::uint64_t local_offset = local_offset32;
        if (packed_size32 == kMax32 || size32 == kMax32 || local_offset32 == kMax32) {
            parse_zip64_extra(extra, extra_len, size32 == kMax32,
                              packed_size32 == kMax32, local_offset32 == kMax32,
                              uncompressed, packed_size, local_offset);
        }

        Entry entry;
        entry.name = std::move(name);
        entry.method = method;
        entry.crc = crc;
        entry.compressed = packed_size;
        entry.uncompressed = uncompressed;
        entry.offset = local_offset;
        names_.push_back(entry.name);
        entries_.push_back(std::move(entry));
    }
}

bool ZipFileReader::contains(const std::string& name) const {
    for (const auto& entry : entries_) {
        if (entry.name == name) {
            return true;
        }
    }
    return false;
}

std::uint64_t ZipFileReader::entry_size(const std::string& name) const {
    return find(name).uncompressed;
}

const ZipFileReader::Entry& ZipFileReader::find(const std::string& name) const {
    for (const auto& entry : entries_) {
        if (entry.name == name) {
            return entry;
        }
    }
    throw ProjectIOError("zip: no entry named '" + name + "'");
}

std::uint64_t ZipFileReader::data_offset(const Entry& entry) const {
    const std::vector<std::uint8_t> header = read_at(file_, entry.offset, 30);
    if (read32_at(header, 0) != kLocalHeaderSig) {
        throw ProjectIOError("zip: bad local header for '" + entry.name + "'");
    }
    const std::uint16_t name_len = read16_at(header, 26);
    const std::uint16_t extra_len = read16_at(header, 28);
    return entry.offset + 30 + name_len + extra_len;
}

void ZipFileReader::stream_entry(
    const Entry& entry,
    const std::function<void(const std::uint8_t*, std::size_t)>& on_chunk) const {
    const std::uint64_t data_off = data_offset(entry);
    file_.clear();
    file_.seekg(static_cast<std::streamoff>(data_off));
    if (!file_) {
        throw ProjectIOError("zip: seek failed");
    }

    uLong crc = crc32(0L, Z_NULL, 0);
    std::uint64_t produced_total = 0;

    if (entry.method == kMethodStore) {
        if (entry.compressed != entry.uncompressed) {
            throw ProjectIOError("zip: stored entry size mismatch");
        }
        std::vector<std::uint8_t> buffer(kStreamChunk);
        std::uint64_t remaining = entry.compressed;
        while (remaining > 0) {
            const std::size_t n = static_cast<std::size_t>(
                std::min<std::uint64_t>(remaining, buffer.size()));
            file_.read(reinterpret_cast<char*>(buffer.data()),
                       static_cast<std::streamsize>(n));
            if (static_cast<std::size_t>(file_.gcount()) != n) {
                throw ProjectIOError("zip: truncated archive");
            }
            crc = crc32(crc, buffer.data(), static_cast<uInt>(n));
            on_chunk(buffer.data(), n);
            produced_total += n;
            remaining -= n;
        }
    } else if (entry.method == kMethodDeflate) {
        z_stream zs{};
        if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) {
            throw ProjectIOError("zip: inflateInit failed");
        }
        std::vector<std::uint8_t> in(kStreamChunk);
        std::vector<std::uint8_t> out(kStreamChunk);
        std::uint64_t remaining = entry.compressed;
        int rc = Z_OK;
        try {
            while (rc != Z_STREAM_END) {
                if (zs.avail_in == 0 && remaining > 0) {
                    const std::size_t n = static_cast<std::size_t>(
                        std::min<std::uint64_t>(remaining, in.size()));
                    file_.read(reinterpret_cast<char*>(in.data()),
                               static_cast<std::streamsize>(n));
                    if (static_cast<std::size_t>(file_.gcount()) != n) {
                        throw ProjectIOError("zip: truncated archive");
                    }
                    zs.next_in = in.data();
                    zs.avail_in = static_cast<uInt>(n);
                    remaining -= n;
                }
                zs.next_out = out.data();
                zs.avail_out = static_cast<uInt>(out.size());
                rc = inflate(&zs, Z_NO_FLUSH);
                if (rc != Z_OK && rc != Z_STREAM_END) {
                    throw ProjectIOError("zip: corrupt deflate stream");
                }
                const std::size_t produced = out.size() - zs.avail_out;
                if (produced > 0) {
                    crc = crc32(crc, out.data(), static_cast<uInt>(produced));
                    on_chunk(out.data(), produced);
                    produced_total += produced;
                }
                if (rc != Z_STREAM_END && zs.avail_in == 0 && remaining == 0 &&
                    produced == 0) {
                    throw ProjectIOError("zip: corrupt deflate stream");
                }
            }
        } catch (...) {
            inflateEnd(&zs);
            throw;
        }
        inflateEnd(&zs);
    } else {
        throw ProjectIOError("zip: unsupported compression method " +
                             std::to_string(entry.method));
    }

    if (produced_total != entry.uncompressed) {
        throw ProjectIOError("zip: size mismatch for '" + entry.name + "'");
    }
    if (static_cast<std::uint32_t>(crc) != entry.crc) {
        throw ProjectIOError("zip: CRC mismatch for '" + entry.name + "'");
    }
}

ZipFileReader::RawInfo ZipFileReader::raw_info(const std::string& name) const {
    const Entry& entry = find(name);
    RawInfo info;
    info.method = entry.method;
    info.crc = entry.crc;
    info.compressed = entry.compressed;
    info.uncompressed = entry.uncompressed;
    return info;
}

void ZipFileReader::verify(const std::string& name) const {
    stream_entry(find(name), [](const std::uint8_t*, std::size_t) {});
}

void ZipFileReader::check_local_header(const Entry& entry) const {
    const std::vector<std::uint8_t> header = read_at(file_, entry.offset, 30);
    if (read32_at(header, 0) != kLocalHeaderSig) {
        throw ProjectIOError("zip: bad local header for '" + entry.name + "'");
    }
    const std::uint16_t flags = read16_at(header, 6);
    if (read16_at(header, 8) != entry.method) {
        throw ProjectIOError("zip: local header method differs from the central directory for '" +
                             entry.name + "'");
    }
    if (read16_at(header, 26) != entry.name.size()) {
        throw ProjectIOError("zip: local header name differs from the central directory for '" +
                             entry.name + "'");
    }
    // Sizes are in the local header unless a data descriptor follows the data
    // (bit 3) or they live in the Zip64 extra (0xFFFFFFFF).
    if ((flags & 0x08U) != 0) {
        return;
    }
    std::uint64_t local_compressed = read32_at(header, 18);
    if (local_compressed == 0xFFFFFFFFU) {
        // The Zip64 extra, when the header carries one, holds the real sizes:
        // uncompressed then compressed.
        const std::uint16_t extra_len = read16_at(header, 28);
        if (extra_len < 4 + 16) {
            return;
        }
        const std::vector<std::uint8_t> extra =
            read_at(file_, entry.offset + 30 + entry.name.size(), extra_len);
        if (read16_at(extra, 0) != 0x0001U || read16_at(extra, 2) < 16) {
            return;
        }
        local_compressed = read64_at(extra, 12);
    }
    if (local_compressed != entry.compressed) {
        throw ProjectIOError("zip: local header size differs from the central directory for '" +
                             entry.name + "'");
    }
}

void ZipFileReader::for_each_raw_chunk(
    const std::string& name,
    const std::function<void(const std::uint8_t*, std::size_t)>& on_chunk) const {
    const Entry& entry = find(name);
    check_local_header(entry);
    const std::uint64_t data_off = data_offset(entry);
    file_.clear();
    file_.seekg(static_cast<std::streamoff>(data_off));
    if (!file_) {
        throw ProjectIOError("zip: seek failed");
    }
    std::vector<std::uint8_t> buffer(kStreamChunk);
    std::uint64_t remaining = entry.compressed;
    while (remaining > 0) {
        const std::size_t n = static_cast<std::size_t>(
            std::min<std::uint64_t>(remaining, buffer.size()));
        file_.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(n));
        if (static_cast<std::size_t>(file_.gcount()) != n) {
            throw ProjectIOError("zip: truncated archive");
        }
        on_chunk(buffer.data(), n);
        remaining -= n;
    }
}

std::vector<std::uint8_t> ZipFileReader::read(const std::string& name) const {
    const Entry& entry = find(name);
    std::vector<std::uint8_t> out;
    out.reserve(static_cast<std::size_t>(entry.uncompressed));
    stream_entry(entry, [&out](const std::uint8_t* p, std::size_t n) {
        out.insert(out.end(), p, p + n);
    });
    return out;
}

std::string ZipFileReader::read_text(const std::string& name) const {
    const std::vector<std::uint8_t> data = read(name);
    return std::string(data.begin(), data.end());
}

void ZipFileReader::extract_to_file(const std::string& name,
                                    const std::string& path) const {
    const Entry& entry = find(name);
    std::ofstream out(platform::path_from_utf8(path),
                      std::ios::binary | std::ios::trunc);
    if (!out) {
        throw ProjectIOError("zip: cannot write '" + path + "'");
    }
    stream_entry(entry, [&out, &path](const std::uint8_t* p, std::size_t n) {
        out.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n));
        if (!out) {
            throw ProjectIOError("zip: short write to '" + path + "'");
        }
    });
    out.flush();
    if (!out) {
        throw ProjectIOError("zip: short write to '" + path + "'");
    }
}

void ZipFileReader::for_each_chunk(
    const std::string& name,
    const std::function<void(const std::uint8_t*, std::size_t)>& on_chunk) const {
    stream_entry(find(name), on_chunk);
}

}  // namespace alphashape
