#include "common/algorithm/io/laz_codec.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <string>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/io/las_format.hpp"

#if defined(ALPHASHAPE_HAVE_LAZ) && ALPHASHAPE_HAVE_LAZ
#include <lazperf/readers.hpp>
#include <lazperf/writers.hpp>
#endif

namespace alphashape {

#if defined(ALPHASHAPE_HAVE_LAZ) && ALPHASHAPE_HAVE_LAZ

bool laz_available() { return true; }

void require_laz(const std::string&) {}

struct LazDecoder::Impl {
    std::ifstream file;
    std::unique_ptr<lazperf::reader::generic_file> reader;
};

LazDecoder::LazDecoder(const std::string& path) : impl_(std::make_unique<Impl>()) {
    impl_->file.open(path, std::ios::binary);
    if (!impl_->file) {
        throw Error("cannot open '" + path + "' for reading");
    }
    try {
        impl_->reader = std::make_unique<lazperf::reader::generic_file>(impl_->file);
    } catch (const std::exception& e) {
        throw ValueError("LAZ: cannot decode '" + path + "': " + e.what());
    }
}

LazDecoder::~LazDecoder() = default;

std::uint64_t LazDecoder::point_count() const { return impl_->reader->pointCount(); }

void LazDecoder::read_point(unsigned char* out) {
    try {
        impl_->reader->readPoint(reinterpret_cast<char*>(out));
    } catch (const std::exception& e) {
        throw ValueError(std::string("LAZ: corrupt point data: ") + e.what());
    }
}

struct LazEncoder::Impl {
    std::unique_ptr<lazperf::writer::named_file> writer;
    bool closed = false;
};

LazEncoder::LazEncoder(const std::string& path, int version_minor, int point_format,
                       const double scale[3], const double offset[3])
    : impl_(std::make_unique<Impl>()) {
    lazperf::writer::named_file::config config;
    config.scale = lazperf::vector3(scale[0], scale[1], scale[2]);
    config.offset = lazperf::vector3(offset[0], offset[1], offset[2]);
    config.pdrf = point_format;
    config.minor_version = version_minor;
    config.extra_bytes = 0;
    try {
        impl_->writer = std::make_unique<lazperf::writer::named_file>(path, config);
    } catch (const std::exception& e) {
        throw Error("LAZ: cannot create '" + path + "': " + e.what());
    }
}

LazEncoder::~LazEncoder() {
    if (impl_ && impl_->writer && !impl_->closed) {
        try {
            impl_->writer->close();
        } catch (...) {
            // A destructor must not throw; the caller that wanted the file calls close().
        }
    }
}

void LazEncoder::write_point(const unsigned char* record) {
    impl_->writer->writePoint(reinterpret_cast<const char*>(record));
}

void LazEncoder::close() {
    if (!impl_->closed) {
        impl_->closed = true;
        impl_->writer->close();
    }
}

#else  // no laz-perf in this build

bool laz_available() { return false; }

void require_laz(const std::string& what) {
    throw Error("LAZ support is not available in this build (" + what +
                "): the laz-perf library was not found at configure time. Install laz-perf "
                "and reconfigure, or use an uncompressed .las file.");
}

struct LazDecoder::Impl {};

LazDecoder::LazDecoder(const std::string& path) : impl_() { require_laz("reading " + path); }
LazDecoder::~LazDecoder() = default;
std::uint64_t LazDecoder::point_count() const { return 0; }
void LazDecoder::read_point(unsigned char*) { require_laz("reading"); }

struct LazEncoder::Impl {};

LazEncoder::LazEncoder(const std::string& path, int, int, const double[3], const double[3])
    : impl_() {
    require_laz("writing " + path);
}
LazEncoder::~LazEncoder() = default;
void LazEncoder::write_point(const unsigned char*) { require_laz("writing"); }
void LazEncoder::close() {}

#endif

void laz_add_vlrs(const std::string& path, const std::string& scratch,
                  const std::vector<unsigned char>& vlr_bytes, std::uint32_t vlr_count) {
    if (vlr_bytes.empty()) {
        return;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw Error("cannot reopen '" + path + "'");
    }
    unsigned char head[375] = {};
    in.read(reinterpret_cast<char*>(head), sizeof(head));
    const std::size_t have = static_cast<std::size_t>(in.gcount());
    if (have < 227 || head[0] != 'L' || head[1] != 'A' || head[2] != 'S' || head[3] != 'F') {
        throw Error("LAZ: unexpected file header in '" + path + "'");
    }
    const std::size_t header_size = las::get_u16(head + 94);
    const std::uint32_t point_offset = las::get_u32(head + 96);
    const std::uint32_t old_vlr_count = las::get_u32(head + 100);
    if (header_size > have || point_offset < header_size) {
        throw Error("LAZ: inconsistent header in '" + path + "'");
    }
    const std::uint32_t added = static_cast<std::uint32_t>(vlr_bytes.size());
    las::put_u32(head + 96, point_offset + added);
    las::put_u32(head + 100, old_vlr_count + vlr_count);

    std::ofstream out(scratch, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw Error("cannot create '" + scratch + "'");
    }
    // Header, then the VLRs that are already there, then the new ones.
    out.write(reinterpret_cast<const char*>(head), static_cast<std::streamsize>(header_size));
    std::vector<char> buffer(1U << 20);
    std::size_t to_copy = point_offset - header_size;
    in.clear();
    in.seekg(static_cast<std::streamoff>(header_size));
    while (to_copy > 0) {
        const std::size_t step = to_copy < buffer.size() ? to_copy : buffer.size();
        in.read(buffer.data(), static_cast<std::streamsize>(step));
        if (static_cast<std::size_t>(in.gcount()) != step) {
            throw Error("LAZ: truncated VLR block in '" + path + "'");
        }
        out.write(buffer.data(), static_cast<std::streamsize>(step));
        to_copy -= step;
    }
    out.write(reinterpret_cast<const char*>(vlr_bytes.data()),
              static_cast<std::streamsize>(vlr_bytes.size()));

    // The 8-byte chunk table offset is absolute, so it moves with the data.
    unsigned char table[8] = {};
    in.read(reinterpret_cast<char*>(table), sizeof(table));
    if (in.gcount() != static_cast<std::streamsize>(sizeof(table))) {
        throw Error("LAZ: missing chunk table offset in '" + path + "'");
    }
    las::put_u64(table, las::get_u64(table) + added);
    out.write(reinterpret_cast<const char*>(table), sizeof(table));
    while (in.read(buffer.data(), static_cast<std::streamsize>(buffer.size())) || in.gcount() > 0) {
        out.write(buffer.data(), in.gcount());
        if (in.eof()) {
            break;
        }
    }
    out.close();
    in.close();
    if (!out) {
        throw Error("LAZ: failed writing '" + scratch + "'");
    }
    if (std::remove(path.c_str()) != 0 || std::rename(scratch.c_str(), path.c_str()) != 0) {
        throw Error("LAZ: cannot replace '" + path + "'");
    }
}

}  // namespace alphashape
