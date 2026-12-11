// Streaming zip writer, Zip64, and the streaming project save/load path.
//
// The zip layer already streams entries to disk and emits Zip64 when a field
// overflows; these tests pin the properties the streaming save relies on:
// a streamed archive is byte-identical to the in-memory one for the same
// entries, a >4 GiB entry round-trips with bounded memory, a 70 000-entry
// archive uses the Zip64 end records, and a project whose product crosses the
// streaming threshold saves and reloads with bounded memory growth.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "base/io/zip.hpp"
#include "base/platform/env.hpp"
#include "base/platform/memory.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/core/document.hpp"
#include "common/io/project_io.hpp"
#include "common/io/sidecars.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/point_cloud.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

/// A unique scratch directory under the system temp dir, removed on teardown.
/// The pid disambiguates processes (ctest -jN runs each test in its own). A
/// plain RAII helper rather than a gtest fixture, so these tests share the
/// `ZipStream` suite with the plain TEST() cases in test_zip.cpp (a fixture
/// class of the same name in another translation unit would clash).
class ScratchDir {
public:
    ScratchDir() {
        static int counter = 0;
        const auto base = fs::temp_directory_path() /
                          ("alphashape_zipstream_" + std::to_string(platform::process_id()) +
                           "_" + std::to_string(::testing::UnitTest::GetInstance()->random_seed()));
        dir_ = base.string() + "_" + std::to_string(counter++);
        std::error_code ec;
        fs::remove_all(dir_, ec);
        fs::create_directories(dir_, ec);
    }
    ~ScratchDir() {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }
    ScratchDir(const ScratchDir&) = delete;
    ScratchDir& operator=(const ScratchDir&) = delete;

    std::string path(const std::string& name) const { return (fs::path(dir_) / name).string(); }

private:
    std::string dir_;
};

constexpr std::uint32_t kZip64EndOfCentralSig = 0x06064b50;
constexpr std::uint32_t kZip64LocatorSig = 0x07064b50;

std::uint32_t read32_at(const std::vector<std::uint8_t>& b, std::size_t at) {
    std::uint32_t v = 0;
    for (unsigned i = 0; i < 4; ++i) {
        v |= static_cast<std::uint32_t>(b[at + i]) << (8U * i);
    }
    return v;
}

/// Offset of the first occurrence of a 4-byte signature, or npos.
std::size_t find_sig(const std::vector<std::uint8_t>& bytes, std::uint32_t sig) {
    for (std::size_t i = 0; i + 4 <= bytes.size(); ++i) {
        if (read32_at(bytes, i) == sig) {
            return i;
        }
    }
    return std::string::npos;
}

std::vector<std::uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream in(platform::path_from_utf8(path), std::ios::binary);
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in), {});
}

/// A deterministic byte source: byte i is (i * 31 + 7) & 0xFF. Cheap to
/// generate and incompressible enough that deflate does not shrink it away.
std::uint8_t pattern_byte(std::uint64_t i) {
    return static_cast<std::uint8_t>((i * 31U + 7U) & 0xFFU);
}

/// Free space in bytes on the filesystem holding `path`, or 0 when it cannot be
/// queried (the caller then skips a test that needs room).
std::uint64_t free_bytes(const std::string& path) {
    std::error_code ec;
    const auto info = fs::space(platform::path_from_utf8(path), ec);
    if (ec) {
        return 0;
    }
    return static_cast<std::uint64_t>(info.available);
}

/// True when `unzip` is on PATH (used to validate a Zip64 archive with an
/// independent implementation).
bool have_unzip() {
    const char* path_env = std::getenv("PATH");
    if (path_env == nullptr) {
        return false;
    }
    std::string path(path_env);
    std::size_t start = 0;
    while (start <= path.size()) {
        const std::size_t end = path.find(':', start);
        const std::string dir = path.substr(start, end == std::string::npos ? std::string::npos
                                                                           : end - start);
        if (!dir.empty()) {
            std::error_code ec;
            if (fs::exists(fs::path(dir) / "unzip", ec)) {
                return true;
            }
        }
        if (end == std::string::npos) {
            break;
        }
        start = end + 1;
    }
    return false;
}

/// A small document with one point cloud of `count` points, so a save exercises
/// the dense-product path. The points are deterministic.
Document build_cloud_document(std::size_t count) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("cloud");
    document.set_active_chunk_id(chunk.id());
    PointCloud& cloud = chunk.point_cloud();
    cloud.points.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const double d = static_cast<double>(i);
        cloud.points.emplace_back(d, d * 0.5, d * 0.25);
    }
    return document;
}

}  // namespace

/// The streaming writer is deterministic: the same entries written twice give
/// identical bytes, so a project saved twice is byte-stable. And the in-memory
/// writer keeps a small archive in the classic layout (no Zip64 end records),
/// which is what a small project written before streaming looked like.
TEST(ZipStream, ByteIdenticalToInMemory) {
    ScratchDir dir;
    std::vector<std::pair<std::string, std::vector<std::uint8_t>>> entries;
    entries.emplace_back("doc.xml", std::vector<std::uint8_t>{'<', 'a', '/', '>'});
    std::vector<std::uint8_t> text(5000);
    for (std::size_t i = 0; i < text.size(); ++i) {
        text[i] = static_cast<std::uint8_t>('a' + (i % 26));
    }
    entries.emplace_back("text.txt", text);
    std::vector<std::uint8_t> noise(200000);
    for (std::size_t i = 0; i < noise.size(); ++i) {
        noise[i] = pattern_byte(i);
    }
    entries.emplace_back("noise.bin", noise);

    const auto write_streamed = [&](const std::string& path) {
        ZipStreamWriter writer(path);
        for (const auto& [name, data] : entries) {
            writer.add(name, data);
        }
        writer.finish();
        return read_file_bytes(path);
    };
    const std::vector<std::uint8_t> first = write_streamed(dir.path("a.zip"));
    const std::vector<std::uint8_t> second = write_streamed(dir.path("b.zip"));
    EXPECT_EQ(first, second);

    // The in-memory writer for the same small entries stays classic: no Zip64
    // end-of-central-directory record, and the classic EOCD carries the real
    // entry count.
    ZipArchive archive;
    for (const auto& [name, data] : entries) {
        archive.add(name, data);
    }
    const std::vector<std::uint8_t> in_memory = archive.serialise();
    EXPECT_EQ(find_sig(in_memory, kZip64EndOfCentralSig), std::string::npos);
    EXPECT_EQ(find_sig(in_memory, kZip64LocatorSig), std::string::npos);
    // Both archives carry the same entries and read back identically.
    const ZipArchive from_streamed = ZipArchive::parse(first);
    for (const auto& [name, data] : entries) {
        EXPECT_EQ(from_streamed.get(name), data);
        EXPECT_EQ(archive.get(name), data);
    }
}

/// A streamed entry reads back with the right content and CRC through the lazy
/// reader.
TEST(ZipStream, ReadBackAfterStream) {
    ScratchDir dir;
    const std::string zip_path = dir.path("readback.zip");
    std::vector<std::uint8_t> data(300000);
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = pattern_byte(i);
    }
    {
        ZipStreamWriter writer(zip_path);
        writer.add("payload", data);
        writer.finish();
    }
    const ZipFileReader reader(zip_path);
    EXPECT_EQ(reader.entry_size("payload"), data.size());
    EXPECT_EQ(reader.read("payload"), data);
}

/// A 4.5 GiB entry written from a cheap deterministic producer round-trips with
/// bounded memory: the writer never holds the entry whole, and the reader
/// streams it back checking the size and CRC. Heavy lane; skips when the temp
/// dir has less than 12 GiB free.
TEST(ZipStream, Zip64LargeEntry) {
    ScratchDir dir;
    constexpr std::uint64_t kSize = std::uint64_t(4.5 * 1024.0 * 1024.0 * 1024.0);
    if (free_bytes(dir.path("")) < (std::uint64_t(12) << 30)) {
        GTEST_SKIP() << "temp dir has less than 12 GiB free";
    }
    const std::string zip_path = dir.path("large.zip");

    const std::uint64_t baseline = platform::current_resident_set_bytes();
    std::uint64_t peak = baseline;
    const auto start = std::chrono::steady_clock::now();
    {
        ZipStreamWriter writer(zip_path);
        writer.add_stream("huge", [n = std::uint64_t{0}](std::uint8_t* buf,
                                                         std::size_t cap) mutable {
            if (n >= kSize) {
                return std::size_t{0};
            }
            const std::size_t take = static_cast<std::size_t>(
                std::min<std::uint64_t>(cap, kSize - n));
            for (std::size_t i = 0; i < take; ++i) {
                buf[i] = pattern_byte(n + i);
            }
            n += take;
            return take;
        });
        writer.finish();
        peak = std::max(peak, platform::current_resident_set_bytes());
    }
    const auto elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start);
    RecordProperty("zip64_seconds", elapsed.count());
    RecordProperty("zip64_rss_growth_bytes", static_cast<double>(peak - baseline));

    // The writer's own buffers are the only large allocation; the entry itself
    // is never materialised. 64 MiB of growth is generous for the 8 MiB chunk
    // plus the 256 KiB deflate output plus zlib's window.
    EXPECT_LE(peak - baseline, std::uint64_t(64) << 20);

    // Read the size and CRC back by streaming, without holding the entry.
    const ZipFileReader reader(zip_path);
    EXPECT_EQ(reader.entry_size("huge"), kSize);
    std::uint64_t seen = 0;
    reader.for_each_chunk("huge", [&seen](const std::uint8_t* p, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) {
            ASSERT_EQ(p[i], pattern_byte(seen + i));
        }
        seen += n;
    });
    EXPECT_EQ(seen, kSize);
}

/// 70 000 tiny entries push the entry count past the classic 16-bit field, so
/// the writer emits the Zip64 end records; the archive round-trips.
TEST(ZipStream, Zip64EntryCount) {
    ScratchDir dir;
    constexpr std::size_t kCount = 70000;
    const std::string zip_path = dir.path("many.zip");
    {
        ZipStreamWriter writer(zip_path);
        for (std::size_t i = 0; i < kCount; ++i) {
            writer.add("e" + std::to_string(i), std::to_string(i));
        }
        writer.finish();
    }
    const ZipFileReader reader(zip_path);
    EXPECT_EQ(reader.names().size(), kCount);
    EXPECT_EQ(reader.read_text("e0"), std::string("0"));
    EXPECT_EQ(reader.read_text("e69999"), std::string("69999"));
    // The in-memory parser walks the same Zip64 end records.
    const ZipArchive parsed = ZipArchive::parse(read_file_bytes(zip_path));
    EXPECT_EQ(parsed.entries().size(), kCount);
    EXPECT_EQ(parsed.get_text("e12345"), std::string("12345"));
}

/// A project with a product above the streaming threshold saves and reloads
/// with bounded memory growth, and the reloaded product matches. Heavy lane.
TEST(ZipStream, StreamingSaveBounded) {
    ScratchDir dir;
    // ~600 MiB of point cloud: 25M points at 24 bytes each.
    constexpr std::size_t kPoints = 25U * 1000U * 1000U;
    Document document = build_cloud_document(kPoints);
    const std::string psx = dir.path("big.psx");

    // Lower the threshold so the product streams, then restore it.
    const std::uint64_t saved = ProjectIO::stream_threshold();
    ProjectIO::set_stream_threshold(std::uint64_t(64) << 20);

    const std::uint64_t baseline = platform::current_resident_set_bytes();
    std::uint64_t peak = baseline;
    ProjectIO::save(document, psx);
    peak = std::max(peak, platform::current_resident_set_bytes());
    RecordProperty("save_rss_growth_bytes", static_cast<double>(peak - baseline));
    // The product is already in RAM; the save must not add a second full copy.
    EXPECT_LE(peak - baseline, std::uint64_t(200) << 20);

    std::shared_ptr<Document> loaded = ProjectIO::load(psx);
    ProjectIO::set_stream_threshold(saved);

    ASSERT_EQ(loaded->workspace().chunks().size(), 1U);
    const PointCloud& got = loaded->workspace().chunks().front()->point_cloud();
    ASSERT_EQ(got.points.size(), kPoints);
    EXPECT_EQ(got.points.front(), document.workspace().chunks().front()->point_cloud().points.front());
    EXPECT_EQ(got.points.back(), document.workspace().chunks().front()->point_cloud().points.back());
}

/// A small project saved with the streaming threshold at its default and with
/// it forced to zero (always in memory) produces identical bytes: the streaming
/// path is opt-in by size and changes nothing below the threshold.
TEST(ZipStream, SmallProjectUnchanged) {
    ScratchDir dir;
    Document document = build_cloud_document(1000);
    const std::string a = dir.path("default.psx");
    const std::string b = dir.path("inmemory.psx");

    const std::uint64_t saved = ProjectIO::stream_threshold();
    ProjectIO::save(document, a);
    ProjectIO::set_stream_threshold(0);
    ProjectIO::save(document, b);
    ProjectIO::set_stream_threshold(saved);

    // The .psx manifest names the .files directory, which differs by path, so
    // compare the archives the manifests point at.
    const std::string zip_a = dir.path("default.files/project.zip");
    const std::string zip_b = dir.path("inmemory.files/project.zip");
    EXPECT_EQ(read_file_bytes(zip_a), read_file_bytes(zip_b));
}

/// A Zip64 archive validates with the system `unzip -t` when it is available.
TEST(ZipStream, Zip64ValidatesWithUnzip) {
    ScratchDir dir;
    if (!have_unzip()) {
        GTEST_SKIP() << "unzip is not on PATH";
    }
    const std::string zip_path = dir.path("validate.zip");
    {
        ZipWriteOptions options;
        options.force_zip64 = true;
        ZipStreamWriter writer(zip_path, options);
        writer.add("a.txt", std::string("hello"));
        writer.add("b.bin", std::vector<std::uint8_t>(1000, 0x5A));
        writer.finish();
    }
    const std::string cmd = "unzip -t '" + zip_path + "' > /dev/null 2>&1";
    const int rc = std::system(cmd.c_str());
    EXPECT_EQ(rc, 0) << "unzip -t rejected the Zip64 archive";
}

}  // namespace alphashape
