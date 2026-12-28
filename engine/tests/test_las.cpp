// test_las.cpp -- LAS 1.2-1.4 / LAZ reader and writer, and the ImportPointCloud /
// ExportPointCloud(format las|laz) tasks.
//
// What is pinned:
//   * every point format 0..10 round-trips bit-exactly (positions on the lattice, colours,
//     classes through the ASPRS code mapping, intensity, GPS time, returns, scan geometry);
//   * the header of a written file carries version, format, count, bounds and scale/offset;
//   * coordinate-system records (GeoTIFF keys and WKT) survive a round trip;
//   * a corrupt header is a ValueError, never a crash or an out-of-range read;
//   * streaming: a million points go through the writer and the reader in blocks without
//     the resident set growing with the file;
//   * LAZ round trip (skipped when this build has no laz-perf) and a clear error without it;
//   * dataset-gated checks against real files (ALPHASHAPE_LAS_FIXTURES, ALPHASHAPE_LAZ_TILE).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/platform/memory.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/algorithm/io/las_crs.hpp"
#include "common/algorithm/io/las_format.hpp"
#include "common/algorithm/io/las_reader.hpp"
#include "common/algorithm/io/las_writer.hpp"
#include "common/algorithm/io/laz_codec.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "model/cloud/point_attributes.hpp"
#include "model/geo/geodesy.hpp"
#include "model/crs/coordinate_system.hpp"
#include "model/crs/transform.hpp"
#include "model/mesh/point_cloud.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

/// A temporary file path that is removed when the object goes away.
class TempFile {
public:
    explicit TempFile(const std::string& suffix)
        : path_(platform::unique_temp_path("alphashape_las_", suffix)) {}
    ~TempFile() {
        std::error_code ec;
        fs::remove(path_, ec);
        fs::remove(path_ + ".part", ec);
    }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    const std::string& path() const { return path_; }

private:
    std::string path_;
};

/// Small deterministic generator (xorshift64*), independent of the standard library's
/// distributions so the data is identical on every platform.
class Rng {
public:
    explicit Rng(std::uint64_t seed) : state_(seed) {}
    std::uint64_t next() {
        state_ ^= state_ >> 12U;
        state_ ^= state_ << 25U;
        state_ ^= state_ >> 27U;
        return state_ * 2685821657736338717ULL;
    }
    std::uint32_t below(std::uint32_t n) { return static_cast<std::uint32_t>(next() % n); }

private:
    std::uint64_t state_;
};

constexpr double kScale = 0.001;
constexpr double kOffsetX = 500000.0;
constexpr double kOffsetY = 4000000.0;
constexpr double kOffsetZ = 100.0;

bool has_colour(int format) { return las::format_has_rgb(format); }

/// A cloud with every attribute `format` can store, values drawn so they survive the file
/// exactly: positions on the 1 mm lattice, scan angles on the format's grid.
PointCloud make_cloud(int format, std::size_t n, std::uint64_t seed) {
    Rng rng(seed);
    const bool ext = las::is_extended_format(format);
    PointCloud c;
    c.points.reserve(n);
    LasAttributes& a = c.las_attributes;
    for (std::size_t i = 0; i < n; ++i) {
        const double ix = static_cast<double>(rng.below(2000000));
        const double iy = static_cast<double>(rng.below(2000000));
        const double iz = static_cast<double>(rng.below(50000));
        c.points.emplace_back(ix * kScale + kOffsetX, iy * kScale + kOffsetY,
                              iz * kScale + kOffsetZ);
        c.classes.push_back(static_cast<std::uint8_t>(i % kPointClassCount));
        a.intensity.push_back(static_cast<std::uint16_t>(rng.below(65536)));
        const std::uint32_t max_return = ext ? 15U : 5U;
        const std::uint32_t nret = 1U + rng.below(max_return);
        a.number_of_returns.push_back(static_cast<std::uint8_t>(nret));
        a.return_number.push_back(static_cast<std::uint8_t>(1U + rng.below(nret)));
        // Legacy records have no overlap bit.
        a.flags.push_back(static_cast<std::uint8_t>(rng.below(64) & (ext ? 0x3FU : 0x37U)));
        if (ext) {
            a.scanner_channel.push_back(static_cast<std::uint8_t>(rng.below(4)));
            const std::int32_t counts = static_cast<std::int32_t>(rng.below(30001)) - 15000;
            a.scan_angle.push_back(
                static_cast<float>(static_cast<double>(counts) * las::kExtendedScanAngleStep));
        } else {
            a.scan_angle.push_back(static_cast<float>(static_cast<int>(rng.below(181)) - 90));
        }
        a.user_data.push_back(static_cast<std::uint8_t>(rng.below(256)));
        a.point_source_id.push_back(static_cast<std::uint16_t>(rng.below(65536)));
        if (las::format_has_gps(format)) {
            a.gps_time.push_back(static_cast<double>(rng.below(1000000)) * 0.0625 + 3.0e8);
        }
        if (has_colour(format)) {
            for (int k = 0; k < 3; ++k) {
                c.colours.push_back(static_cast<std::uint8_t>(rng.below(256)));
            }
        }
        if (las::format_has_nir(format)) {
            a.nir.push_back(static_cast<std::uint16_t>(rng.below(65536)));
        }
    }
    return c;
}

int version_for(int format) {
    if (las::is_extended_format(format)) {
        return 4;
    }
    return (format == 4 || format == 5) ? 3 : 2;
}

LasWriteOptions fixed_options(int format) {
    LasWriteOptions o;
    o.version_minor = version_for(format);
    o.point_format = format;
    for (int a = 0; a < 3; ++a) {
        o.scale[a] = kScale;
    }
    o.offset[0] = kOffsetX;
    o.offset[1] = kOffsetY;
    o.offset[2] = kOffsetZ;
    o.offset_given = true;
    return o;
}

/// The class a point comes back with: LAS 1.2 style records cannot hold Car / Manmade.
std::uint8_t expected_class(std::uint8_t cls, bool ext) {
    const LasVersion v = ext ? LasVersion::V1_4 : LasVersion::V1_2;
    const auto back = from_las_class(to_las_class(static_cast<PointClass>(cls), v), v);
    return back ? class_index(*back) : class_index(PointClass::Unclassified);
}

void expect_same_cloud(const PointCloud& want, const PointCloud& got, int format) {
    const bool ext = las::is_extended_format(format);
    ASSERT_EQ(want.points.size(), got.points.size());
    EXPECT_EQ(want.points, got.points);
    EXPECT_EQ(want.colours, got.colours);
    ASSERT_EQ(want.classes.size(), got.classes.size());
    for (std::size_t i = 0; i < want.classes.size(); ++i) {
        ASSERT_EQ(expected_class(want.classes[i], ext), got.classes[i]) << "point " << i;
    }
    EXPECT_EQ(want.las_attributes, got.las_attributes) << "format " << format;
}

// ---------------------------------------------------------------------------
// Round trips
// ---------------------------------------------------------------------------

TEST(Las, RoundTripAttributes) {
    // 11 formats x 91 000 points is a million points through write + read.
    constexpr std::size_t kPerFormat = 91000;
    for (int format = 0; format <= 10; ++format) {
        const PointCloud cloud = make_cloud(format, kPerFormat, 1000U + static_cast<unsigned>(format));
        TempFile file(".las");
        const LasWriteOptions options = fixed_options(format);
        ASSERT_NO_THROW(write_las(file.path(), cloud, options)) << "format " << format;

        LasMetadata meta;
        const PointCloud back = read_las(file.path(), &meta);
        EXPECT_EQ(meta.point_format, format);
        EXPECT_EQ(meta.version_minor, version_for(format));
        EXPECT_EQ(meta.point_count, kPerFormat);
        EXPECT_FALSE(meta.compressed);
        for (int a = 0; a < 3; ++a) {
            EXPECT_EQ(meta.scale[a], kScale);
        }
        EXPECT_EQ(meta.offset[0], kOffsetX);
        EXPECT_EQ(meta.offset[1], kOffsetY);
        EXPECT_EQ(meta.offset[2], kOffsetZ);
        expect_same_cloud(cloud, back, format);
        if (::testing::Test::HasFailure()) {
            return;
        }
    }
}

TEST(Las, HeaderRecordsBoundsAndCounts) {
    PointCloud cloud = make_cloud(3, 1000, 7);
    TempFile file(".las");
    write_las(file.path(), cloud, fixed_options(3));
    LasMetadata meta;
    read_las(file.path(), &meta);
    double lo[3] = {1e30, 1e30, 1e30};
    double hi[3] = {-1e30, -1e30, -1e30};
    for (const Eigen::Vector3d& p : cloud.points) {
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::min(lo[a], p[a]);
            hi[a] = std::max(hi[a], p[a]);
        }
    }
    for (int a = 0; a < 3; ++a) {
        EXPECT_EQ(meta.min[a], lo[a]);
        EXPECT_EQ(meta.max[a], hi[a]);
    }
}

TEST(Las, DefaultWriterPicksVersionAndFormat) {
    PointCloud coloured = make_cloud(3, 50, 1);
    coloured.las_attributes = LasAttributes();
    PointCloud classes_only;
    classes_only.points = {Eigen::Vector3d(1.0, 2.0, 3.0), Eigen::Vector3d(4.0, 5.0, 6.0)};
    classes_only.classes = {class_index(PointClass::Car), class_index(PointClass::Ground)};

    TempFile a(".las");
    TempFile b(".las");
    write_las(a.path(), coloured);
    write_las(b.path(), classes_only);
    LasMetadata ma;
    LasMetadata mb;
    read_las(a.path(), &ma);
    const PointCloud back = read_las(b.path(), &mb);
    EXPECT_EQ(ma.version_minor, 2);
    EXPECT_EQ(ma.point_format, 3);
    EXPECT_EQ(mb.version_minor, 4);
    EXPECT_EQ(mb.point_format, 6);
    ASSERT_EQ(back.classes.size(), 2U);
    EXPECT_EQ(back.classes[0], class_index(PointClass::Car));
    EXPECT_EQ(back.classes[1], class_index(PointClass::Ground));
}

TEST(Las, Las12MapsCarAndManmadeToUnclassified) {
    PointCloud cloud;
    cloud.points = {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(1, 1, 1), Eigen::Vector3d(2, 2, 2)};
    cloud.classes = {class_index(PointClass::Car), class_index(PointClass::Manmade),
                     class_index(PointClass::Water)};
    for (const int minor : {2, 4}) {
        TempFile file(".las");
        LasWriteOptions options;
        options.version_minor = minor;
        write_las(file.path(), cloud, options);
        const PointCloud back = read_las(file.path());
        ASSERT_EQ(back.classes.size(), 3U);
        if (minor == 2) {
            EXPECT_EQ(back.classes[0], class_index(PointClass::Unclassified));
            EXPECT_EQ(back.classes[1], class_index(PointClass::Unclassified));
        } else {
            EXPECT_EQ(back.classes[0], class_index(PointClass::Car));
            EXPECT_EQ(back.classes[1], class_index(PointClass::Manmade));
        }
        EXPECT_EQ(back.classes[2], class_index(PointClass::Water));
    }
}

TEST(Las, SaveClassesFalseWritesNoClasses) {
    PointCloud cloud;
    cloud.points = {Eigen::Vector3d(0, 0, 0)};
    cloud.classes = {class_index(PointClass::Ground)};
    TempFile file(".las");
    LasWriteOptions options;
    options.save_classes = false;
    write_las(file.path(), cloud, options);
    const PointCloud back = read_las(file.path());
    ASSERT_EQ(back.classes.size(), 1U);
    EXPECT_EQ(back.classes[0], class_index(PointClass::Created));
}

TEST(Las, RejectsBadWriteOptions) {
    PointCloud cloud;
    cloud.points = {Eigen::Vector3d(0, 0, 0)};
    LasWriteOptions bad_version;
    bad_version.version_minor = 5;
    EXPECT_THROW(resolve_las_options(cloud, bad_version), ValueError);
    LasWriteOptions format_needs_14;
    format_needs_14.version_minor = 2;
    format_needs_14.point_format = 6;
    EXPECT_THROW(resolve_las_options(cloud, format_needs_14), ValueError);
    LasWriteOptions format_unknown;
    format_unknown.point_format = 11;
    EXPECT_THROW(resolve_las_options(cloud, format_unknown), ValueError);
    PointCloud nan_cloud;
    nan_cloud.points = {Eigen::Vector3d(std::nan(""), 0, 0)};
    EXPECT_THROW(resolve_las_options(nan_cloud, LasWriteOptions()), ValueError);
    PointCloud ragged;
    ragged.points = {Eigen::Vector3d(0, 0, 0)};
    ragged.classes = {1, 2};
    EXPECT_THROW(resolve_las_options(ragged, LasWriteOptions()), ValueError);
}

TEST(Las, AutoScaleFitsLargeExtents) {
    PointCloud cloud;
    cloud.points = {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(5.0e8, 0, 0)};
    const LasWriteOptions resolved = resolve_las_options(cloud, LasWriteOptions());
    EXPECT_GT(resolved.scale[0], kScale);
    TempFile file(".las");
    write_las(file.path(), cloud);
    const PointCloud back = read_las(file.path());
    ASSERT_EQ(back.points.size(), 2U);
    EXPECT_NEAR(back.points[1].x(), 5.0e8, resolved.scale[0]);
}

// ---------------------------------------------------------------------------
// Coordinate systems
// ---------------------------------------------------------------------------

PointCloud tiny_cloud() {
    PointCloud c;
    c.points = {Eigen::Vector3d(500000.0, 4100000.0, 10.0), Eigen::Vector3d(500010.0, 4100020.0, 12.5)};
    return c;
}

TEST(Las, CrsVlrRoundTrip) {
    const crs::CoordinateSystem utm = crs::CoordinateSystem::from_epsg(32632);
    // Legacy formats carry an EPSG CRS as GeoTIFF keys (exact code back); the 1.4 formats
    // carry WKT, which must still describe the same system.
    for (const int format : {1, 3, 6, 7}) {
        TempFile file(".las");
        LasWriteOptions options;
        options.version_minor = version_for(format);
        options.point_format = format;
        options.crs = utm;
        write_las(file.path(), tiny_cloud(), options);
        LasMetadata meta;
        read_las(file.path(), &meta);
        ASSERT_TRUE(meta.crs.is_set()) << "format " << format;
        EXPECT_TRUE(meta.crs.is_equivalent_to(utm)) << "format " << format;
        if (!las::is_extended_format(format)) {
            EXPECT_EQ(meta.crs.epsg(), 32632);
        }
    }

    // A custom system has no EPSG code and goes out as WKT in every version.
    const crs::CoordinateSystem custom = crs::CoordinateSystem::from_proj(
        "+proj=tmerc +lat_0=0 +lon_0=9.5 +k=0.9996 +x_0=123456 +y_0=0 +datum=WGS84 +units=m");
    EXPECT_EQ(custom.epsg(), 0);
    for (const int minor : {2, 4}) {
        TempFile file(".las");
        LasWriteOptions options;
        options.version_minor = minor;
        options.crs = custom;
        write_las(file.path(), tiny_cloud(), options);
        LasMetadata meta;
        read_las(file.path(), &meta);
        ASSERT_TRUE(meta.crs.is_set()) << "minor " << minor;
        EXPECT_TRUE(meta.crs.is_equivalent_to(custom)) << "minor " << minor;
    }
}

TEST(Las, NoCrsWritesNoCrsRecords) {
    TempFile file(".las");
    write_las(file.path(), tiny_cloud());
    LasMetadata meta;
    read_las(file.path(), &meta);
    EXPECT_FALSE(meta.crs.is_set());
}

TEST(Las, ParsesCrsText) {
    EXPECT_FALSE(parse_crs_text("", "test").is_set());
    EXPECT_EQ(parse_crs_text("32632", "test").epsg(), 32632);
    EXPECT_EQ(parse_crs_text("EPSG:32632", "test").epsg(), 32632);
    EXPECT_EQ(parse_crs_text(" epsg::4326 ", "test").epsg(), 4326);
    EXPECT_THROW(parse_crs_text("definitely not a crs", "test"), ValueError);
}

// ---------------------------------------------------------------------------
// Corrupt input
// ---------------------------------------------------------------------------

std::vector<unsigned char> slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void spit(const std::string& path, const std::vector<unsigned char>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

TEST(Las, RejectsCorruptHeader) {
    TempFile good(".las");
    write_las(good.path(), make_cloud(1, 100, 5), fixed_options(1));
    const std::vector<unsigned char> bytes = slurp(good.path());
    ASSERT_GT(bytes.size(), 400U);
    ASSERT_NO_THROW(read_las(good.path()));

    const auto expect_rejected = [&](const char* what, const std::vector<unsigned char>& mutated) {
        TempFile bad(".las");
        spit(bad.path(), mutated);
        EXPECT_THROW(read_las(bad.path()), ValueError) << what;
    };

    {
        auto m = bytes;
        m[0] = 'X';
        expect_rejected("signature", m);
    }
    {
        auto m = bytes;
        m[24] = 2;
        expect_rejected("major version", m);
    }
    {
        auto m = bytes;
        m[25] = 9;
        expect_rejected("minor version", m);
    }
    {
        auto m = bytes;
        m[104] = 11;
        expect_rejected("point format", m);
    }
    {
        auto m = bytes;
        m[104] = 6;  // format 6 in a 1.2 file
        expect_rejected("extended format in 1.2", m);
    }
    {
        auto m = bytes;
        las::put_u16(m.data() + 105, 3);  // record shorter than the format needs
        expect_rejected("record length", m);
    }
    {
        auto m = bytes;
        las::put_u16(m.data() + 94, 40);
        expect_rejected("header size", m);
    }
    {
        auto m = bytes;
        las::put_u32(m.data() + 96, 0x7FFFFFFFU);
        expect_rejected("point offset", m);
    }
    {
        auto m = bytes;
        las::put_u32(m.data() + 107, 4000000000U);
        expect_rejected("point count larger than the file", m);
    }
    {
        auto m = bytes;
        las::put_f64(m.data() + 131, 0.0);
        expect_rejected("zero scale", m);
    }
    {
        auto m = bytes;
        las::put_u32(m.data() + 100, 5);  // VLRs that do not exist
        expect_rejected("vlr count", m);
    }
    expect_rejected("tiny file", std::vector<unsigned char>(bytes.begin(), bytes.begin() + 100));
    expect_rejected("truncated points", std::vector<unsigned char>(bytes.begin(), bytes.end() - 50));
    EXPECT_THROW(read_las("/nonexistent/dir/missing.las"), Error);
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------

TEST(Las, StreamingMemory) {
    // A million points are generated, written and read back in 100 000-point blocks, so no
    // 1M-point cloud ever exists. The resident set may not grow by the size of the file's
    // decoded cloud.
    constexpr std::size_t kBlock = 100000;
    constexpr std::size_t kBlocks = 10;
    TempFile file(".las");

    const std::uint64_t baseline = platform::current_resident_set_bytes();
    std::uint64_t high_water = baseline;

    LasWriteOptions options = fixed_options(3);
    LasWriter writer(file.path(), options);
    for (std::size_t b = 0; b < kBlocks; ++b) {
        const PointCloud block = make_cloud(3, kBlock, 40U + b);
        writer.write_block(block, 0, block.points.size());
        high_water = std::max(high_water, platform::current_resident_set_bytes());
    }
    writer.finish();
    EXPECT_EQ(writer.metadata().point_count, kBlock * kBlocks);

    LasReader reader(file.path());
    ASSERT_EQ(reader.metadata().point_count, kBlock * kBlocks);
    std::size_t total = 0;
    for (;;) {
        PointCloud block;
        const std::size_t got = reader.read_block(block, kBlock);
        if (got == 0) {
            break;
        }
        total += got;
        high_water = std::max(high_water, platform::current_resident_set_bytes());
    }
    EXPECT_EQ(total, kBlock * kBlocks);
    const std::uint64_t grown = high_water > baseline ? high_water - baseline : 0;
    EXPECT_LE(grown, 250ULL * 1024ULL * 1024ULL) << "grew by " << grown << " bytes";
}

TEST(Las, ReadBlocksReassembleTheWholeFile) {
    const PointCloud cloud = make_cloud(7, 2500, 21);
    TempFile file(".las");
    write_las(file.path(), cloud, fixed_options(7));
    LasReader reader(file.path());
    PointCloud joined;
    while (reader.read_block(joined, 700) > 0) {
    }
    EXPECT_EQ(reader.remaining(), 0U);
    expect_same_cloud(cloud, joined, 7);
}

// ---------------------------------------------------------------------------
// LAZ
// ---------------------------------------------------------------------------

TEST(Laz, UnavailableBuildNamesTheLibrary) {
    if (laz_available()) {
        GTEST_SKIP() << "this build has laz-perf";
    }
    TempFile file(".laz");
    LasWriteOptions options;
    options.compress = true;
    try {
        write_las(file.path(), tiny_cloud(), options);
        FAIL() << "expected an Error";
    } catch (const Error& e) {
        EXPECT_NE(std::string(e.what()).find("laz-perf"), std::string::npos) << e.what();
    }
}

TEST(Laz, RoundTripSynthetic) {
    if (!laz_available()) {
        GTEST_SKIP() << "built without laz-perf";
    }
    const crs::CoordinateSystem utm = crs::CoordinateSystem::from_epsg(32632);
    for (const int format : {1, 3, 6, 7, 8}) {
        const PointCloud cloud = make_cloud(format, 120000, 300U + static_cast<unsigned>(format));
        TempFile file(".laz");
        LasWriteOptions options = fixed_options(format);
        options.compress = true;
        options.crs = utm;
        ASSERT_NO_THROW(write_las(file.path(), cloud, options)) << "format " << format;

        LasMetadata meta;
        const PointCloud back = read_las(file.path(), &meta);
        EXPECT_TRUE(meta.compressed);
        EXPECT_EQ(meta.point_format, format);
        EXPECT_EQ(meta.point_count, cloud.points.size());
        ASSERT_TRUE(meta.crs.is_set()) << "format " << format;
        EXPECT_TRUE(meta.crs.is_equivalent_to(utm));
        expect_same_cloud(cloud, back, format);
        if (::testing::Test::HasFailure()) {
            return;
        }
    }
}

TEST(Laz, SameContentAsUncompressed) {
    if (!laz_available()) {
        GTEST_SKIP() << "built without laz-perf";
    }
    const PointCloud cloud = make_cloud(3, 30000, 77);
    TempFile plain(".las");
    TempFile packed(".laz");
    write_las(plain.path(), cloud, fixed_options(3));
    LasWriteOptions options = fixed_options(3);
    options.compress = true;
    write_las(packed.path(), cloud, options);
    EXPECT_EQ(read_las(plain.path()), read_las(packed.path()));
    EXPECT_LT(fs::file_size(packed.path()), fs::file_size(plain.path()));
}

TEST(Laz, RoundTripAndRatio) {
    // Dataset-gated: a real LAZ tile (for example a USGS 3DEP tile). The tile is read,
    // written as LAS and as LAZ, and the compression ratio must reach 5x.
    const char* tile = std::getenv("ALPHASHAPE_LAZ_TILE");
    if (tile == nullptr || !fs::exists(tile)) {
        GTEST_SKIP() << "set ALPHASHAPE_LAZ_TILE to a .laz tile to run this check";
    }
    if (!laz_available()) {
        GTEST_SKIP() << "built without laz-perf";
    }
    LasMetadata meta;
    const PointCloud cloud = read_las(tile, &meta);
    ASSERT_FALSE(cloud.points.empty());
    TempFile plain(".las");
    TempFile packed(".laz");
    LasWriteOptions options;
    options.version_minor = meta.version_minor;
    options.point_format = meta.point_format;
    for (int a = 0; a < 3; ++a) {
        options.scale[a] = meta.scale[a];
        options.offset[a] = meta.offset[a];
    }
    options.offset_given = true;
    options.crs = meta.crs;
    write_las(plain.path(), cloud, options);
    options.compress = true;
    write_las(packed.path(), cloud, options);
    EXPECT_EQ(read_las(plain.path()), read_las(packed.path()));
    const double ratio = static_cast<double>(fs::file_size(plain.path())) /
                         static_cast<double>(fs::file_size(packed.path()));
    EXPECT_GE(ratio, 5.0) << "compression ratio " << ratio;
}

// ---------------------------------------------------------------------------
// Real files from a data checkout (gated)
// ---------------------------------------------------------------------------

TEST(Las, ReadsAllPointFormats) {
    const char* dir = std::getenv("ALPHASHAPE_LAS_FIXTURES");
    if (dir == nullptr || !fs::is_directory(dir)) {
        GTEST_SKIP() << "set ALPHASHAPE_LAS_FIXTURES to a directory of .las files (formats 0-10)";
    }
    std::size_t files = 0;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".las") {
            continue;
        }
        LasMetadata meta;
        PointCloud cloud;
        ASSERT_NO_THROW(cloud = read_las(entry.path().string(), &meta)) << entry.path();
        EXPECT_EQ(cloud.points.size(), meta.point_count) << entry.path();
        EXPECT_NO_THROW(cloud::validate_attributes(cloud)) << entry.path();
        ++files;
    }
    EXPECT_GT(files, 0U);
}

// ---------------------------------------------------------------------------
// Performance (timing bounds only on dedicated hardware)
// ---------------------------------------------------------------------------

TEST(Las, PerfOneMillionPoints) {
    const PointCloud cloud = make_cloud(3, 1000000, 99);
    TempFile file(".las");
    using Clock = std::chrono::steady_clock;

    const auto t0 = Clock::now();
    write_las(file.path(), cloud, fixed_options(3));
    const auto t1 = Clock::now();
    const PointCloud back = read_las(file.path());
    const auto t2 = Clock::now();
    EXPECT_EQ(back.points.size(), cloud.points.size());
    const double write_s = std::chrono::duration<double>(t1 - t0).count();
    const double read_s = std::chrono::duration<double>(t2 - t1).count();
    if (test::perf_asserts_enabled()) {
        EXPECT_LE(write_s, 2.0);
        EXPECT_LE(read_s, 2.0);
    }
    if (laz_available()) {
        TempFile packed(".laz");
        LasWriteOptions options = fixed_options(3);
        options.compress = true;
        const auto t3 = Clock::now();
        write_las(packed.path(), cloud, options);
        const PointCloud again = read_las(packed.path());
        const double laz_s = std::chrono::duration<double>(Clock::now() - t3).count();
        EXPECT_EQ(again.points.size(), cloud.points.size());
        if (test::perf_asserts_enabled()) {
            EXPECT_LE(laz_s, 6.0);
        }
    }
}

// ---------------------------------------------------------------------------
// Tasks
// ---------------------------------------------------------------------------

Document document_with_cloud(const PointCloud& cloud, Chunk** out = nullptr) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    chunk.point_cloud() = cloud;
    if (out != nullptr) {
        *out = &chunk;
    }
    return document;
}

void run(Document& document, const std::string& task, const std::vector<std::pair<std::string, ParamValue>>& values) {
    Params params = make_params(builtin_registry().require(task));
    for (const auto& [name, value] : values) {
        params.set(name, value);
    }
    run_task(builtin_registry(), document, task, params);
}

TEST(LasTasks, ExportThenImportRoundTrips) {
    PointCloud cloud = make_cloud(3, 500, 12);
    cloud.las_attributes = LasAttributes();  // the default writer records the rest as defaults
    Document source = document_with_cloud(cloud);
    TempFile file(".las");
    ASSERT_NO_THROW(run(source, "ExportPointCloud",
                        {{"path", ParamValue{file.path()}}, {"format", ParamValue{std::string("las")}}}));

    Document target;
    Chunk& chunk = target.workspace().add_chunk("Target");
    target.set_active_chunk_id(chunk.id());
    ASSERT_NO_THROW(run(target, "ImportPointCloud", {{"path", ParamValue{file.path()}}}));
    ASSERT_EQ(chunk.point_clouds().size(), 1U);
    const PointCloud& imported = chunk.point_cloud();
    ASSERT_EQ(imported.points.size(), cloud.points.size());
    EXPECT_EQ(imported.colours, cloud.colours);
    // Default scale 1 mm and floor(min) offset: positions agree to the lattice step.
    for (std::size_t i = 0; i < cloud.points.size(); i += 37) {
        EXPECT_LE((imported.points[i] - cloud.points[i]).cwiseAbs().maxCoeff(), 0.0005 + 1e-9);
    }
    EXPECT_EQ(imported.las_attributes.intensity.size(), cloud.points.size());
}

TEST(LasTasks, ExportRespectsVersionAndClasses) {
    PointCloud cloud;
    cloud.points = {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(1, 0, 0)};
    cloud.classes = {class_index(PointClass::Car), class_index(PointClass::Ground)};
    Document document = document_with_cloud(cloud);
    TempFile v12(".las");
    TempFile v14(".las");
    run(document, "ExportPointCloud",
        {{"path", ParamValue{v12.path()}}, {"format", ParamValue{std::string("las")}},
         {"las_version", ParamValue{std::string("1.2")}}});
    run(document, "ExportPointCloud",
        {{"path", ParamValue{v14.path()}}, {"format", ParamValue{std::string("las")}},
         {"las_version", ParamValue{std::string("1.4")}}});
    LasMetadata m12;
    LasMetadata m14;
    const PointCloud a = read_las(v12.path(), &m12);
    const PointCloud b = read_las(v14.path(), &m14);
    EXPECT_EQ(m12.version_minor, 2);
    EXPECT_EQ(m14.version_minor, 4);
    EXPECT_EQ(a.classes[0], class_index(PointClass::Unclassified));
    EXPECT_EQ(b.classes[0], class_index(PointClass::Car));
}

TEST(LasTasks, ExportWritesCrsAndHonoursWorldCoordinates) {
    Chunk* chunk = nullptr;
    Document document = document_with_cloud(tiny_cloud(), &chunk);
    Eigen::Matrix4d t = Eigen::Matrix4d::Identity();
    t(0, 3) = 1000.0;
    chunk->transform() = t;
    TempFile file(".las");
    run(document, "ExportPointCloud",
        {{"path", ParamValue{file.path()}}, {"format", ParamValue{std::string("las")}},
         {"world_coordinates", ParamValue{true}}, {"crs", ParamValue{std::string("EPSG:32632")}}});
    LasMetadata meta;
    const PointCloud back = read_las(file.path(), &meta);
    EXPECT_NEAR(back.points[0].x(), 501000.0, 1e-3);
    EXPECT_EQ(meta.crs.epsg(), 32632);
}

// ---------------------------------------------------------------------------
// World-coordinate export of a georeferenced chunk: the numbers match the declared CRS
// ---------------------------------------------------------------------------

/// A chunk georeferenced the way the georeference task leaves it: an ENU frame at a point
/// near 9E 47N, a chunk-to-geocentric transform and the geographic label EPSG:4326.
Document geographic_document(Chunk** out) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Geo");
    document.set_active_chunk_id(chunk.id());
    chunk.transform() = geo::enu_to_ecef(geo::Geodetic{9.0, 47.0, 400.0});
    chunk.set_coordinate_system(crs::CoordinateSystem::from_epsg(4326));
    PointCloud cloud;
    cloud.points = {Eigen::Vector3d(120.5, -80.25, 12.0), Eigen::Vector3d(-300.0, 410.125, -7.5),
                    Eigen::Vector3d(0.0, 0.0, 0.0)};
    chunk.point_cloud() = cloud;
    *out = &chunk;
    return document;
}

/// Export `document` to LAS with the given extra parameters and read it back.
PointCloud export_las(Document& document, const std::string& version, bool world,
                      const std::string& crs_text, LasMetadata* meta) {
    TempFile file(".las");
    std::vector<std::pair<std::string, ParamValue>> values = {
        {"path", ParamValue{file.path()}},
        {"format", ParamValue{std::string("las")}},
        {"las_version", ParamValue{version}},
        {"world_coordinates", ParamValue{world}}};
    if (!crs_text.empty()) {
        values.push_back({"crs", ParamValue{crs_text}});
    }
    run(document, "ExportPointCloud", values);
    return read_las(file.path(), meta);
}

TEST(LasTasks, WorldExportOfGeographicChunkIsGeographicDegrees) {
    for (const char* version : {"1.2", "1.4"}) {
        Chunk* chunk = nullptr;
        Document document = geographic_document(&chunk);
        LasMetadata meta;
        const PointCloud back = export_las(document, version, true, "", &meta);
        ASSERT_TRUE(meta.crs.is_set()) << version;
        EXPECT_EQ(meta.crs.epsg(), 4326) << version;
        ASSERT_EQ(back.points.size(), 3U);
        for (std::size_t i = 0; i < back.points.size(); ++i) {
            const Eigen::Vector3d local = chunk->point_cloud().points[i];
            const Eigen::Vector3d ecef = (chunk->transform() * local.homogeneous()).head<3>();
            const geo::Geodetic g = geo::ecef_to_geodetic(ecef);
            // The numbers are degrees, not geocentric metres.
            EXPECT_LT(std::abs(back.points[i].x()), 180.0) << version;
            EXPECT_NEAR(back.points[i].x(), g.longitude_deg, 1e-6) << version;
            EXPECT_NEAR(back.points[i].y(), g.latitude_deg, 1e-6) << version;
            EXPECT_NEAR(back.points[i].z(), g.height_m, 2e-3) << version;
        }
    }
}

TEST(LasTasks, WorldExportIntoProjectedCrsMatchesTheHeader) {
    const crs::CoordinateSystem geocentric = crs::CoordinateSystem::from_epsg(4978);
    const crs::CoordinateSystem utm = crs::CoordinateSystem::from_epsg(32632);
    const crs::CrsTransform to_utm = crs::CrsTransform::create(geocentric, utm);
    for (const char* version : {"1.2", "1.4"}) {
        Chunk* chunk = nullptr;
        Document document = geographic_document(&chunk);
        LasMetadata meta;
        const PointCloud back = export_las(document, version, true, "EPSG:32632", &meta);
        EXPECT_EQ(meta.crs.epsg(), 32632) << version;
        for (std::size_t i = 0; i < back.points.size(); ++i) {
            const Eigen::Vector3d ecef =
                (chunk->transform() * chunk->point_cloud().points[i].homogeneous()).head<3>();
            const auto want = to_utm.forward(crs::CrsPoint{ecef.x(), ecef.y(), ecef.z()});
            ASSERT_TRUE(want.has_value());
            EXPECT_LT(std::abs(back.points[i].x()), 1.0e6) << version;
            EXPECT_NEAR(back.points[i].x(), want->x, 2e-3) << version;
            EXPECT_NEAR(back.points[i].y(), want->y, 2e-3) << version;
            EXPECT_NEAR(back.points[i].z(), want->z, 2e-3) << version;
        }
    }
}

TEST(LasTasks, WorldExportIntoGeocentricCrsKeepsEarthCentredMetres) {
    for (const char* version : {"1.2", "1.4"}) {
        Chunk* chunk = nullptr;
        Document document = geographic_document(&chunk);
        LasMetadata meta;
        const PointCloud back = export_las(document, version, true, "EPSG:4978", &meta);
        ASSERT_TRUE(meta.crs.is_set()) << version;
        EXPECT_EQ(meta.crs.kind(), crs::CrsKind::Geocentric) << version;
        for (std::size_t i = 0; i < back.points.size(); ++i) {
            const Eigen::Vector3d ecef =
                (chunk->transform() * chunk->point_cloud().points[i].homogeneous()).head<3>();
            EXPECT_NEAR((back.points[i] - ecef).cwiseAbs().maxCoeff(), 0.0, 2e-3) << version;
        }
    }
}

TEST(LasTasks, LocalExportOfGeoreferencedChunkIsUntouched) {
    Chunk* chunk = nullptr;
    Document document = geographic_document(&chunk);
    LasMetadata meta;
    const PointCloud back = export_las(document, "1.2", false, "", &meta);
    EXPECT_FALSE(meta.crs.is_set());
    for (std::size_t i = 0; i < back.points.size(); ++i) {
        EXPECT_NEAR((back.points[i] - chunk->point_cloud().points[i]).cwiseAbs().maxCoeff(), 0.0,
                    5.1e-4);
    }
}

TEST(LasTasks, WorldExportRejectsUnusableCrsOverride) {
    Chunk* chunk = nullptr;
    Document document = geographic_document(&chunk);
    LasMetadata meta;
    EXPECT_THROW(export_las(document, "1.2", true, "EPSG:5703", &meta), ValueError);
    EXPECT_THROW(export_las(document, "1.2", true, "not a crs", &meta), ValueError);
}

TEST(LasTasks, LazFormatNeedsLazPerfOrWorks) {
    Document document = document_with_cloud(tiny_cloud());
    TempFile file(".laz");
    const auto go = [&] {
        run(document, "ExportPointCloud",
            {{"path", ParamValue{file.path()}}, {"format", ParamValue{std::string("laz")}}});
    };
    if (laz_available()) {
        ASSERT_NO_THROW(go());
        LasMetadata meta;
        EXPECT_EQ(read_las(file.path(), &meta).points.size(), 2U);
        EXPECT_TRUE(meta.compressed);
    } else {
        EXPECT_THROW(go(), Error);
    }
}

TEST(LasTasks, ValidatesParameters) {
    Document document = document_with_cloud(tiny_cloud());
    TempFile file(".las");
    EXPECT_THROW(run(document, "ExportPointCloud",
                     {{"path", ParamValue{file.path()}}, {"format", ParamValue{std::string("las")}},
                      {"las_version", ParamValue{std::string("1.9")}}}),
                 ValueError);
    EXPECT_THROW(run(document, "ExportPointCloud",
                     {{"path", ParamValue{file.path()}}, {"format", ParamValue{std::string("xyz")}}}),
                 ValueError);
    EXPECT_THROW(run(document, "ExportPointCloud",
                     {{"path", ParamValue{file.path()}}, {"format", ParamValue{std::string("las")}},
                      {"crs", ParamValue{std::string("not a crs")}}}),
                 ValueError);
    EXPECT_THROW(run(document, "ImportPointCloud", {}), ValueError);
    EXPECT_THROW(run(document, "ImportPointCloud",
                     {{"path", ParamValue{std::string("/nonexistent/none.las")}}}),
                 Error);
}

// ---------------------------------------------------------------------------
// Placement of imported points in the chunk frame
// ---------------------------------------------------------------------------

/// A chunk whose local frame is an east-north-up frame at a point in UTM zone 32, labelled
/// with EPSG:32632.
Document georeferenced_document(Chunk** out) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Geo");
    document.set_active_chunk_id(chunk.id());
    chunk.transform() = geo::enu_to_ecef(geo::Geodetic{9.0, 47.0, 400.0});
    chunk.set_coordinate_system(crs::CoordinateSystem::from_epsg(32632));
    *out = &chunk;
    return document;
}

std::vector<Eigen::Vector3d> local_samples() {
    return {Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(120.5, -80.25, 12.0),
            Eigen::Vector3d(-300.0, 410.125, -7.5), Eigen::Vector3d(55.0, 55.0, 55.0)};
}

TEST(LasTasks, ImportIntoGeoreferencedChunkInTheSameCrs) {
    Chunk* chunk = nullptr;
    Document document = georeferenced_document(&chunk);
    const crs::CoordinateSystem utm = chunk->coordinate_system();
    const elevation::SurfaceFrame frame = elevation::SurfaceFrame::for_chunk(*chunk, utm);

    PointCloud file;
    for (const Eigen::Vector3d& p : local_samples()) {
        file.points.push_back(frame.to_plane(p));
    }
    TempFile las(".las");
    LasWriteOptions options;
    options.crs = utm;
    for (int a = 0; a < 3; ++a) {
        options.scale[a] = 1e-6;
    }
    write_las(las.path(), file, options);

    ASSERT_NO_THROW(run(document, "ImportPointCloud", {{"path", ParamValue{las.path()}}}));
    const PointCloud& imported = chunk->point_cloud();
    const std::vector<Eigen::Vector3d> want = local_samples();
    ASSERT_EQ(imported.points.size(), want.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
        EXPECT_LE((imported.points[i] - want[i]).norm(), 1e-5) << i;
        // Exporting again lands back on the file's coordinates.
        EXPECT_LE((frame.to_plane(imported.points[i]) - file.points[i]).norm(), 1e-5) << i;
    }
}

TEST(LasTasks, ImportConvertsBetweenCrs) {
    Chunk* chunk = nullptr;
    Document document = georeferenced_document(&chunk);
    const crs::CoordinateSystem wgs84 = crs::CoordinateSystem::from_epsg(4326);
    const elevation::SurfaceFrame frame = elevation::SurfaceFrame::for_chunk(*chunk, wgs84);

    PointCloud file;
    for (const Eigen::Vector3d& p : local_samples()) {
        file.points.push_back(frame.to_plane(p));  // degrees, degrees, metres
    }
    TempFile las(".las");
    LasWriteOptions options;
    options.crs = wgs84;
    options.scale[0] = 1e-9;
    options.scale[1] = 1e-9;
    options.scale[2] = 1e-4;
    write_las(las.path(), file, options);

    ASSERT_NO_THROW(run(document, "ImportPointCloud", {{"path", ParamValue{las.path()}}}));
    const PointCloud& imported = chunk->point_cloud();
    const std::vector<Eigen::Vector3d> want = local_samples();
    ASSERT_EQ(imported.points.size(), want.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
        EXPECT_LE((imported.points[i] - want[i]).norm(), 1e-3) << i;
    }
}

TEST(LasTasks, ImportCrsParameterOverridesTheFile) {
    // A file with no records, declared to be geographic through the parameter.
    Chunk* chunk = nullptr;
    Document document = georeferenced_document(&chunk);
    const crs::CoordinateSystem wgs84 = crs::CoordinateSystem::from_epsg(4326);
    const elevation::SurfaceFrame frame = elevation::SurfaceFrame::for_chunk(*chunk, wgs84);
    PointCloud file;
    file.points.push_back(frame.to_plane(Eigen::Vector3d(10.0, 20.0, 5.0)));
    TempFile las(".las");
    LasWriteOptions options;
    options.scale[0] = 1e-9;
    options.scale[1] = 1e-9;
    options.scale[2] = 1e-4;
    write_las(las.path(), file, options);
    ASSERT_NO_THROW(run(document, "ImportPointCloud",
                        {{"path", ParamValue{las.path()}},
                         {"crs", ParamValue{std::string("EPSG:4326")}}}));
    EXPECT_LE((chunk->point_cloud().points[0] - Eigen::Vector3d(10.0, 20.0, 5.0)).norm(), 1e-3);
}

TEST(LasTasks, ImportIntoLocalFrameChunkAppliesTheInverseTransform) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Local");
    document.set_active_chunk_id(chunk.id());
    Transform t = Transform::Identity();
    const double angle = 0.5;
    Eigen::Matrix3d rotation;
    rotation << std::cos(angle), -std::sin(angle), 0.0, std::sin(angle), std::cos(angle), 0.0,
        0.0, 0.0, 1.0;
    t.block<3, 3>(0, 0) = 2.0 * rotation;
    t.block<3, 1>(0, 3) = Eigen::Vector3d(1000.0, 2000.0, 30.0);
    chunk.transform() = t;
    ASSERT_FALSE(chunk.coordinate_system().is_set());

    PointCloud file;
    for (const Eigen::Vector3d& p : local_samples()) {
        file.points.push_back(t.block<3, 3>(0, 0) * p + t.block<3, 1>(0, 3));
    }
    TempFile las(".las");
    LasWriteOptions options;
    for (int a = 0; a < 3; ++a) {
        options.scale[a] = 1e-6;
    }
    write_las(las.path(), file, options);
    ASSERT_NO_THROW(run(document, "ImportPointCloud", {{"path", ParamValue{las.path()}}}));
    const std::vector<Eigen::Vector3d> want = local_samples();
    const PointCloud& imported = chunk.point_cloud();
    ASSERT_EQ(imported.points.size(), want.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
        EXPECT_LE((imported.points[i] - want[i]).norm(), 1e-5) << i;
    }
}

TEST(LasTasks, ImportWithoutGeoreferenceKeepsFileCoordinates) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Unaligned");
    document.set_active_chunk_id(chunk.id());
    TempFile las(".las");
    write_las(las.path(), tiny_cloud());
    ASSERT_NO_THROW(run(document, "ImportPointCloud", {{"path", ParamValue{las.path()}}}));
    EXPECT_NEAR(chunk.point_cloud().points[0].x(), 500000.0, 1e-3);
}

TEST(LasTasks, LaserScanFlagIsRejected) {
    Document document = document_with_cloud(tiny_cloud());
    TempFile las(".las");
    write_las(las.path(), tiny_cloud());
    EXPECT_THROW(run(document, "ImportPointCloud",
                     {{"path", ParamValue{las.path()}}, {"use_as_laser_scans", ParamValue{true}}}),
                 ValueError);
}

}  // namespace
}  // namespace alphashape
