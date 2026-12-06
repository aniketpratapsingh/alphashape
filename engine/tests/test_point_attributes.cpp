// Point-cloud attributes: the LAS class code sets, attribute validation, and the
// APC1 / APC2 point-cloud sidecar.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/io/sidecars.hpp"
#include "model/cloud/point_attributes.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

namespace sc = docxml::sidecar;

PointCloud make_cloud(std::size_t n, unsigned mask) {
    PointCloud c;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(i);
        c.points.emplace_back(v, v * 2.0 + 0.5, -v);
        if ((mask & 1U) != 0) {
            c.normals.emplace_back(0.0F, 0.0F, 1.0F);
        }
        if ((mask & 2U) != 0) {
            c.colours.insert(c.colours.end(), {static_cast<std::uint8_t>(i),
                                               static_cast<std::uint8_t>(i + 1),
                                               static_cast<std::uint8_t>(i + 2)});
        }
        if ((mask & 4U) != 0) {
            c.confidence.push_back(static_cast<float>(i) * 0.25F);
        }
        if ((mask & 8U) != 0) {
            c.classes.push_back(static_cast<std::uint8_t>(i % kPointClassCount));
        }
        if ((mask & 16U) != 0) {
            c.selected.push_back(static_cast<std::uint8_t>(i % 2));
        }
        if ((mask & 32U) != 0) {
            c.source_camera.push_back(static_cast<std::int32_t>(i) - 1);
        }
    }
    return c;
}

TEST(PointAttributes, LasMappingRoundTrip) {
    for (const LasVersion version : {LasVersion::V1_2, LasVersion::V1_4}) {
        for (std::size_t i = 0; i < kPointClassCount; ++i) {
            const PointClass c = static_cast<PointClass>(i);
            const std::uint8_t code = to_las_class(c, version);
            const auto back = from_las_class(code, version);
            ASSERT_TRUE(back.has_value()) << i;
            const bool lossy = version == LasVersion::V1_2 &&
                               (c == PointClass::Car || c == PointClass::Manmade);
            EXPECT_EQ(*back, lossy ? PointClass::Unclassified : c) << i;
            const auto parsed = parse_point_class(to_string(c));
            ASSERT_TRUE(parsed.has_value());
            EXPECT_EQ(*parsed, c);
        }
    }
    EXPECT_EQ(to_las_class(PointClass::Created, LasVersion::V1_4), 0);
    EXPECT_EQ(to_las_class(PointClass::Unclassified, LasVersion::V1_4), 1);
    EXPECT_EQ(*from_las_class(0, LasVersion::V1_4), PointClass::Created);
    EXPECT_EQ(*from_las_class(1, LasVersion::V1_4), PointClass::Unclassified);
    EXPECT_FALSE(from_las_class(64, LasVersion::V1_2).has_value());
    EXPECT_FALSE(from_las_class(200, LasVersion::V1_4).has_value());
    EXPECT_EQ(*parse_point_class("high vegetation"), PointClass::HighVegetation);
    EXPECT_EQ(*parse_point_class("2"), PointClass::Ground);
    EXPECT_FALSE(parse_point_class("bogus").has_value());
    EXPECT_FALSE(parse_point_class("18").has_value());
}

TEST(PointAttributes, InvalidAttributeSizeRejected) {
    PointCloud c = make_cloud(4, 63);
    EXPECT_NO_THROW(cloud::validate_attributes(c));
    EXPECT_NO_THROW(cloud::validate_attributes(PointCloud{}));
    c.classes.pop_back();
    EXPECT_THROW(cloud::validate_attributes(c), ValueError);
    c = make_cloud(4, 63);
    c.selected.push_back(1);
    EXPECT_THROW(cloud::validate_attributes(c), ValueError);
    c = make_cloud(4, 63);
    c.source_camera.clear();
    c.source_camera.push_back(3);
    EXPECT_THROW(cloud::validate_attributes(c), ValueError);
    EXPECT_THROW(sc::encode_point_cloud(c), ValueError);
}

TEST(PointAttributes, ClassesHashTracksContent) {
    const PointCloud a = make_cloud(5, 8);
    PointCloud b = a;
    EXPECT_EQ(cloud::compute_classes_hash(a), cloud::compute_classes_hash(b));
    b.classes[2] = 7;
    EXPECT_NE(cloud::compute_classes_hash(a), cloud::compute_classes_hash(b));
    b = a;
    b.classes.pop_back();
    EXPECT_NE(cloud::compute_classes_hash(a), cloud::compute_classes_hash(b));
}

TEST(ProjectRoundTrip, Apc2Flags) {
    for (unsigned mask = 0; mask < 64; ++mask) {
        for (const std::size_t n : {std::size_t{0}, std::size_t{3}}) {
            const PointCloud want = make_cloud(n, mask);
            const std::vector<std::uint8_t> bytes = sc::encode_point_cloud(want);
            const bool has_new = (mask & 56U) != 0 && n > 0;
            // A zero-point cloud carries no attribute vectors at all.
            EXPECT_EQ(bytes[3], has_new ? '2' : '1') << mask << " " << n;
            EXPECT_EQ(sc::decode_point_cloud(bytes), want) << mask << " " << n;
        }
    }
}

TEST(ProjectRoundTrip, CloudWithoutNewAttributesWritesApc1) {
    const PointCloud c = make_cloud(2, 7);
    const std::vector<std::uint8_t> bytes = sc::encode_point_cloud(c);
    ASSERT_GE(bytes.size(), 9U);
    EXPECT_EQ(bytes[0], 'A');
    EXPECT_EQ(bytes[3], '1');
    // magic 4 + count 4 + flags 1 + 2*24 positions + 2*12 normals + 2*3 colours + 2*4 conf.
    EXPECT_EQ(bytes.size(), 4U + 4U + 1U + 48U + 24U + 6U + 8U);
    EXPECT_EQ(bytes[8], 7);
}

TEST(ProjectRoundTrip, Apc1Compatibility) {
    // One point (1, 2, 3) with colours (10, 20, 30), as the original APC1 encoder
    // wrote it: little-endian f64.
    const std::vector<std::uint8_t> golden = {
        'A', 'P', 'C', '1', 1, 0, 0, 0, 0x02,
        0, 0, 0, 0, 0, 0, 0xF0, 0x3F,  // 1.0
        0, 0, 0, 0, 0, 0, 0x00, 0x40,  // 2.0
        0, 0, 0, 0, 0, 0, 0x08, 0x40,  // 3.0
        10, 20, 30,
    };
    const PointCloud got = sc::decode_point_cloud(golden);
    ASSERT_EQ(got.points.size(), 1U);
    EXPECT_EQ(got.points[0], Eigen::Vector3d(1.0, 2.0, 3.0));
    EXPECT_EQ(got.colours, (std::vector<std::uint8_t>{10, 20, 30}));
    EXPECT_TRUE(got.normals.empty());
    EXPECT_TRUE(got.classes.empty());
    EXPECT_TRUE(got.selected.empty());
    EXPECT_TRUE(got.source_camera.empty());
    EXPECT_EQ(sc::encode_point_cloud(got), golden);

    // APC1 must reject the APC2-only flag bits.
    std::vector<std::uint8_t> bad = golden;
    bad[8] = 0x0A;
    EXPECT_THROW(sc::decode_point_cloud(bad), ProjectIOError);
}

TEST(ProjectRoundTrip, Apc2TruncatedRejected) {
    std::vector<std::uint8_t> bytes = sc::encode_point_cloud(make_cloud(3, 56));
    bytes.pop_back();
    EXPECT_THROW(sc::decode_point_cloud(bytes), ProjectIOError);
}

TEST(ProjectRoundTrip, Apc2LargeCloudTiming) {
    const std::size_t n = 1000000;  // scaled down from the 10 M target to keep CI cheap
    PointCloud c;
    c.points.assign(n, Eigen::Vector3d(1.0, 2.0, 3.0));
    c.classes.assign(n, 2);
    c.selected.assign(n, 1);
    c.source_camera.assign(n, 7);
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<std::uint8_t> bytes = sc::encode_point_cloud(c);
    const auto t1 = std::chrono::steady_clock::now();
    const PointCloud back = sc::decode_point_cloud(bytes);
    const auto t2 = std::chrono::steady_clock::now();
    EXPECT_EQ(back.source_camera.size(), n);
    EXPECT_EQ(back.classes, c.classes);
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(std::chrono::duration<double>(t1 - t0).count(), 1.0);
        EXPECT_LT(std::chrono::duration<double>(t2 - t1).count(), 1.0);
    }
}

}  // namespace
}  // namespace alphashape
