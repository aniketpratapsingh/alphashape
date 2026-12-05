// Tests for camera-pair preselection: exhaustive, sequential, GPS reference,
// and the generic low-resolution prematch.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/match/preselection.hpp"
#include "perf_gate.hpp"

namespace alphashape::match {
namespace {

using Pair = CameraPair;

bool contains(const std::vector<Pair>& pairs, std::int32_t a, std::int32_t b) {
    const Pair want = a < b ? Pair{a, b} : Pair{b, a};
    return std::find(pairs.begin(), pairs.end(), want) != pairs.end();
}

/// Every pair has a<b, the list is strictly increasing (hence sorted and free of
/// duplicates).
bool sorted_unique(const std::vector<Pair>& pairs) {
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        if (pairs[i].a >= pairs[i].b) return false;
        if (i > 0) {
            const bool greater = pairs[i].a > pairs[i - 1].a ||
                                 (pairs[i].a == pairs[i - 1].a && pairs[i].b > pairs[i - 1].b);
            if (!greater) return false;
        }
    }
    return true;
}

// --------------------------------------------------------------------------

TEST(PreselectionExhaustive, CountAndContent) {
    const std::vector<std::int32_t> ids{4, 1, 9, 2};
    const std::vector<Pair> pairs = exhaustive_pairs(ids);
    EXPECT_EQ(pairs.size(), 6U);  // 4*3/2
    EXPECT_TRUE(sorted_unique(pairs));
    EXPECT_TRUE(contains(pairs, 1, 2));
    EXPECT_TRUE(contains(pairs, 1, 4));
    EXPECT_TRUE(contains(pairs, 1, 9));
    EXPECT_TRUE(contains(pairs, 2, 4));
    EXPECT_TRUE(contains(pairs, 2, 9));
    EXPECT_TRUE(contains(pairs, 4, 9));

    EXPECT_TRUE(exhaustive_pairs({}).empty());
    EXPECT_TRUE(exhaustive_pairs({7}).empty());
}

TEST(PreselectionSequential, Window) {
    const std::vector<std::int32_t> ids{10, 20, 30, 40, 50};
    const std::vector<Pair> pairs = sequential_pairs(ids, 2);
    EXPECT_EQ(pairs.size(), 7U);  // (0,1)(0,2)(1,2)(1,3)(2,3)(2,4)(3,4)
    EXPECT_TRUE(sorted_unique(pairs));
    EXPECT_TRUE(contains(pairs, 10, 20));
    EXPECT_TRUE(contains(pairs, 10, 30));
    EXPECT_TRUE(contains(pairs, 20, 30));
    EXPECT_TRUE(contains(pairs, 20, 40));
    EXPECT_TRUE(contains(pairs, 30, 40));
    EXPECT_TRUE(contains(pairs, 30, 50));
    EXPECT_TRUE(contains(pairs, 40, 50));
    EXPECT_FALSE(contains(pairs, 10, 40));

    // A window >= n collapses to the exhaustive set.
    EXPECT_EQ(sequential_pairs(ids, 99).size(), 10U);
}

TEST(PreselectionReference, GridNeighbours) {
    // A 3x3 grid at ~latitude 45, spacing ~10 m. Longitude degrees shrink with
    // cos(lat); at 45 degrees, 10 m is about 1.28e-4 deg in longitude.
    const double lat0 = 45.0;
    const double dlat = 10.0 / 111320.0;                       // ~9e-5 deg
    const double dlon = 10.0 / (111320.0 * std::cos(lat0 * 3.14159265358979323846 / 180.0));

    std::vector<std::pair<std::int32_t, Eigen::Vector3d>> locations;
    std::int32_t id = 0;
    // Row-major grid indices 0..8; store the grid coordinates so we can state
    // expected neighbours explicitly.
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            const double lon = col * dlon;
            const double lat = lat0 + row * dlat;
            locations.emplace_back(id, Eigen::Vector3d(lon, lat, 100.0));
            ++id;
        }
    }

    const std::vector<Pair> pairs = reference_pairs(locations, {}, 2);
    EXPECT_TRUE(sorted_unique(pairs));

    // Grid id = row*3 + col. The centre (4) has four orthogonal neighbours at
    // ~10 m: 1 and 7 vertically, 3 and 5 horizontally. The equirectangular
    // projection scales longitude by cos(lat0) using the centroid latitude, which
    // is slightly north of the centre row, so the two horizontal neighbours are
    // marginally nearer (~16 micrometres); with neighbors=2 they are the picks.
    EXPECT_TRUE(contains(pairs, 4, 3));
    EXPECT_TRUE(contains(pairs, 4, 5));
    // The far corner (8) is never any node's nearest.
    EXPECT_FALSE(contains(pairs, 0, 8));
    EXPECT_FALSE(contains(pairs, 4, 8));
    // Corner (0)'s two nearest are its orthogonal neighbours 1 and 3.
    EXPECT_TRUE(contains(pairs, 0, 1));
    EXPECT_TRUE(contains(pairs, 0, 3));
}

TEST(PreselectionReference, NaNAltitudeUsesHorizontal) {
    // Cameras 2 and 3 have unknown (NaN) altitude; camera 1 has a large known
    // altitude. Under the horizontal-only fallback the pair (1,3) is produced
    // (camera 3's nearest is camera 1, tied with 2 and broken by index).
    // If altitude were instead treated as 0, camera 3's nearest would be 2 and
    // (2,3), not (1,3), would appear. So this pins the documented rule.
    std::vector<std::pair<std::int32_t, Eigen::Vector3d>> locations;
    locations.emplace_back(1, Eigen::Vector3d(0.0, 45.0, 1000.0));
    locations.emplace_back(2, Eigen::Vector3d(0.0, 45.0, std::numeric_limits<double>::quiet_NaN()));
    locations.emplace_back(3, Eigen::Vector3d(0.001, 45.0, std::numeric_limits<double>::quiet_NaN()));

    const std::vector<Pair> pairs = reference_pairs(locations, {}, 1);
    EXPECT_TRUE(contains(pairs, 1, 2));   // 0 m horizontally between 1 and 2
    EXPECT_TRUE(contains(pairs, 1, 3));   // 3's nearest is 1 (78 m, index tie)
    EXPECT_FALSE(contains(pairs, 2, 3));
}

TEST(PreselectionReference, UnreferencedPairsWithEveryone) {
    std::vector<std::pair<std::int32_t, Eigen::Vector3d>> locations;
    locations.emplace_back(1, Eigen::Vector3d(0.0, 45.0, 10.0));
    locations.emplace_back(2, Eigen::Vector3d(0.001, 45.0, 10.0));
    locations.emplace_back(3, Eigen::Vector3d(5.0, 45.0, 10.0));

    const std::vector<std::int32_t> unreferenced{9};
    const std::vector<Pair> pairs = reference_pairs(locations, unreferenced, 1);
    // The unreferenced camera links to all three referenced ones.
    EXPECT_TRUE(contains(pairs, 9, 1));
    EXPECT_TRUE(contains(pairs, 9, 2));
    EXPECT_TRUE(contains(pairs, 9, 3));
    EXPECT_TRUE(sorted_unique(pairs));
}

TEST(PreselectionInvalid, Throws) {
    EXPECT_THROW(sequential_pairs({1, 2}, 0), ValueError);
    EXPECT_THROW(sequential_pairs({1, 2}, -3), ValueError);
    EXPECT_THROW(reference_pairs({}, {}, 0), ValueError);
    EXPECT_THROW(exhaustive_pairs({1, 1}), ValueError);
    EXPECT_THROW(sequential_pairs({1, 1}, 1), ValueError);
}

TEST(PreselectionGeneric, KeepsSharedDropsDisjoint) {
    // Three images with 60 keypoints each. {0,1} share many descriptors (1 gets
    // 0's descriptors with light bit flips); {0,2} share none (2 is random).
    std::mt19937 rng(123U);
    constexpr int kCount = 60;
    auto random_set = [&rng](std::int32_t camera_id) {
        KeypointSet set;
        set.camera_id = camera_id;
        for (int i = 0; i < kCount; ++i) {
            Keypoint keypoint;
            keypoint.scale = 1.0F + static_cast<float>(i % 5);
            set.keypoints.push_back(keypoint);
            Descriptor descriptor;
            for (std::uint8_t& byte : descriptor.bytes) {
                byte = static_cast<std::uint8_t>(rng() & 0xFFU);
            }
            set.descriptors.push_back(descriptor);
        }
        return set;
    };

    std::vector<KeypointSet> sets;
    sets.push_back(random_set(0));
    KeypointSet one = random_set(1);
    KeypointSet two = random_set(2);
    // Make 1 share 0's descriptors with a few flips.
    for (int i = 0; i < kCount; ++i) {
        one.descriptors[static_cast<std::size_t>(i)] = sets[0].descriptors[static_cast<std::size_t>(i)];
        one.descriptors[static_cast<std::size_t>(i)].bytes[0] ^= 0x01U;
    }
    sets.push_back(std::move(one));
    sets.push_back(std::move(two));

    const std::vector<Pair> candidates{exhaustive_pairs({0, 1, 2})};
    const GenericOptions options;
    const std::vector<Pair> pairs = generic_pairs(sets, candidates, options);

    EXPECT_TRUE(contains(pairs, 0, 1));    // shared descriptors -> kept
    EXPECT_FALSE(contains(pairs, 0, 2));   // disjoint -> dropped by min_score
    EXPECT_FALSE(contains(pairs, 1, 2));
    EXPECT_TRUE(sorted_unique(pairs));
}

TEST(PreselectionGeneric, MissingKeypointSetContributesNothing) {
    std::mt19937 rng(321U);
    std::vector<KeypointSet> sets;
    KeypointSet one;
    one.camera_id = 1;
    for (int i = 0; i < 40; ++i) {
        one.keypoints.push_back(Keypoint{});
        Descriptor descriptor;
        for (std::uint8_t& byte : descriptor.bytes) byte = static_cast<std::uint8_t>(rng() & 0xFFU);
        one.descriptors.push_back(descriptor);
    }
    sets.push_back(one);

    // Camera 5 has no keypoint set.
    const std::vector<Pair> candidates{{1, 5}};
    const std::vector<Pair> pairs = generic_pairs(sets, candidates, GenericOptions{});
    EXPECT_TRUE(pairs.empty());
}

// --------------------------------------------------------------------------
// Preselection completion: generic levels, reference cones, estimated mode.

namespace {

KeypointSet random_keypoint_set(std::int32_t camera_id, int count, std::mt19937& rng) {
    KeypointSet set;
    set.camera_id = camera_id;
    for (int i = 0; i < count; ++i) {
        Keypoint keypoint;
        keypoint.scale = 1.0F + static_cast<float>(i % 5);
        set.keypoints.push_back(keypoint);
        Descriptor descriptor;
        for (std::uint8_t& byte : descriptor.bytes) {
            byte = static_cast<std::uint8_t>(rng() & 0xFFU);
        }
        set.descriptors.push_back(descriptor);
    }
    return set;
}

/// A rows x cols drone grid, `spacing` apart, at altitude 100, ids row*cols+col.
std::vector<PlacedCamera> drone_grid(int rows, int cols, double spacing) {
    std::vector<PlacedCamera> cameras;
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            PlacedCamera camera;
            camera.id = row * cols + col;
            camera.position = Eigen::Vector3d(col * spacing, row * spacing, 100.0);
            cameras.push_back(camera);
        }
    }
    return cameras;
}

double distance_between(const std::vector<PlacedCamera>& cameras, std::int32_t a, std::int32_t b) {
    return (cameras[static_cast<std::size_t>(a)].position -
            cameras[static_cast<std::size_t>(b)].position)
        .norm();
}

}  // namespace

TEST(Preselection, GenericLevelShrinks) {
    // Cameras 0 and 1 share descriptors (light bit flips); camera 2 is random.
    std::mt19937 rng(777U);
    constexpr int kCount = 300;
    std::vector<KeypointSet> sets;
    sets.push_back(random_keypoint_set(0, kCount, rng));
    KeypointSet one = random_keypoint_set(1, kCount, rng);
    for (std::size_t i = 0; i < static_cast<std::size_t>(kCount); ++i) {
        one.descriptors[i] = sets[0].descriptors[i];
        one.descriptors[i].bytes[0] ^= 0x01U;
    }
    sets.push_back(std::move(one));
    sets.push_back(random_keypoint_set(2, kCount, rng));

    GenericOptions level0;
    level0.level = 0;
    level0.pairs_per_image = 100;
    GenericOptions level1 = level0;
    level1.level = 1;
    GenericOptions level2 = level0;
    level2.level = 2;

    const std::size_t all = static_cast<std::size_t>(kCount);
    EXPECT_EQ(coarse_keypoint_count(all, level0), all);
    EXPECT_LE(static_cast<double>(coarse_keypoint_count(all, level1)),
              0.35 * static_cast<double>(all));
    EXPECT_EQ(coarse_keypoint_count(all, level1), 100U);
    EXPECT_EQ(coarse_keypoint_count(all, level2), 50U);
    GenericOptions reduced = level1;
    reduced.reduce = 2;
    EXPECT_EQ(coarse_keypoint_count(all, reduced), 50U);
    // The default (legacy) mode is the plain keypoint cap.
    EXPECT_EQ(coarse_keypoint_count(5000, GenericOptions{}), 1000U);
    EXPECT_EQ(coarse_keypoint_count(300, GenericOptions{}), 300U);

    GenericOptions bad_level;
    bad_level.level = 3;
    EXPECT_THROW(coarse_keypoint_count(10, bad_level), ValueError);
    GenericOptions bad_reduce;
    bad_reduce.reduce = 0;
    EXPECT_THROW(coarse_keypoint_count(10, bad_reduce), ValueError);

    const std::vector<Pair> candidates = exhaustive_pairs({0, 1, 2});
    const std::vector<Pair> at0 = generic_pairs(sets, candidates, level0);
    const std::vector<Pair> at1 = generic_pairs(sets, candidates, level1);
    for (const Pair& pair : at1) {
        EXPECT_TRUE(contains(at0, pair.a, pair.b)) << pair.a << "," << pair.b;
    }
    EXPECT_TRUE(contains(at0, 0, 1));
    EXPECT_TRUE(contains(at1, 0, 1));
    EXPECT_FALSE(contains(at1, 0, 2));
}

TEST(Preselection, ReferenceCone) {
    const std::vector<PlacedCamera> grid = drone_grid(10, 10, 20.0);

    ReferenceOptions open_options;
    open_options.neighbors = 20;
    const std::vector<Pair> open = reference_pairs(grid, {}, open_options);
    EXPECT_TRUE(contains(open, 0, 2));  // 40 m apart: a plain neighbour

    // Cone of 1.5 x 20 m = 30 m: orthogonal (20 m) and diagonal (28.3 m) only.
    ReferenceOptions cone = open_options;
    cone.capture_distance_m = 20.0;
    cone.cone_factor = 1.5;
    const std::vector<Pair> pairs = reference_pairs(grid, {}, cone);
    EXPECT_TRUE(sorted_unique(pairs));
    EXPECT_TRUE(contains(pairs, 0, 1));
    EXPECT_TRUE(contains(pairs, 0, 11));  // diagonal
    EXPECT_FALSE(contains(pairs, 0, 2));  // outside the cone
    EXPECT_FALSE(contains(pairs, 0, 22));
    for (const Pair& pair : pairs) {
        EXPECT_LE(distance_between(grid, pair.a, pair.b), 30.0 + 1e-9);
    }
    for (const PlacedCamera& camera : grid) {
        const bool has_neighbour =
            std::any_of(pairs.begin(), pairs.end(), [&camera](const Pair& pair) {
                return pair.a == camera.id || pair.b == camera.id;
            });
        EXPECT_TRUE(has_neighbour) << "camera " << camera.id << " has no partner";
    }
    // Interior camera: 8 cone neighbours; corner: 3.
    int partners_of_55 = 0;
    int partners_of_0 = 0;
    for (const Pair& pair : pairs) {
        if (pair.a == 55 || pair.b == 55) ++partners_of_55;
        if (pair.a == 0 || pair.b == 0) ++partners_of_0;
    }
    EXPECT_EQ(partners_of_55, 8);
    EXPECT_EQ(partners_of_0, 3);

    // Auto capture distance (median nearest-camera spacing = 20 m) gives the
    // same pairs as stating it.
    ReferenceOptions automatic = cone;
    automatic.capture_distance_m = 0.0;
    EXPECT_NEAR(auto_capture_distance(grid), 20.0, 1e-9);
    EXPECT_EQ(reference_pairs(grid, {}, automatic), pairs);

    // Same cone through the geodetic overload: a 3x3 grid at 45 N, ~10 m apart.
    const double dlat = 10.0 / 111195.08;
    const double dlon = dlat / std::cos(45.0 * 3.14159265358979323846 / 180.0);
    std::vector<std::pair<std::int32_t, Eigen::Vector3d>> locations;
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            locations.emplace_back(row * 3 + col,
                                   Eigen::Vector3d(col * dlon, 45.0 + row * dlat, 100.0));
        }
    }
    ReferenceOptions geo;
    geo.neighbors = 8;
    geo.capture_distance_m = 10.0;
    geo.cone_factor = 1.2;  // 12 m: diagonals (14.1 m) are out
    const std::vector<Pair> geo_pairs = reference_pairs(locations, {}, geo);
    EXPECT_TRUE(contains(geo_pairs, 0, 1));
    EXPECT_TRUE(contains(geo_pairs, 0, 3));
    EXPECT_FALSE(contains(geo_pairs, 0, 4));
    EXPECT_EQ(geo_pairs.size(), 12U);

    // Fallbacks: no positions at all, and a single camera.
    EXPECT_NEAR(auto_capture_distance({}), kDefaultCaptureDistanceM, 1e-12);
    EXPECT_NEAR(auto_capture_distance({grid[0]}), kDefaultCaptureDistanceM, 1e-12);
}

TEST(Preselection, EstimatedModeUsesAligned) {
    // Source mode with no GPS: every camera is unreferenced -> all pairs.
    // Estimated mode: the aligned centres drive neighbours.
    std::vector<PlacedCamera> aligned;
    std::vector<std::int32_t> ids;
    for (std::int32_t i = 0; i < 6; ++i) {
        Transform pose = Transform::Identity();
        const Eigen::Vector3d centre(30.0 * static_cast<double>(i), 0.0, 50.0);
        pose.block<3, 1>(0, 3) = -centre;
        PlacedCamera camera;
        camera.id = i;
        camera.position = camera_center(pose);
        camera.view_direction = camera_view_direction(pose);
        EXPECT_NEAR((camera.position - centre).norm(), 0.0, 1e-12);
        aligned.push_back(camera);
        ids.push_back(i);
    }

    const std::vector<Pair> source = reference_pairs(
        std::vector<std::pair<std::int32_t, Eigen::Vector3d>>{}, ids, ReferenceOptions{});
    EXPECT_EQ(source.size(), 15U);  // exhaustive

    ReferenceOptions options;
    options.neighbors = 1;
    const std::vector<Pair> estimated = reference_pairs(aligned, {}, options);
    EXPECT_LT(estimated.size(), source.size());
    EXPECT_TRUE(contains(estimated, 0, 1));
    EXPECT_FALSE(contains(estimated, 0, 5));
    // An unaligned camera is still paired with everything.
    const std::vector<Pair> with_unaligned = reference_pairs(aligned, {9}, options);
    for (std::int32_t i = 0; i < 6; ++i) {
        EXPECT_TRUE(contains(with_unaligned, 9, i));
    }

    // Pose conventions: a rotated camera, and a nadir (looking down) camera.
    Transform rotated = Transform::Identity();
    const Eigen::Matrix3d rotation =
        Eigen::AngleAxisd(0.7, Eigen::Vector3d(1.0, 2.0, 3.0).normalized()).toRotationMatrix();
    const Eigen::Vector3d centre(4.0, -5.0, 6.0);
    rotated.block<3, 3>(0, 0) = rotation;
    rotated.block<3, 1>(0, 3) = -(rotation * centre);
    EXPECT_NEAR((camera_center(rotated) - centre).norm(), 0.0, 1e-12);
    EXPECT_NEAR((camera_view_direction(rotated) - rotation.transpose() * Eigen::Vector3d::UnitZ())
                    .norm(),
                0.0, 1e-12);
    Transform nadir = Transform::Identity();
    nadir(1, 1) = -1.0;
    nadir(2, 2) = -1.0;
    EXPECT_NEAR(camera_view_direction(nadir).z(), -1.0, 1e-12);

    // View-angle test: camera 3 looks the opposite way, so it is dropped from
    // every pair once max_view_angle_deg applies.
    std::vector<PlacedCamera> turned = aligned;
    turned[3].view_direction = Eigen::Vector3d(0.0, 0.0, -1.0);
    ReferenceOptions angled;
    angled.neighbors = 5;
    angled.max_view_angle_deg = 60.0;
    const std::vector<Pair> filtered = reference_pairs(turned, {}, angled);
    for (std::int32_t i = 0; i < 6; ++i) {
        if (i != 3) {
            EXPECT_FALSE(contains(filtered, 3, i));
        }
    }
    EXPECT_TRUE(contains(filtered, 0, 1));
    // Without the angle test camera 3 is paired normally.
    ReferenceOptions no_angle;
    no_angle.neighbors = 5;
    EXPECT_TRUE(contains(reference_pairs(turned, {}, no_angle), 3, 4));
}

TEST(Preselection, IntersectionSemantics) {
    const std::vector<Pair> x{{0, 1}, {0, 2}, {1, 2}};
    const std::vector<Pair> y{{0, 2}, {1, 2}, {2, 3}};
    const std::vector<Pair> both = intersect_pairs(x, y);
    ASSERT_EQ(both.size(), 2U);
    EXPECT_TRUE(contains(both, 0, 2));
    EXPECT_TRUE(contains(both, 1, 2));
    EXPECT_TRUE(sorted_unique(both));
    EXPECT_EQ(intersect_pairs(y, x), both);
    EXPECT_TRUE(intersect_pairs(x, {}).empty());
    EXPECT_TRUE(intersect_pairs(x, {{5, 6}}).empty());
    // Intersecting with the exhaustive set changes nothing.
    EXPECT_EQ(intersect_pairs(exhaustive_pairs({0, 1, 2, 3}), y), y);

    // Generic and reference together: the generic result over the reference
    // candidates equals the generic-only result intersected with them.
    std::mt19937 rng(99U);
    std::vector<KeypointSet> sets;
    sets.push_back(random_keypoint_set(0, 60, rng));
    for (std::int32_t id = 1; id <= 3; ++id) {
        KeypointSet shared = random_keypoint_set(id, 60, rng);
        shared.descriptors = sets[0].descriptors;
        for (Descriptor& d : shared.descriptors) d.bytes[0] ^= static_cast<std::uint8_t>(id);
        sets.push_back(std::move(shared));
    }
    const std::vector<Pair> generic_only =
        generic_pairs(sets, exhaustive_pairs({0, 1, 2, 3}), GenericOptions{});
    const std::vector<Pair> reference_set = sequential_pairs({0, 1, 2, 3}, 1);
    const std::vector<Pair> combined = generic_pairs(sets, reference_set, GenericOptions{});
    EXPECT_EQ(combined, intersect_pairs(generic_only, reference_set));
}

TEST(Preselection, ExhaustiveWarnsAbove200) {
    std::vector<std::string> warnings;
    Log::set_sink([&warnings](LogLevel level, const std::string& message) {
        if (level == LogLevel::Warn) warnings.push_back(message);
    });
    const LogLevel previous = Log::level();
    Log::set_level(LogLevel::Warn);

    std::vector<std::int32_t> ids(200);
    for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<std::int32_t>(i);
    EXPECT_EQ(unfiltered_pairs(ids).size(), 200U * 199U / 2U);
    EXPECT_TRUE(warnings.empty());

    ids.push_back(200);
    EXPECT_EQ(unfiltered_pairs(ids).size(), 201U * 200U / 2U);
    EXPECT_EQ(warnings.size(), 1U);

    Log::set_level(previous);
    Log::set_sink({});
}

TEST(Preselection, DefaultsUnchanged) {
    // Six cameras on a north-south line, 10 m apart, two neighbours each: the
    // pair set the plain nearest-neighbour rule has always produced.
    const double dlat = 10.0 / 111195.08;
    std::vector<std::pair<std::int32_t, Eigen::Vector3d>> locations;
    for (std::int32_t i = 0; i < 6; ++i) {
        locations.emplace_back(i, Eigen::Vector3d(8.0, 47.0 + i * dlat, 50.0));
    }
    const std::vector<Pair> expected{{0, 1}, {0, 2}, {1, 2}, {2, 3}, {3, 4}, {3, 5}, {4, 5}};
    EXPECT_EQ(reference_pairs(locations, {}, 2), expected);
    ReferenceOptions defaults;
    defaults.neighbors = 2;
    EXPECT_EQ(reference_pairs(locations, {}, defaults), expected);

    // Default generic options keep the legacy prematch set.
    const GenericOptions generic;
    EXPECT_EQ(generic.level, -1);
    EXPECT_EQ(generic.reduce, 1);
    EXPECT_EQ(coarse_keypoint_count(1000, generic), 1000U);
    EXPECT_EQ(coarse_keypoint_count(40000, generic), 1000U);

    // And the generic prematch with default options still keeps 0-1, not 0-2.
    std::mt19937 rng(4242U);
    std::vector<KeypointSet> sets;
    sets.push_back(random_keypoint_set(0, 60, rng));
    KeypointSet twin = random_keypoint_set(1, 60, rng);
    twin.descriptors = sets[0].descriptors;
    sets.push_back(std::move(twin));
    sets.push_back(random_keypoint_set(2, 60, rng));
    const std::vector<Pair> pairs = generic_pairs(sets, exhaustive_pairs({0, 1, 2}), generic);
    EXPECT_EQ(pairs, (std::vector<Pair>{{0, 1}}));
}

TEST(Preselection, ThousandCamerasIsFast) {
    const std::vector<PlacedCamera> grid = drone_grid(25, 40, 20.0);  // 1000 cameras
    ReferenceOptions options;
    options.neighbors = 20;
    options.cone_factor = 3.0;  // capture distance auto
    const auto begin = std::chrono::steady_clock::now();
    const std::vector<Pair> pairs = reference_pairs(grid, {}, options);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    std::cout << "[Preselection] 1000 cameras: " << pairs.size() << " pairs in " << seconds
              << " s\n";
    EXPECT_FALSE(pairs.empty());
#if defined(NDEBUG) && !defined(ALPHASHAPE_SANITIZED_BUILD)
    if (test::perf_asserts_enabled()) {
        EXPECT_LE(seconds, 2.0);
    }
#endif
}

}  // namespace
}  // namespace alphashape::match
