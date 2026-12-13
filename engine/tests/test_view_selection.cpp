// Tests for stereo view selection (Milestone 6): per-camera neighbour
// selection plus the observed depth band, built on synthetic chunks.
#include "common/algorithm/stereo/view_selection.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"
#include "test_rng_helpers.hpp"

namespace alphashape::stereo {
namespace {

constexpr double kPi = 3.14159265358979323846;

using Vec3 = Eigen::Vector3d;

/// A world->camera pose whose camera frame looks at `target` from `centre`.
/// Row 2 of R is the forward axis, so a point X is "in front" iff its camera
/// Z coordinate is positive.
Eigen::Matrix4d look_at_pose(const Vec3& centre, const Vec3& target) {
    const Vec3 forward = (target - centre).normalized();
    Vec3 up = Vec3::UnitZ();
    if (std::abs(forward.dot(up)) > 0.99) {
        up = Vec3::UnitY();
    }
    const Vec3 right = forward.cross(up).normalized();
    const Vec3 down = forward.cross(right);

    Eigen::Matrix3d r;
    r.row(0) = right.transpose();
    r.row(1) = down.transpose();
    r.row(2) = forward.transpose();

    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    pose.topLeftCorner<3, 3>() = r;
    pose.topRightCorner<3, 1>() = -r * centre;
    return pose;
}

Vec3 camera_centre_of(const Camera& camera) {
    const Eigen::Matrix3d r = camera.pose.topLeftCorner<3, 3>();
    const Vec3 t = camera.pose.topRightCorner<3, 1>();
    return -r.transpose() * t;
}

/// A synthetic rig: cameras on an arc in the XY plane at `radius`, all looking
/// at the origin, plus a deterministic cloud of points near the origin that
/// every camera which sees them in front (camera Z > 0) observes.
struct ArcScene {
    Chunk chunk;
    std::vector<std::int32_t> ids;   // chunk camera order
    std::vector<double> angles_deg;
};

ArcScene make_arc_scene(const std::vector<double>& angles_deg, double radius,
                        int n_points, std::uint64_t seed) {
    ArcScene scene;
    scene.angles_deg = angles_deg;
    const Vec3 target = Vec3::Zero();

    for (std::size_t k = 0; k < angles_deg.size(); ++k) {
        const double a = angles_deg[k] * kPi / 180.0;
        const Vec3 centre(radius * std::cos(a), radius * std::sin(a), 0.0);
        Camera camera;
        camera.id = static_cast<std::int32_t>(k) + 1;
        camera.enabled = true;
        camera.pose = look_at_pose(centre, target);
        scene.chunk.cameras().push_back(camera);
        scene.ids.push_back(camera.id);
    }

    std::mt19937_64 rng(seed);
    // Portable draws, not std::distributions: those map engine bits to values
    // differently under libc++ and libstdc++ (TESTING.md, "Numeric consistency").
    const auto unit = [](std::mt19937_64& g) { return alphashape::rng::uniform_real(g, -1.0, 1.0); };
    std::vector<Camera>& cameras = scene.chunk.cameras();
    TiePoints& tie = scene.chunk.tie_points();
    for (int p = 0; p < n_points; ++p) {
        const Vec3 point = test_rng::draw3(rng, unit, unit, unit);
        Track track;
        track.point = point;
        for (std::size_t k = 0; k < cameras.size(); ++k) {
            const Eigen::Matrix3d r = cameras[k].pose.topLeftCorner<3, 3>();
            const Vec3 t = cameras[k].pose.topRightCorner<3, 1>();
            const Vec3 x_cam = r * point + t;
            if (x_cam.z() > 0.0) {
                track.observations.push_back(
                    Observation{cameras[k].id, static_cast<std::uint32_t>(p)});
            }
        }
        tie.tracks.push_back(std::move(track));
    }
    return scene;
}

const ViewNeighbourhood* find_neighbourhood(const std::vector<ViewNeighbourhood>& result,
                                            std::int32_t camera_id) {
    for (const ViewNeighbourhood& n : result) {
        if (n.camera_id == camera_id) {
            return &n;
        }
    }
    return nullptr;
}

// -- test cases -------------------------------------------------------------

TEST(ViewSelection, FindsSortedTruncatedNeighbours) {
    const ArcScene scene = make_arc_scene({0.0, 12.0, 24.0, 36.0, 48.0, 60.0}, 20.0, 300, 7);
    ViewSelectionOptions options;
    options.max_neighbors = 2;
    options.min_common_points = 10;

    const std::vector<ViewNeighbourhood> result = select_views(scene.chunk, options);
    ASSERT_FALSE(result.empty());

    // Output is in chunk camera order, one row per enabled camera with a
    // neighbour and a valid range.
    std::vector<std::int32_t> output_ids;
    for (const ViewNeighbourhood& n : result) {
        output_ids.push_back(n.camera_id);
    }
    EXPECT_TRUE(std::is_sorted(output_ids.begin(), output_ids.end()));

    const ViewNeighbourhood* first = find_neighbourhood(result, scene.ids[0]);
    ASSERT_NE(first, nullptr);
    ASSERT_EQ(first->neighbours.size(), 2U);          // truncated to max_neighbors
    ASSERT_EQ(first->scores.size(), first->neighbours.size());
    // Cameras 12/24/36 deg away are in-window; 48/60 are out. Top two by score,
    // ties broken by ascending id -> the two nearest.
    EXPECT_EQ(first->neighbours[0], scene.ids[1]);
    EXPECT_EQ(first->neighbours[1], scene.ids[2]);

    for (const ViewNeighbourhood& n : result) {
        for (std::size_t i = 0; i < n.neighbours.size(); ++i) {
            EXPECT_NE(n.neighbours[i], n.camera_id);            // no self
            EXPECT_NE(std::find(scene.ids.begin(), scene.ids.end(), n.neighbours[i]),
                      scene.ids.end());                          // valid id
            if (i > 0) {
                EXPECT_GE(n.scores[i - 1], n.scores[i]);         // non-increasing
            }
        }
        EXPECT_LT(n.depth_min, n.depth_max);
    }
}

TEST(ViewSelection, NearDuplicateCameraIsNotANeighbour) {
    // Camera 2 sits 0.5 deg from camera 1: baseline ~0.17 on a radius-20 arc, so
    // the triangulation angle at the cloud (~0.5 deg) is below the 2 deg floor.
    const ArcScene scene = make_arc_scene({0.0, 0.5, 12.0, 24.0}, 20.0, 50, 11);
    ViewSelectionOptions options;

    const std::vector<ViewNeighbourhood> result = select_views(scene.chunk, options);
    const std::int32_t twin_a = scene.ids[0];
    const std::int32_t twin_b = scene.ids[1];

    const ViewNeighbourhood* a = find_neighbourhood(result, twin_a);
    const ViewNeighbourhood* b = find_neighbourhood(result, twin_b);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    EXPECT_EQ(std::find(a->neighbours.begin(), a->neighbours.end(), twin_b), a->neighbours.end());
    EXPECT_EQ(std::find(b->neighbours.begin(), b->neighbours.end(), twin_a), b->neighbours.end());
}

TEST(ViewSelection, MinCommonPointsThresholdExcludesSparsePair) {
    const ArcScene scene = make_arc_scene({0.0, 20.0}, 20.0, 5, 13);

    ViewSelectionOptions strict;
    strict.min_common_points = 10;  // only 5 shared points -> pair excluded
    EXPECT_TRUE(select_views(scene.chunk, strict).empty());

    ViewSelectionOptions permissive;
    permissive.min_common_points = 5;  // 5 shared points meets the bar
    const std::vector<ViewNeighbourhood> result = select_views(scene.chunk, permissive);
    ASSERT_EQ(result.size(), 2U);
    EXPECT_EQ(result[0].neighbours.size(), 1U);
    EXPECT_EQ(result[0].neighbours[0], scene.ids[1]);
}

TEST(ViewSelection, DisabledCamerasAreNeitherOutputNorNeighbours) {
    ArcScene scene = make_arc_scene({0.0, 12.0, 24.0}, 20.0, 50, 17);
    scene.chunk.cameras()[1].enabled = false;  // middle camera, id scene.ids[1]
    const std::int32_t disabled = scene.ids[1];

    ViewSelectionOptions options;
    const std::vector<ViewNeighbourhood> result = select_views(scene.chunk, options);
    ASSERT_EQ(result.size(), 2U);
    for (const ViewNeighbourhood& n : result) {
        EXPECT_NE(n.camera_id, disabled);
        EXPECT_EQ(std::find(n.neighbours.begin(), n.neighbours.end(), disabled),
                  n.neighbours.end());
    }
}

TEST(ViewSelection, DepthBandContainsTheCloudAndIsPositive) {
    const ArcScene scene = make_arc_scene({0.0, 12.0, 24.0, 36.0}, 20.0, 300, 19);
    ViewSelectionOptions options;
    const std::vector<ViewNeighbourhood> result = select_views(scene.chunk, options);
    ASSERT_FALSE(result.empty());

    for (const ViewNeighbourhood& n : result) {
        EXPECT_GT(n.depth_min, 0.0);

        // Recompute this camera's observed depths exactly as the implementation
        // does, then confirm every in-band (2..98 percentile) depth sits strictly
        // inside the widened [depth_min, depth_max].
        const Camera* camera = nullptr;
        for (const Camera& c : scene.chunk.cameras()) {
            if (c.id == n.camera_id) {
                camera = &c;
            }
        }
        ASSERT_NE(camera, nullptr);
        const Vec3 centre = camera_centre_of(*camera);

        std::vector<double> depths;
        for (const Track& track : scene.chunk.tie_points().tracks) {
            if (!track.point.has_value()) {
                continue;
            }
            for (const Observation& observation : track.observations) {
                if (observation.camera_id == n.camera_id) {
                    depths.push_back((*track.point - centre).norm());
                }
            }
        }
        ASSERT_GE(depths.size(), 3U);
        std::sort(depths.begin(), depths.end());
        const std::size_t lo = static_cast<std::size_t>(
            std::llround(0.02 * static_cast<double>(depths.size() - 1)));
        const std::size_t hi = static_cast<std::size_t>(
            std::llround(0.98 * static_cast<double>(depths.size() - 1)));
        for (std::size_t i = lo; i <= hi; ++i) {
            EXPECT_LT(n.depth_min, depths[i]);
            EXPECT_LT(depths[i], n.depth_max);
        }
    }
}

TEST(ViewSelection, IsDeterministic) {
    const ArcScene scene = make_arc_scene({0.0, 12.0, 24.0, 36.0, 48.0}, 20.0, 300, 23);
    ViewSelectionOptions options;

    const std::vector<ViewNeighbourhood> a = select_views(scene.chunk, options);
    const std::vector<ViewNeighbourhood> b = select_views(scene.chunk, options);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(a[i].camera_id, b[i].camera_id);
        EXPECT_EQ(a[i].neighbours, b[i].neighbours);
        EXPECT_EQ(a[i].scores, b[i].scores);
        EXPECT_EQ(a[i].depth_min, b[i].depth_min);
        EXPECT_EQ(a[i].depth_max, b[i].depth_max);
    }
}

TEST(ViewSelection, InvalidOptionsThrow) {
    const ArcScene scene = make_arc_scene({0.0, 12.0}, 20.0, 20, 29);

    ViewSelectionOptions options;
    options.max_neighbors = 0;
    EXPECT_THROW(select_views(scene.chunk, options), ValueError);

    options = ViewSelectionOptions{};
    options.max_neighbors = 256;
    EXPECT_THROW(select_views(scene.chunk, options), ValueError);

    options = ViewSelectionOptions{};
    options.min_common_points = 0;
    EXPECT_THROW(select_views(scene.chunk, options), ValueError);

    options = ViewSelectionOptions{};
    options.min_angle_deg = 45.0;
    options.max_angle_deg = 45.0;
    EXPECT_THROW(select_views(scene.chunk, options), ValueError);

    options = ViewSelectionOptions{};
    options.min_angle_deg = -1.0;
    EXPECT_THROW(select_views(scene.chunk, options), ValueError);

    options = ViewSelectionOptions{};
    options.max_angle_deg = 200.0;
    EXPECT_THROW(select_views(scene.chunk, options), ValueError);
}

// -- spatial prefilter --------------------------------------------------------

/// Angles `count` cameras apart by `step_deg` on the standard arc.
std::vector<double> arc_angles(int count, double step_deg) {
    std::vector<double> angles;
    for (int k = 0; k < count; ++k) {
        angles.push_back(step_deg * k);
    }
    return angles;
}

std::map<std::int32_t, ViewNeighbourhood> by_camera(const std::vector<ViewNeighbourhood>& rows) {
    std::map<std::int32_t, ViewNeighbourhood> out;
    for (const ViewNeighbourhood& row : rows) {
        out.emplace(row.camera_id, row);
    }
    return out;
}

bool same_selection(const std::vector<ViewNeighbourhood>& a,
                    const std::vector<ViewNeighbourhood>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].camera_id != b[i].camera_id || a[i].neighbours != b[i].neighbours ||
            a[i].scores != b[i].scores || a[i].depth_min != b[i].depth_min ||
            a[i].depth_max != b[i].depth_max) {
            return false;
        }
    }
    return true;
}

TEST(ViewSelection, PrefilterAgrees) {
    // 31 cameras 3 degrees apart: each reference's other 30 cameras are exactly the
    // default candidate pool, so the narrowed path must keep the all-pairs set.
    const ArcScene scene = make_arc_scene(arc_angles(31, 3.0), 20.0, 400, 31);
    ViewSelectionOptions off;
    off.spatial_prefilter = SpatialPrefilter::Off;
    ViewSelectionOptions on;
    on.spatial_prefilter = SpatialPrefilter::On;

    const std::vector<ViewNeighbourhood> reference = select_views(scene.chunk, off);
    const std::vector<ViewNeighbourhood> narrowed = select_views(scene.chunk, on);
    ASSERT_FALSE(reference.empty());

    const auto narrowed_by_camera = by_camera(narrowed);
    std::size_t expected = 0;
    std::size_t retained = 0;
    for (const ViewNeighbourhood& row : reference) {
        const auto found = narrowed_by_camera.find(row.camera_id);
        ASSERT_NE(found, narrowed_by_camera.end());
        for (const std::int32_t id : row.neighbours) {
            ++expected;
            const std::vector<std::int32_t>& got = found->second.neighbours;
            if (std::find(got.begin(), got.end(), id) != got.end()) {
                ++retained;
            }
        }
    }
    const double percent = 100.0 * static_cast<double>(retained) / static_cast<double>(expected);
    std::printf("[prefilter-agreement] %zu of %zu neighbours retained (%.2f %%)\n", retained,
                expected, percent);
    EXPECT_GE(percent, 98.0);
}

TEST(ViewSelection, PrefilterAgreesWhereThePoolPrunes) {
    // 500 cameras on a spherical cap; each track is seen only by the cameras within
    // 12 degrees of a random direction on the cap (about 45 cameras), so a pair's score
    // falls with its separation and the default 30-camera pool really prunes.
    constexpr int kCameras = 500;
    constexpr int kTracks = 700;
    constexpr double kConeDeg = 12.0;
    Chunk chunk;
    std::vector<Vec3> directions;
    for (int k = 0; k < kCameras; ++k) {
        const double fraction = (static_cast<double>(k) + 0.5) / static_cast<double>(kCameras);
        const double polar = 40.0 * kPi / 180.0 * std::sqrt(fraction);
        const double azimuth = 2.399963229728653 * static_cast<double>(k);
        const Vec3 direction(std::sin(polar) * std::cos(azimuth), std::sin(polar) * std::sin(azimuth),
                             std::cos(polar));
        directions.push_back(direction);
        Camera camera;
        camera.id = k + 1;
        camera.enabled = true;
        camera.pose = look_at_pose(20.0 * direction, Vec3::Zero());
        chunk.cameras().push_back(camera);
    }
    std::mt19937_64 rng(131);
    const auto unit = [](std::mt19937_64& g) { return alphashape::rng::uniform_real(g, -1.0, 1.0); };
    const auto fraction01 = [](std::mt19937_64& g) { return alphashape::rng::uniform_real(g, 0.0, 1.0); };
    const double cone_cos = std::cos(kConeDeg * kPi / 180.0);
    for (int p = 0; p < kTracks; ++p) {
        const double polar = 40.0 * kPi / 180.0 * std::sqrt(fraction01(rng));
        const double azimuth = 2.0 * kPi * fraction01(rng);
        const Vec3 centre(std::sin(polar) * std::cos(azimuth), std::sin(polar) * std::sin(azimuth),
                          std::cos(polar));
        Track track;
        track.point = test_rng::draw3(rng, unit, unit, unit);
        for (int k = 0; k < kCameras; ++k) {
            if (directions[static_cast<std::size_t>(k)].dot(centre) >= cone_cos) {
                track.observations.push_back(Observation{k + 1, static_cast<std::uint32_t>(p)});
            }
        }
        chunk.tie_points().tracks.push_back(std::move(track));
    }

    ViewSelectionOptions off;
    off.spatial_prefilter = SpatialPrefilter::Off;
    ViewSelectionOptions on;
    on.spatial_prefilter = SpatialPrefilter::On;
    const std::map<std::int32_t, ViewNeighbourhood> exact = by_camera(select_views(chunk, off));
    const std::map<std::int32_t, ViewNeighbourhood> narrowed = by_camera(select_views(chunk, on));
    ASSERT_GT(exact.size(), 400U);

    // Per camera: an all-pairs neighbour scoring strictly above the cut-off (the
    // lowest score kept) must be in the narrowed set. Neighbours scoring exactly the
    // cut-off are interchangeable, so they count as matched up to the number of
    // cut-off-scoring neighbours the narrowed set holds.
    std::size_t expected = 0;
    std::size_t retained = 0;
    std::size_t reported = 0;
    for (const auto& [camera_id, row] : exact) {
        const double cutoff = row.scores.back();
        std::size_t tie_slots = 0;
        std::size_t kept_strict = 0;
        std::size_t strict = 0;
        const auto found = narrowed.find(camera_id);
        std::size_t narrowed_ties = 0;
        if (found != narrowed.end()) {
            for (const double score : found->second.scores) {
                narrowed_ties += score == cutoff ? 1U : 0U;
            }
        }
        for (std::size_t n = 0; n < row.neighbours.size(); ++n) {
            ++expected;
            if (row.scores[n] == cutoff) {
                ++tie_slots;
                continue;
            }
            ++strict;
            const bool present =
                found != narrowed.end() &&
                std::find(found->second.neighbours.begin(), found->second.neighbours.end(),
                          row.neighbours[n]) != found->second.neighbours.end();
            kept_strict += present ? 1U : 0U;
            if (!present && reported < 10) {
                ++reported;
                const Vec3 delta = 20.0 * (directions[static_cast<std::size_t>(camera_id - 1)] -
                                           directions[static_cast<std::size_t>(row.neighbours[n] - 1)]);
                std::printf("[prefilter-miss] camera %d lost neighbour %d (score %.0f, cutoff %.0f, "
                            "centre distance %.2f)\n",
                            camera_id, row.neighbours[n], row.scores[n], cutoff, delta.norm());
            }
        }
        retained += kept_strict + std::min(tie_slots, narrowed_ties);
        static_cast<void>(strict);
    }
    const double percent = 100.0 * static_cast<double>(retained) / static_cast<double>(expected);
    std::printf("[prefilter-pruned-agreement] %zu of %zu neighbour slots retained (%.2f %%), "
                "pool 30 of 499 cameras\n",
                retained, expected, percent);
    EXPECT_GE(percent, 98.0);
}

TEST(ViewSelection, PrefilterSpeed) {
    // 500 cameras on a spherical cap, every one observing every track: the all-pairs
    // path scores each track's 500 x 499 pairs, the narrowed path 30 candidates per
    // camera.
    constexpr int kCameras = 500;
    constexpr int kTracks = 160;
    Chunk chunk;
    for (int k = 0; k < kCameras; ++k) {
        // Fibonacci spiral over the cap of polar angle <= 40 degrees.
        const double fraction = (static_cast<double>(k) + 0.5) / static_cast<double>(kCameras);
        const double polar = 40.0 * kPi / 180.0 * std::sqrt(fraction);
        const double azimuth = 2.399963229728653 * static_cast<double>(k);
        const Vec3 centre = 20.0 * Vec3(std::sin(polar) * std::cos(azimuth),
                                        std::sin(polar) * std::sin(azimuth), std::cos(polar));
        Camera camera;
        camera.id = k + 1;
        camera.enabled = true;
        camera.pose = look_at_pose(centre, Vec3::Zero());
        chunk.cameras().push_back(camera);
    }
    std::mt19937_64 rng(97);
    const auto unit = [](std::mt19937_64& g) { return alphashape::rng::uniform_real(g, -1.0, 1.0); };
    for (int p = 0; p < kTracks; ++p) {
        Track track;
        track.point = test_rng::draw3(rng, unit, unit, unit);
        for (int k = 0; k < kCameras; ++k) {
            track.observations.push_back(
                Observation{k + 1, static_cast<std::uint32_t>(p)});
        }
        chunk.tie_points().tracks.push_back(std::move(track));
    }

    using Clock = std::chrono::steady_clock;
    ViewSelectionOptions on;
    on.spatial_prefilter = SpatialPrefilter::On;
    on.candidate_pool = 20;
    const auto on_start = Clock::now();
    const std::vector<ViewNeighbourhood> narrowed = select_views(chunk, on);
    const double on_seconds = std::chrono::duration<double>(Clock::now() - on_start).count();
    ASSERT_EQ(narrowed.size(), static_cast<std::size_t>(kCameras));
    for (const ViewNeighbourhood& row : narrowed) {
        EXPECT_EQ(row.neighbours.size(), static_cast<std::size_t>(on.max_neighbors));
    }

#ifdef ALPHASHAPE_SANITIZED_BUILD
    // Timing is not meaningful under the sanitizers (and the all-pairs reference run
    // is many times slower there): the narrowed path's result is all that is checked.
    std::printf("[prefilter-speed] sanitized build: narrowed %.3f s, timing assertions skipped\n",
                on_seconds);
#else
    ViewSelectionOptions off;
    off.spatial_prefilter = SpatialPrefilter::Off;
    const auto off_start = Clock::now();
    const std::vector<ViewNeighbourhood> all_pairs = select_views(chunk, off);
    const double off_seconds = std::chrono::duration<double>(Clock::now() - off_start).count();
    ASSERT_EQ(all_pairs.size(), narrowed.size());
    const double ratio = off_seconds / std::max(on_seconds, 1e-6);
    std::printf("[prefilter-speed] all-pairs %.3f s, narrowed %.3f s, speedup %.1fx\n",
                off_seconds, on_seconds, ratio);
    EXPECT_LE(on_seconds, 2.0);
    EXPECT_GE(ratio, 20.0);
#endif
}

TEST(ViewSelection, DeterministicOrder) {
    ArcScene scene = make_arc_scene(arc_angles(31, 3.0), 20.0, 300, 41);
    ViewSelectionOptions options;
    options.spatial_prefilter = SpatialPrefilter::On;
    options.candidate_pool = 12;  // a pool smaller than the camera count, so ties matter

    const std::vector<ViewNeighbourhood> first = select_views(scene.chunk, options);
    const std::vector<ViewNeighbourhood> second = select_views(scene.chunk, options);
    ASSERT_FALSE(first.empty());
    EXPECT_TRUE(same_selection(first, second));

    // The same cameras in the opposite order: each camera's row is unchanged.
    std::reverse(scene.chunk.cameras().begin(), scene.chunk.cameras().end());
    const std::vector<ViewNeighbourhood> permuted = select_views(scene.chunk, options);
    ASSERT_EQ(permuted.size(), first.size());
    const auto permuted_by_camera = by_camera(permuted);
    for (const ViewNeighbourhood& row : first) {
        const auto found = permuted_by_camera.find(row.camera_id);
        ASSERT_NE(found, permuted_by_camera.end());
        EXPECT_EQ(found->second.neighbours, row.neighbours);
        EXPECT_EQ(found->second.scores, row.scores);
        EXPECT_EQ(found->second.depth_min, row.depth_min);
        EXPECT_EQ(found->second.depth_max, row.depth_max);
    }
}

TEST(ViewSelection, NoCommonTracksDropped) {
    // Cameras alternate between two groups and each track is seen by one group only,
    // so cameras of different groups share nothing even though they are adjacent.
    ArcScene scene = make_arc_scene(arc_angles(8, 6.0), 20.0, 400, 53);
    std::vector<Track>& tracks = scene.chunk.tie_points().tracks;
    for (std::size_t p = 0; p < tracks.size(); ++p) {
        std::vector<Observation> kept;
        for (const Observation& observation : tracks[p].observations) {
            if (static_cast<std::size_t>(observation.camera_id) % 2U == p % 2U) {
                kept.push_back(observation);
            }
        }
        tracks[p].observations = std::move(kept);
    }

    ViewSelectionOptions options;
    options.spatial_prefilter = SpatialPrefilter::On;
    options.min_common_points = 1;
    const std::vector<ViewNeighbourhood> result = select_views(scene.chunk, options);
    ASSERT_FALSE(result.empty());
    for (const ViewNeighbourhood& row : result) {
        EXPECT_FALSE(row.neighbours.empty());
        for (const std::int32_t id : row.neighbours) {
            EXPECT_EQ(id % 2, row.camera_id % 2) << "camera " << row.camera_id
                                                 << " paired with " << id << " but they share no track";
        }
    }
}

TEST(ViewSelection, AutoKeepsAllPairsSmall) {
    const ArcScene scene = make_arc_scene(arc_angles(31, 3.0), 20.0, 300, 61);
    ViewSelectionOptions off;
    off.spatial_prefilter = SpatialPrefilter::Off;
    ViewSelectionOptions automatic;  // Auto with the default 200-camera threshold

    EXPECT_FALSE(spatial_prefilter_active(scene.chunk, automatic));
    EXPECT_TRUE(same_selection(select_views(scene.chunk, off),
                               select_views(scene.chunk, automatic)));

    // Lowering the threshold below the camera count switches Auto on.
    automatic.prefilter_min_cameras = 30;
    EXPECT_TRUE(spatial_prefilter_active(scene.chunk, automatic));
    automatic.prefilter_min_cameras = 31;
    EXPECT_FALSE(spatial_prefilter_active(scene.chunk, automatic));
}

TEST(ViewSelection, RejectsBadPrefilterOptions) {
    const ArcScene scene = make_arc_scene({0.0, 12.0}, 20.0, 50, 67);
    ViewSelectionOptions options;
    options.candidate_pool = 0;
    EXPECT_THROW(select_views(scene.chunk, options), ValueError);
    options = ViewSelectionOptions{};
    options.prefilter_min_cameras = -1;
    EXPECT_THROW(select_views(scene.chunk, options), ValueError);
}

/// A frame camera 1000 x 800 at `x` on the world X axis looking down +Z.
TileViewGeometry tile_camera(double x) {
    TileViewGeometry geometry;
    geometry.calibration = Calibration::initial(CameraType::Frame, 1000, 800, 500.0);
    geometry.R = Eigen::Matrix3d::Identity();
    geometry.t = Vec3(-x, 0.0, 0.0);
    return geometry;
}

TEST(ViewSelection, TileRefinementKeepsOnlyOverlappingNeighbours) {
    const TileViewGeometry reference = tile_camera(0.0);
    // Index 0 sits beside the reference and sees every tile; 1 is far to the right and
    // sees only the right half of the reference's view; 2 is far to the left, mirror.
    const std::vector<TileViewGeometry> neighbours = {tile_camera(2.0), tile_camera(25.0),
                                                      tile_camera(-25.0)};

    const std::vector<std::size_t> left =
        neighbours_overlapping_tile(reference, 0, 0, 500, 800, 10.0, 20.0, neighbours, 1);
    const std::vector<std::size_t> right =
        neighbours_overlapping_tile(reference, 500, 0, 1000, 800, 10.0, 20.0, neighbours, 1);
    EXPECT_EQ(left, (std::vector<std::size_t>{0, 2}));
    EXPECT_EQ(right, (std::vector<std::size_t>{0, 1}));

    // The whole frame is seen by all three.
    EXPECT_EQ(neighbours_overlapping_tile(reference, 0, 0, 1000, 800, 10.0, 20.0, neighbours, 1),
              (std::vector<std::size_t>{0, 1, 2}));

    // A tile that would keep fewer than the minimum falls back to the camera-level set.
    EXPECT_EQ(neighbours_overlapping_tile(reference, 0, 0, 500, 800, 10.0, 20.0, neighbours, 3),
              (std::vector<std::size_t>{0, 1, 2}));
}

TEST(ViewSelection, TileRefinementKeepsNeighboursItCannotBound) {
    // A neighbour whose camera plane is crossed by the tile's frustum (a point sits
    // behind it) has no usable bound and is kept.
    const TileViewGeometry reference = tile_camera(0.0);
    TileViewGeometry beside = tile_camera(0.0);
    beside.t = Vec3(0.0, 0.0, -15.0);  // camera at z = 15: the depth band straddles it
    const std::vector<std::size_t> kept = neighbours_overlapping_tile(
        reference, 0, 0, 500, 800, 10.0, 20.0, {beside, tile_camera(25.0)}, 1);
    EXPECT_EQ(kept, (std::vector<std::size_t>{0}));
}

}  // namespace
}  // namespace alphashape::stereo
