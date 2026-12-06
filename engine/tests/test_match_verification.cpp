// test_match_verification.cpp -- the optional verification stages of
// MatchPhotos: 3-D reprojection consistency, the repeated-pattern (cluster)
// filter, the weak-point filter and store_keypoints.
//
// The unit tests build small synthetic pairs so the expected outcome is known
// exactly; the task-level tests run the three-view scene fixture and check that
// every new switch is a no-op at its default.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/utils/portable_rng.hpp"
#include "common/algorithm/feature/detect_features_task.hpp"
#include "common/algorithm/match/cluster_filter.hpp"
#include "common/algorithm/match/ransac_3d.hpp"
#include "common/algorithm/match/tracks.hpp"
#include "common/algorithm/sfm/essential.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

#ifdef ALPHASHAPE_DATA_DIR
const fs::path kDataDir = ALPHASHAPE_DATA_DIR;
#else
const fs::path kDataDir = fs::path(__FILE__).parent_path().parent_path() / "data";
#endif

// ---------------------------------------------------------------------------
// Synthetic two-camera scene: camera A at the origin, camera B one unit to the
// +x side, both looking down +z. Poses are world-to-camera.
// ---------------------------------------------------------------------------
struct Scene {
    Calibration calibration;
    Transform pose_a = Transform::Identity();
    Transform pose_b = Transform::Identity();
    KeypointSet set_a;
    KeypointSet set_b;
};

Keypoint keypoint_at(const Eigen::Vector2d& pixel) {
    Keypoint kp;
    kp.x = static_cast<float>(pixel.x() - 0.5);  // keypoint_to_pixel adds 0.5 back
    kp.y = static_cast<float>(pixel.y() - 0.5);
    return kp;
}

Scene make_scene(std::size_t count) {
    Scene scene;
    scene.calibration = Calibration::initial(CameraType::Frame, 1000, 800, 800.0);
    scene.pose_b(0, 3) = -1.0;  // camera centre at x = +1
    scene.set_a.camera_id = 0;
    scene.set_b.camera_id = 1;
    std::mt19937_64 engine(7);
    for (std::size_t i = 0; i < count; ++i) {
        const double x = rng::uniform_real(engine, -2.0, 2.0);
        const double y = rng::uniform_real(engine, -1.5, 1.5);
        const double z = rng::uniform_real(engine, 5.0, 10.0);
        const Eigen::Vector3d point(x, y, z);
        const Eigen::Vector3d in_b = point + Eigen::Vector3d(-1.0, 0.0, 0.0);
        scene.set_a.keypoints.push_back(keypoint_at(scene.calibration.project(point)));
        scene.set_b.keypoints.push_back(keypoint_at(scene.calibration.project(in_b)));
    }
    scene.set_a.descriptors.resize(count);
    scene.set_b.descriptors.resize(count);
    return scene;
}

match::PairView view_of(const Scene& scene, bool first) {
    match::PairView view;
    view.calibration = &scene.calibration;
    view.pose = first ? scene.pose_a : scene.pose_b;
    view.keypoints = first ? &scene.set_a : &scene.set_b;
    return view;
}

/// `count` matches: the first `wrong` pair a_i with b_(i+37 mod n), the rest are
/// the true correspondence i <-> i.
std::vector<KeypointMatch> make_matches(std::size_t count, std::size_t wrong) {
    std::vector<KeypointMatch> matches;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t j = i < wrong ? (i + 37) % count : i;
        matches.push_back(KeypointMatch{static_cast<std::uint32_t>(i),
                                        static_cast<std::uint32_t>(j)});
    }
    return matches;
}

// ---------------------------------------------------------------------------
// Task-level helpers
// ---------------------------------------------------------------------------
std::string fixture(const std::string& name) { return (kDataDir / name).string(); }

Document make_scene_document() {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames", ParamValue{std::vector<std::string>{
                                fixture("scene_0.jpg"), fixture("scene_1.jpg"),
                                fixture("scene_2.jpg")}});
    run_task(builtin_registry(), document, "AddPhotos", params);
    return document;
}

/// MatchPhotos with the fixture keypoint cap; `configure` sets extra params.
template <class Configure>
TiePoints run_match(Configure configure) {
    Document document = make_scene_document();
    Params params = make_params(builtin_registry().require("MatchPhotos"));
    params.set("keypoint_limit_per_mpx", std::int64_t{10000});
    configure(params);
    run_task(builtin_registry(), document, "MatchPhotos", params);
    return document.active_chunk()->tie_points();
}

// ---------------------------------------------------------------------------

TEST(MatchVerification, Ransac3dRemovesOutlierPair) {
    const Scene scene = make_scene(100);
    const match::PairView view_a = view_of(scene, true);
    const match::PairView view_b = view_of(scene, false);

    // 20 % wrong matches: the wrong ones go, every true match stays.
    const std::vector<KeypointMatch> matches = make_matches(100, 20);
    const match::Ransac3dResult mixed =
        match::verify_pair_3d(matches, view_a, view_b, match::Ransac3dOptions{});
    EXPECT_TRUE(mixed.keep);
    std::size_t true_kept = 0;
    std::size_t wrong_kept = 0;
    for (std::size_t k = 0; k < matches.size(); ++k) {
        if (mixed.consistent[k] != 0) {
            if (k < 20) {
                ++wrong_kept;
            } else {
                ++true_kept;
            }
        }
    }
    EXPECT_EQ(true_kept, 80U);
    // A wrong match whose two rays happen to meet is geometrically consistent.
    EXPECT_LE(wrong_kept, 3U);

    // 70 % wrong matches: the pair as a whole is removed.
    const match::Ransac3dResult mostly_wrong = match::verify_pair_3d(
        make_matches(100, 70), view_a, view_b, match::Ransac3dOptions{});
    EXPECT_FALSE(mostly_wrong.keep);
    EXPECT_LT(mostly_wrong.support, 0.6);

    // A clean pair with fewer matches than min_inliers is removed too.
    const match::Ransac3dResult tiny = match::verify_pair_3d(
        make_matches(20, 0), view_a, view_b, match::Ransac3dOptions{});
    EXPECT_FALSE(tiny.keep);
    EXPECT_EQ(tiny.inliers, 20U);
}

TEST(MatchVerification, ClusterFilter) {
    // 150 matches spread one per 40 px; 50 more crowd into a single 16 px cell
    // in both images, as a facade of identical windows would.
    KeypointSet set_a;
    KeypointSet set_b;
    std::vector<KeypointMatch> matches;
    for (std::uint32_t k = 0; k < 200; ++k) {
        Keypoint a;
        if (k < 150) {
            a.x = static_cast<float>(10 + 40 * (k % 15));
            a.y = static_cast<float>(10 + 40 * (k / 15));
        } else {
            a.x = static_cast<float>(500 + (k % 7));
            a.y = static_cast<float>(290 + (k % 5));
        }
        Keypoint b = a;
        b.x += 5.0F;
        set_a.keypoints.push_back(a);
        set_b.keypoints.push_back(b);
        matches.push_back(KeypointMatch{k, k});
    }
    const match::ClusterOptions options;  // 16 px cells, 8 per cell
    const std::vector<unsigned char> keep = match::cluster_keep_mask(matches, set_a, set_b, options);
    std::size_t spread_kept = 0;
    std::size_t crowd_kept = 0;
    for (std::size_t k = 0; k < keep.size(); ++k) {
        if (keep[k] != 0) {
            if (k < 150) {
                ++spread_kept;
            } else {
                ++crowd_kept;
            }
        }
    }
    EXPECT_EQ(spread_kept, 150U);  // 100 % of the real matches
    EXPECT_EQ(crowd_kept, 0U);
    EXPECT_EQ(match::filter_clusters(matches, set_a, set_b, options).size(), 150U);

    // A cluster at or under the cap is left alone.
    std::vector<KeypointMatch> few(matches.begin() + 150, matches.begin() + 158);
    EXPECT_EQ(match::filter_clusters(few, set_a, set_b, options).size(), 8U);
}

TEST(MatchVerification, WeakPointsFiltered) {
    const auto track_of = [](std::size_t size) {
        Track track;
        for (std::size_t i = 0; i < size; ++i) {
            track.observations.push_back(
                Observation{static_cast<std::int32_t>(i), static_cast<std::uint32_t>(size)});
        }
        return track;
    };
    const std::vector<Track> tracks = {track_of(2), track_of(3), track_of(2), track_of(4)};
    const std::vector<Track> strong = match::filter_weak_tracks(tracks, 3);
    ASSERT_EQ(strong.size(), 2U);
    EXPECT_EQ(strong[0].observations.size(), 3U);  // original order kept
    EXPECT_EQ(strong[1].observations.size(), 4U);
    EXPECT_EQ(match::filter_weak_tracks(tracks, 2).size(), 4U);

    // Through the task: with the filter on no tie point has fewer than 3 views,
    // and the surviving ones are a subset of the unfiltered result.
    const TiePoints plain = run_match([](Params&) {});
    const TiePoints filtered = run_match([](Params& params) {
        params.set("filter_weak_points", true);
    });
    EXPECT_LE(filtered.tracks.size(), plain.tracks.size());
    for (const Track& track : filtered.tracks) {
        EXPECT_GE(track.observations.size(), 3U);
    }
    EXPECT_EQ(filtered.matches, plain.matches);  // pairs are not touched
}

TEST(MatchVerification, Confidence0999Deterministic) {
    EXPECT_DOUBLE_EQ(sfm::RansacOptions{}.confidence, 0.999);
    const TiePoints first = run_match([](Params&) {});
    const TiePoints second = run_match([](Params&) {});
    EXPECT_FALSE(first.matches.empty());
    EXPECT_TRUE(first == second);

    // The verification switches are deterministic as well.
    const auto all_on = [](Params& params) {
        params.set("cluster_filter", true);
        params.set("filter_weak_points", true);
        params.set("verify_3d", true);
    };
    EXPECT_TRUE(run_match(all_on) == run_match(all_on));
}

TEST(MatchVerification, DefaultsUnchanged) {
    // Stage list.
    std::vector<std::string> names;
    for (const Stage& stage : builtin_registry().require("MatchPhotos").task->stages()) {
        names.push_back(stage.name);
    }
    const std::vector<std::string> expected = {"initialize", "detect",   "preselect",
                                               "match",      "guided",   "tracks",
                                               "verify3d",   "clusters", "finalize"};
    EXPECT_EQ(names, expected);

    // Every new switch defaults to today's behaviour.
    const Params params = make_params(builtin_registry().require("MatchPhotos"));
    EXPECT_TRUE(params.get_bool("store_keypoints"));
    EXPECT_FALSE(params.get_bool("verify_3d"));
    EXPECT_FALSE(params.get_bool("cluster_filter"));
    EXPECT_FALSE(params.get_bool("filter_weak_points"));

    // Spelling the defaults out changes nothing, and with the stages switched on
    // before any alignment (3-D skipped) the pairs are the same.
    const TiePoints plain = run_match([](Params&) {});
    const TiePoints explicit_defaults = run_match([](Params& p) {
        p.set("store_keypoints", true);
        p.set("verify_3d", false);
        p.set("cluster_filter", false);
        p.set("filter_weak_points", false);
    });
    EXPECT_TRUE(plain == explicit_defaults);
    EXPECT_FALSE(plain.matches.empty());
    EXPECT_FALSE(plain.tracks.empty());

    const TiePoints unaligned_3d = run_match([](Params& p) { p.set("verify_3d", true); });
    EXPECT_TRUE(plain == unaligned_3d) << "3-D verification must skip when no camera is aligned";
}

TEST(MatchVerification, StoreKeypointsFalseKeepsOnlyTiePointKeypoints) {
    const TiePoints plain = run_match([](Params&) {});
    const TiePoints compact = run_match([](Params& p) { p.set("store_keypoints", false); });

    ASSERT_EQ(compact.tracks.size(), plain.tracks.size());
    EXPECT_FALSE(compact.matches.empty());
    std::size_t plain_total = 0;
    std::size_t compact_total = 0;
    for (const KeypointSet& set : plain.keypoint_sets) {
        plain_total += set.keypoints.size();
    }
    for (const KeypointSet& set : compact.keypoint_sets) {
        EXPECT_TRUE(set.consistent());
        compact_total += set.keypoints.size();
    }
    EXPECT_LT(compact_total, plain_total);

    // Every stored index stays in range of the surviving keypoint sets.
    for (const Track& track : compact.tracks) {
        for (const Observation& observation : track.observations) {
            const KeypointSet* set = compact.find_by_camera(observation.camera_id);
            ASSERT_NE(set, nullptr);
            EXPECT_LT(observation.keypoint_index, set->keypoints.size());
        }
    }
    for (const PairMatches& pair : compact.matches) {
        const KeypointSet* set_a = compact.find_by_camera(pair.camera_a);
        const KeypointSet* set_b = compact.find_by_camera(pair.camera_b);
        ASSERT_NE(set_a, nullptr);
        ASSERT_NE(set_b, nullptr);
        for (const KeypointMatch& m : pair.matches) {
            EXPECT_LT(m.index_a, set_a->keypoints.size());
            EXPECT_LT(m.index_b, set_b->keypoints.size());
        }
    }
}

TEST(MatchVerification, CompactKeypointsRemapsIndices) {
    const auto set_of = [](std::int32_t camera) {
        KeypointSet set;
        set.camera_id = camera;
        for (int i = 0; i < 4; ++i) {
            Keypoint kp;
            kp.x = static_cast<float>(10 * i);  // identifies the original index
            set.keypoints.push_back(kp);
        }
        set.descriptors.resize(4);
        return set;
    };
    std::vector<KeypointSet> sets = {set_of(0), set_of(1)};
    PairMatches pair;
    pair.camera_a = 0;
    pair.camera_b = 1;
    pair.matches = {KeypointMatch{0, 1}, KeypointMatch{1, 2}, KeypointMatch{3, 0}};
    std::vector<PairMatches> matches = {pair};
    Track first;
    first.observations = {Observation{0, 1}, Observation{1, 2}};
    Track second;
    second.observations = {Observation{0, 3}, Observation{1, 0}};
    std::vector<Track> tracks = {first, second};

    match::compact_keypoints(sets, matches, tracks);

    ASSERT_EQ(sets.size(), 2U);
    ASSERT_EQ(sets[0].keypoints.size(), 2U);
    EXPECT_FLOAT_EQ(sets[0].keypoints[0].x, 10.0F);  // original 1
    EXPECT_FLOAT_EQ(sets[0].keypoints[1].x, 30.0F);  // original 3
    EXPECT_FLOAT_EQ(sets[1].keypoints[0].x, 0.0F);   // original 0
    EXPECT_FLOAT_EQ(sets[1].keypoints[1].x, 20.0F);  // original 2
    EXPECT_TRUE(sets[0].consistent());
    ASSERT_EQ(matches.size(), 1U);
    ASSERT_EQ(matches[0].matches.size(), 2U);  // (0,1) was in no track
    EXPECT_EQ(matches[0].matches[0], (KeypointMatch{0, 1}));
    EXPECT_EQ(matches[0].matches[1], (KeypointMatch{1, 0}));
    EXPECT_EQ(tracks[0].observations[0], (Observation{0, 0}));
    EXPECT_EQ(tracks[0].observations[1], (Observation{1, 1}));
    EXPECT_EQ(tracks[1].observations[0], (Observation{0, 1}));
    EXPECT_EQ(tracks[1].observations[1], (Observation{1, 0}));
}

}  // namespace
}  // namespace alphashape
