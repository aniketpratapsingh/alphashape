// Tie-point clean-up, thinning, filtering, gradual-selection criteria and
// triangulation from known poses, on a synthetic block with exact geometry.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/algorithm/sfm/tiepoint_ops.hpp"
#include "common/commands/command.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape {
namespace {

constexpr int kCameras = 6;

/// Deterministic value in [0, 1) from an integer key (splitmix64 finaliser).
double unit(std::uint64_t key) {
    std::uint64_t z = key + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    z ^= z >> 31U;
    return static_cast<double>(z >> 11U) / 9007199254740992.0;
}

Eigen::Vector3d scene_point(std::uint64_t index) {
    return Eigen::Vector3d(2.0 * unit(index * 3U) - 1.0, 2.0 * unit(index * 3U + 1U) - 1.0,
                           2.0 * unit(index * 3U + 2U) - 1.0);
}

/// Six cameras on an arc about 10 units from the origin, all looking at it.
struct Scene {
    Document document;
    Chunk* chunk = nullptr;
    Calibration calibration;

    Scene() {
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());
        Sensor sensor;
        sensor.label = "synthetic";
        sensor.type = CameraType::Frame;
        sensor.width = 1200;
        sensor.height = 900;
        sensor.calibration = Calibration::initial(CameraType::Frame, 1200, 900, 1000.0);
        calibration = sensor.calibration;
        chunk->sensors().push_back(sensor);
        for (int i = 0; i < kCameras; ++i) {
            const double angle = -0.5 + 0.2 * static_cast<double>(i);
            const Eigen::Vector3d centre(10.0 * std::sin(angle), -10.0 * std::cos(angle), 2.0);
            const Eigen::Vector3d forward = (-centre).normalized();
            const Eigen::Vector3d right = forward.cross(Eigen::Vector3d::UnitZ()).normalized();
            const Eigen::Vector3d down = forward.cross(right);
            Eigen::Matrix3d rotation;
            rotation.row(0) = right.transpose();
            rotation.row(1) = down.transpose();
            rotation.row(2) = forward.transpose();
            Camera camera;
            camera.id = chunk->allocate_id();
            camera.sensor_id = 0;
            camera.label = "cam" + std::to_string(i);
            camera.enabled = true;
            camera.pose = Transform::Identity();
            camera.pose.block<3, 3>(0, 0) = rotation;
            camera.pose.block<3, 1>(0, 3) = -rotation * centre;
            chunk->cameras().push_back(camera);
            KeypointSet set;
            set.camera_id = camera.id;
            chunk->tie_points().keypoint_sets.push_back(set);
        }
    }

    std::int32_t camera_id(int index) const {
        return chunk->cameras()[static_cast<std::size_t>(index)].id;
    }

    /// Adds a track of `point` seen by the cameras `views`. `pixel_error` shifts
    /// the first view's keypoint by that many pixels along x; `scale` is stored
    /// as every keypoint's scale. Returns the track index.
    std::size_t add_track(const Eigen::Vector3d& point, const std::vector<int>& views,
                          double pixel_error = 0.0, float scale = 2.0F) {
        Track track;
        track.point = point;
        for (std::size_t k = 0; k < views.size(); ++k) {
            const Camera& camera = chunk->cameras()[static_cast<std::size_t>(views[k])];
            KeypointSet* set = chunk->tie_points().find_by_camera(camera.id);
            const Eigen::Vector3d x_cam = camera.pose.block<3, 3>(0, 0) * point +
                                          camera.pose.block<3, 1>(0, 3);
            Eigen::Vector2d pixel = calibration.project(x_cam);
            if (k == 0U) {
                pixel.x() += pixel_error;
            }
            Keypoint keypoint;
            keypoint.x = static_cast<float>(pixel.x() - 0.5);
            keypoint.y = static_cast<float>(pixel.y() - 0.5);
            keypoint.scale = scale;
            set->keypoints.push_back(keypoint);
            set->descriptors.emplace_back();
            Observation observation;
            observation.camera_id = camera.id;
            observation.keypoint_index = static_cast<std::uint32_t>(set->keypoints.size() - 1U);
            track.observations.push_back(observation);
        }
        chunk->tie_points().tracks.push_back(track);
        return chunk->tie_points().tracks.size() - 1U;
    }

    std::size_t track_count() const { return chunk->tie_points().tracks.size(); }
};

std::vector<int> all_views() {
    std::vector<int> views;
    for (int i = 0; i < kCameras; ++i) {
        views.push_back(i);
    }
    return views;
}

}  // namespace

TEST(TiePoints, CleanRemovesOutliers) {
    constexpr std::size_t kTotal = 400;
    constexpr std::size_t kOutliers = 20;  // 5 %
    Scene scene;
    std::vector<bool> is_outlier;
    for (std::size_t i = 0; i < kTotal; ++i) {
        const bool outlier = i % 20U == 7U;
        // Every inlier carries a little pixel noise so the error spread is real.
        const double error = outlier ? 30.0 : 0.6 * (unit(i + 9000U) - 0.5);
        scene.add_track(scene_point(i), all_views(), error);
        is_outlier.push_back(outlier);
    }
    ASSERT_EQ(static_cast<std::size_t>(std::count(is_outlier.begin(), is_outlier.end(), true)),
              kOutliers);

    // Each rule alone: the fixed reprojection gate, and the robust-sigma rule.
    for (const bool use_gate : {true, false}) {
        sfm::CleanTiePointsOptions options;
        options.remove_duplicates = false;
        options.max_reprojection_px = use_gate ? 4.0 : 0.0;
        sfm::CleanTiePointsReport report;
        const std::vector<bool> remove = sfm::select_tracks_to_clean(*scene.chunk, options, &report);
        ASSERT_EQ(remove.size(), kTotal);
        std::size_t outliers_removed = 0;
        std::size_t inliers_kept = 0;
        for (std::size_t i = 0; i < kTotal; ++i) {
            if (is_outlier[i] && remove[i]) {
                ++outliers_removed;
            }
            if (!is_outlier[i] && !remove[i]) {
                ++inliers_kept;
            }
        }
        EXPECT_GE(outliers_removed, kOutliers * 95U / 100U) << "gate " << use_gate;
        EXPECT_GE(inliers_kept, (kTotal - kOutliers) * 99U / 100U) << "gate " << use_gate;
        EXPECT_EQ(report.total, kTotal);
        EXPECT_EQ(report.kept, kTotal - sfm::count_flags(remove));
        if (use_gate) {
            EXPECT_EQ(report.removed_reprojection, kOutliers);
        } else {
            EXPECT_EQ(report.removed_outliers, kOutliers);
        }
    }
}

TEST(TiePoints, CleanTrackLengthLimits) {
    Scene scene;
    scene.add_track(scene_point(1), {0, 1});
    scene.add_track(scene_point(2), {0, 1, 2});
    scene.add_track(scene_point(3), {0, 1, 2, 3, 4});
    sfm::CleanTiePointsOptions options;
    options.remove_duplicates = false;
    options.remove_outliers = false;
    options.min_track_length = 3;
    options.max_track_length = 4;
    sfm::CleanTiePointsReport report;
    const std::vector<bool> remove = sfm::select_tracks_to_clean(*scene.chunk, options, &report);
    EXPECT_EQ(remove, (std::vector<bool>{true, false, true}));
    EXPECT_EQ(report.removed_length, 2U);
    EXPECT_EQ(report.kept, 1U);

    options.outlier_mad = -1.0;
    options.remove_outliers = true;
    EXPECT_THROW(sfm::select_tracks_to_clean(*scene.chunk, options), ValueError);
}

TEST(TiePoints, DuplicatesRemoved) {
    constexpr std::size_t kBase = 100;
    constexpr std::size_t kCopies = 20;
    Scene scene;
    for (std::size_t i = 0; i < kBase; ++i) {
        scene.add_track(scene_point(i), all_views());
    }
    // Shorter tracks of (almost) the same points: 1e-4 away.
    for (std::size_t i = 0; i < kCopies; ++i) {
        scene.add_track(scene_point(i * 3U) + Eigen::Vector3d(1e-4, 0.0, 0.0), {0, 1, 2});
    }
    sfm::CleanTiePointsOptions options;
    options.remove_outliers = false;
    sfm::CleanTiePointsReport report;
    const std::vector<bool> remove = sfm::select_tracks_to_clean(*scene.chunk, options, &report);
    EXPECT_EQ(report.removed_duplicates, kCopies);
    EXPECT_GT(report.duplicate_distance, 0.0);
    for (std::size_t i = 0; i < kBase; ++i) {
        EXPECT_FALSE(remove[i]) << "original " << i;
    }
    for (std::size_t i = kBase; i < kBase + kCopies; ++i) {
        EXPECT_TRUE(remove[i]) << "copy " << i;
    }

    // An explicit distance far below the offset keeps everything.
    options.duplicate_distance_m = 1e-6;
    EXPECT_EQ(sfm::count_flags(sfm::select_tracks_to_clean(*scene.chunk, options)), 0U);
}

TEST(TiePoints, ThinKeepsLongestPerCamera) {
    Scene scene;
    for (std::size_t i = 0; i < 20; ++i) {
        scene.add_track(scene_point(i), all_views());                  // 6 views
        scene.add_track(scene_point(100 + i), {0, 1, 2, 3});           // 4 views
        scene.add_track(scene_point(200 + i), {0, 1, 2});              // 3 views
        scene.add_track(scene_point(300 + i), {0, 1});                 // 2 views
    }
    sfm::ThinTiePointsOptions options;
    options.max_points_per_camera = 10;
    options.min_track_length = 3;
    const std::vector<bool> remove = sfm::select_tracks_to_thin(*scene.chunk, options);
    ASSERT_EQ(remove.size(), scene.track_count());

    const std::vector<Track>& tracks = scene.chunk->tie_points().tracks;
    std::size_t kept = 0;
    std::vector<std::size_t> per_camera(kCameras, 0);
    for (std::size_t i = 0; i < tracks.size(); ++i) {
        if (remove[i]) {
            continue;
        }
        ++kept;
        // Every camera has at least ten six-view tracks, so nothing shorter
        // can win a slot.
        EXPECT_EQ(tracks[i].observations.size(), static_cast<std::size_t>(kCameras));
        for (const Observation& observation : tracks[i].observations) {
            ++per_camera[static_cast<std::size_t>(observation.camera_id - scene.camera_id(0))];
        }
    }
    EXPECT_GE(kept, 10U);
    EXPECT_LE(kept, 20U);
    for (const std::size_t count : per_camera) {
        EXPECT_GE(count, 10U);
    }

    // The floor alone: with no per-camera cap, only short tracks go.
    options.max_points_per_camera = 0;
    options.min_track_length = 4;
    EXPECT_EQ(sfm::count_flags(sfm::select_tracks_to_thin(*scene.chunk, options)), 40U);
}

TEST(TiePoints, ThinPrefersWiderAngleAtEqualLength) {
    Scene scene;
    // Same length (two views), one wide pair and one narrow pair, both seen by
    // camera 0. A quota of one keeps the wide one in camera 0, and the narrow
    // one is the only candidate of camera 1.
    const std::size_t wide = scene.add_track(scene_point(1), {0, 5});
    const std::size_t narrow = scene.add_track(scene_point(2), {0, 1});
    sfm::ThinTiePointsOptions options;
    options.max_points_per_camera = 1;
    options.min_track_length = 2;
    const std::vector<bool> remove = sfm::select_tracks_to_thin(*scene.chunk, options);
    EXPECT_FALSE(remove[wide]);
    // Camera 1 sees only the narrow track, so that one is kept by camera 1.
    EXPECT_FALSE(remove[narrow]);

    // A twin of the narrow track (same point, same cameras): camera 1's single
    // slot goes to the first of equals (lowest index) and camera 0 still prefers
    // the wide track, so the twin is dropped.
    const std::size_t extra = scene.add_track(scene_point(2), {0, 1});
    const std::vector<bool> again = sfm::select_tracks_to_thin(*scene.chunk, options);
    EXPECT_FALSE(again[wide]);
    EXPECT_TRUE(again[extra]);
}

TEST(TiePoints, FilterByImages) {
    Scene scene;
    const std::size_t first = scene.add_track(scene_point(1), {0, 1});
    const std::size_t second = scene.add_track(scene_point(2), {2, 3});
    const std::size_t third = scene.add_track(scene_point(3), {4, 5, 0});

    sfm::FilterTiePointsOptions options;
    options.by_images = true;
    options.images = {scene.camera_id(0)};
    std::vector<bool> remove = sfm::select_tracks_to_filter(*scene.chunk, options);
    EXPECT_FALSE(remove[first]);
    EXPECT_TRUE(remove[second]);
    EXPECT_FALSE(remove[third]);

    options.images = {scene.camera_id(2), scene.camera_id(4)};
    remove = sfm::select_tracks_to_filter(*scene.chunk, options);
    EXPECT_TRUE(remove[first]);
    EXPECT_FALSE(remove[second]);
    EXPECT_FALSE(remove[third]);

    // Count limits combine with the image rule (every enabled rule must hold).
    options.count_min = 3;
    remove = sfm::select_tracks_to_filter(*scene.chunk, options);
    EXPECT_TRUE(remove[first]);
    EXPECT_TRUE(remove[second]);
    EXPECT_FALSE(remove[third]);

    sfm::FilterTiePointsOptions counts;
    counts.count_max = 2;
    remove = sfm::select_tracks_to_filter(*scene.chunk, counts);
    EXPECT_EQ(remove, (std::vector<bool>{false, false, true}));
    counts.count_min = 3;
    EXPECT_THROW(sfm::select_tracks_to_filter(*scene.chunk, counts), ValueError);
}

TEST(TiePoints, FilterByGroupAndSelection) {
    Scene scene;
    const std::size_t first = scene.add_track(scene_point(1), {0, 1});
    const std::size_t second = scene.add_track(scene_point(2), {2, 3});

    sfm::FilterTiePointsOptions by_group;
    by_group.by_group = true;
    by_group.group_cameras = {scene.camera_id(3)};
    std::vector<bool> remove = sfm::select_tracks_to_filter(*scene.chunk, by_group);
    EXPECT_TRUE(remove[first]);
    EXPECT_FALSE(remove[second]);

    scene.chunk->cameras()[1].selected = true;
    sfm::FilterTiePointsOptions by_selection;
    by_selection.by_selection = true;
    remove = sfm::select_tracks_to_filter(*scene.chunk, by_selection);
    EXPECT_FALSE(remove[first]);
    EXPECT_TRUE(remove[second]);
}

TEST(TiePoints, RemovalIsOneUndoableCommand) {
    Scene scene;
    scene.add_track(scene_point(1), {0, 1});
    scene.add_track(scene_point(2), {2, 3});
    scene.add_track(scene_point(3), {4, 5});
    const std::vector<Track> before = scene.chunk->tie_points().tracks;

    UndoStack stack(&scene.document);
    const std::vector<bool> remove = {false, true, true};
    stack.execute(sfm::plan_remove_tracks(*scene.chunk, remove,
                                          {{"tie_points.test", "7"}}, "Test Removal"));
    ASSERT_EQ(stack.size(), 1U);
    ASSERT_EQ(scene.track_count(), 1U);
    EXPECT_EQ(scene.chunk->tie_points().tracks[0], before[0]);
    const std::string* recorded = scene.chunk->meta().find("tie_points.test");
    ASSERT_NE(recorded, nullptr);
    EXPECT_EQ(*recorded, "7");

    stack.undo();
    EXPECT_EQ(scene.chunk->tie_points().tracks, before);
    stack.redo();
    EXPECT_EQ(scene.track_count(), 1U);

    // Nothing flagged: no command.
    EXPECT_EQ(sfm::plan_remove_tracks(*scene.chunk, {false}, {}, "none"), nullptr);
    EXPECT_THROW(sfm::plan_remove_tracks(*scene.chunk, {false, false}, {}, "bad"), ValueError);
}

TEST(TiePoints, TasksRunAndRecordCounts) {
    Scene scene;
    for (std::size_t i = 0; i < 10; ++i) {
        scene.add_track(scene_point(i), all_views(), i == 3U ? 40.0 : 0.0);
    }
    const std::vector<Track> before = scene.chunk->tie_points().tracks;

    Params params = make_params(builtin_registry().require("CleanTiePoints"));
    params.set("remove_duplicates", false);
    run_task(builtin_registry(), scene.document, "CleanTiePoints", params);
    ASSERT_EQ(scene.track_count(), 9U);
    const std::string* removed = scene.chunk->meta().find("clean_tie_points.removed_reprojection");
    ASSERT_NE(removed, nullptr);
    EXPECT_EQ(*removed, "1");

    Params thin = make_params(builtin_registry().require("ThinTiePoints"));
    thin.set("max_points_per_camera", std::int64_t{4});
    run_task(builtin_registry(), scene.document, "ThinTiePoints", thin);
    EXPECT_LE(scene.track_count(), 9U);
    EXPECT_GE(scene.track_count(), 4U);

    Params filter = make_params(builtin_registry().require("FilterTiePoints"));
    filter.set("images", std::vector<std::string>{"no-such-camera"});
    EXPECT_THROW(run_task(builtin_registry(), scene.document, "FilterTiePoints", filter),
                 ValueError);
}

TEST(TiePoints, CriterionReprojectionError) {
    Scene scene;
    const std::size_t exact = scene.add_track(scene_point(1), all_views(), 0.0);
    const std::size_t small = scene.add_track(scene_point(2), all_views(), 1.0);
    const std::size_t large = scene.add_track(scene_point(3), all_views(), 5.0);
    Track no_point = scene.chunk->tie_points().tracks[exact];
    no_point.point.reset();
    scene.chunk->tie_points().tracks.push_back(no_point);

    const std::vector<double> values =
        sfm::tie_point_criterion_values(*scene.chunk, sfm::TiePointCriterion::ReprojectionError);
    ASSERT_EQ(values.size(), 4U);
    EXPECT_NEAR(values[exact], 0.0, 1e-3);
    EXPECT_NEAR(values[small], 1.0, 1e-2);
    EXPECT_NEAR(values[large], 5.0, 1e-2);
    EXPECT_TRUE(std::isnan(values[3]));
    EXPECT_EQ(sfm::tracks_above_threshold(values, 2.0), (std::vector<std::size_t>{large}));
    EXPECT_EQ(sfm::tracks_above_threshold(values, 0.5),
              (std::vector<std::size_t>{small, large}));
    EXPECT_TRUE(sfm::tracks_above_threshold(values, 100.0).empty());
}

TEST(TiePoints, CriterionImageCountAndAccuracy) {
    Scene scene;
    const std::size_t three = scene.add_track(scene_point(1), {0, 1, 2}, 0.0, 2.0F);
    const std::size_t six = scene.add_track(scene_point(2), all_views(), 0.0, 9.0F);
    const std::size_t two = scene.add_track(scene_point(3), {0, 5}, 0.0, 2.0F);

    const std::vector<double> counts =
        sfm::tie_point_criterion_values(*scene.chunk, sfm::TiePointCriterion::ImageCount);
    EXPECT_DOUBLE_EQ(counts[three], 3.0);
    EXPECT_DOUBLE_EQ(counts[six], 6.0);
    EXPECT_EQ(sfm::tracks_above_threshold(counts, 2.5),
              (std::vector<std::size_t>{three, six}));
    EXPECT_EQ(sfm::tracks_above_threshold(counts, 5.0), (std::vector<std::size_t>{six}));

    const std::vector<double> accuracy =
        sfm::tie_point_criterion_values(*scene.chunk, sfm::TiePointCriterion::ProjectionAccuracy);
    EXPECT_NEAR(accuracy[six], 9.0, 1e-6);
    EXPECT_NEAR(accuracy[two], 2.0, 1e-6);
    EXPECT_EQ(sfm::tracks_above_threshold(accuracy, 5.0), (std::vector<std::size_t>{six}));
}

TEST(TiePoints, CriterionReconstructionUncertainty) {
    Scene scene;
    const std::size_t narrow = scene.add_track(scene_point(1), {0, 1});
    const std::size_t wide = scene.add_track(scene_point(2), {0, 5});
    const std::size_t many = scene.add_track(scene_point(3), all_views());

    const std::vector<double> values = sfm::tie_point_criterion_values(
        *scene.chunk, sfm::TiePointCriterion::ReconstructionUncertainty);
    ASSERT_TRUE(std::isfinite(values[narrow]));
    ASSERT_TRUE(std::isfinite(values[wide]));
    EXPECT_GT(values[narrow], values[wide]);
    // The ratio is an axis ratio of the error ellipsoid, so it is never below 1
    // (more views do not necessarily lower it: they also tighten the other axes).
    EXPECT_GE(values[many], 1.0);
    EXPECT_GE(values[wide], 1.0);

    const double between = 0.5 * (values[narrow] + values[wide]);
    EXPECT_EQ(sfm::tracks_above_threshold(values, between), (std::vector<std::size_t>{narrow}));
}

TEST(TiePoints, CriterionNames) {
    for (const sfm::TiePointCriterion criterion :
         {sfm::TiePointCriterion::ReprojectionError,
          sfm::TiePointCriterion::ReconstructionUncertainty, sfm::TiePointCriterion::ImageCount,
          sfm::TiePointCriterion::ProjectionAccuracy}) {
        const auto parsed = sfm::parse_tie_point_criterion(sfm::tie_point_criterion_name(criterion));
        ASSERT_TRUE(parsed.has_value());
        EXPECT_EQ(*parsed, criterion);
    }
    EXPECT_EQ(sfm::parse_tie_point_criterion("reprojection_error").value(),
              sfm::TiePointCriterion::ReprojectionError);
    EXPECT_FALSE(sfm::parse_tie_point_criterion("nonsense").has_value());
}

TEST(TiePoints, TriangulateImportedCameras) {
    constexpr std::size_t kPoints = 200;
    Scene scene;
    // Imported poses and keypoints with pair matches, but no tie points yet.
    TiePoints& tie_points = scene.chunk->tie_points();
    for (std::size_t i = 0; i < kPoints; ++i) {
        scene.add_track(scene_point(i), all_views());
    }
    tie_points.tracks.clear();
    for (int a = 0; a < kCameras; ++a) {
        for (int b = a + 1; b < kCameras; ++b) {
            PairMatches pair;
            pair.camera_a = scene.camera_id(a);
            pair.camera_b = scene.camera_id(b);
            for (std::size_t i = 0; i < kPoints; ++i) {
                KeypointMatch match;
                match.index_a = static_cast<std::uint32_t>(i);
                match.index_b = static_cast<std::uint32_t>(i);
                pair.matches.push_back(match);
            }
            tie_points.matches.push_back(pair);
        }
    }

    Params params = make_params(builtin_registry().require("TriangulateTiePoints"));
    run_task(builtin_registry(), scene.document, "TriangulateTiePoints", params);

    ASSERT_FALSE(tie_points.tracks.empty());
    std::size_t reconstructed = 0;
    for (const Track& track : tie_points.tracks) {
        ASSERT_TRUE(track.point.has_value());
        // Keypoint index == point index in this fixture.
        const std::uint32_t index = track.observations.front().keypoint_index;
        const Eigen::Vector3d truth = scene_point(index);
        // 0.05 % of the camera distance (10 units) is 5e-3.
        if ((*track.point - truth).norm() < 5e-3) {
            ++reconstructed;
        }
    }
    EXPECT_GE(static_cast<double>(reconstructed), 0.9 * static_cast<double>(kPoints));
}

}  // namespace alphashape
