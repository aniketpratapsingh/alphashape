// test_pose_outliers.cpp -- the opt-in pose-outlier step of AlignCameras
// (sfm/pose_outliers.hpp) on synthetic blocks.
//
// A block of nadir cameras over random terrain is built in memory with exact
// poses and exact tie points. One camera's pose is then displaced by a large
// translation and rotation: the step must put it back (re-resection), disable it
// when it cannot, and leave a clean block, or any block with the options off,
// exactly as it was.
// Suites: PoseOutliers, PoseOutliersTask.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/utils/portable_rng.hpp"
#include "common/algorithm/feature/detect_features_task.hpp"  // keypoint_to_pixel
#include "common/algorithm/sfm/align_cameras_task.hpp"
#include "common/algorithm/sfm/pose_outliers.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape {
namespace {

constexpr int kWidth = 640;
constexpr int kHeight = 480;
constexpr double kFocal = 600.0;
constexpr double kPi = 3.14159265358979323846;

Calibration frame_calibration() {
    Calibration c;
    c.type = CameraType::Frame;
    c.width = kWidth;
    c.height = kHeight;
    c.f = kFocal;
    return c;
}

struct Layout {
    int cols = 7;
    int rows = 3;
    double spacing_x = 8.0;
    double spacing_y = 8.0;
    int n_points = 900;
    std::uint32_t seed = 11;
    double sigma = 0.3;  ///< pixel noise on every observation
};

/// Fills `chunk` with one sensor, `cols * rows` nadir cameras at about 30 m, the
/// keypoints every camera sees of the random terrain points, the tracks, and the
/// pairwise matches. When `aligned` the cameras are enabled at their true pose
/// and every track carries its true point; otherwise they are left unposed.
void fill_chunk(Chunk& chunk, const Layout& layout, bool aligned) {
    const Calibration cal = frame_calibration();
    Sensor sensor;
    sensor.label = "sensor";
    sensor.width = kWidth;
    sensor.height = kHeight;
    sensor.calibration = cal;
    chunk.sensors().push_back(sensor);

    std::mt19937 rng(layout.seed);
    const double x1 = layout.spacing_x * static_cast<double>(layout.cols - 1);
    const double y1 = layout.spacing_y * static_cast<double>(layout.rows - 1);
    std::vector<Eigen::Vector3d> points;
    for (int i = 0; i < layout.n_points; ++i) {
        const double x = rng::uniform_real(rng, -8.0, x1 + 8.0);
        const double y = rng::uniform_real(rng, -10.0, y1 + 10.0);
        const double z = rng::uniform_real(rng, 0.0, 6.0);
        points.emplace_back(x, y, z);
    }

    const int n_cams = layout.cols * layout.rows;
    std::vector<Transform> poses;
    for (int c = 0; c < n_cams; ++c) {
        const int col = c % layout.cols;
        const int row = c / layout.cols;
        const double jy = rng::uniform_real(rng, -0.5, 0.5);
        const double jz = rng::uniform_real(rng, -1.0, 1.0);
        const Eigen::Vector3d centre(layout.spacing_x * static_cast<double>(col),
                                     layout.spacing_y * static_cast<double>(row) + jy,
                                     30.0 + jz);
        const double tilt_x = rng::uniform_real(rng, -0.05, 0.05);
        const double tilt_y = rng::uniform_real(rng, -0.05, 0.05);
        const double yaw = rng::uniform_real(rng, -0.05, 0.05);
        Eigen::Matrix3d r_base;  // columns: right (+x), down (-y), forward (-z)
        r_base.col(0) = Eigen::Vector3d::UnitX();
        r_base.col(1) = -Eigen::Vector3d::UnitY();
        r_base.col(2) = -Eigen::Vector3d::UnitZ();
        const Eigen::Matrix3d r_tilt =
            (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
             Eigen::AngleAxisd(tilt_y, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(tilt_x, Eigen::Vector3d::UnitX()))
                .toRotationMatrix();
        const Eigen::Matrix3d r_world_to_cam = (r_tilt * r_base).transpose();
        Transform pose = Transform::Identity();
        pose.block<3, 3>(0, 0) = r_world_to_cam;
        pose.block<3, 1>(0, 3) = -r_world_to_cam * centre;
        poses.push_back(pose);
    }

    std::vector<std::vector<std::uint8_t>> visible(static_cast<std::size_t>(n_cams));
    for (int c = 0; c < n_cams; ++c) {
        Camera camera;
        camera.id = c;
        camera.sensor_id = 0;
        camera.label = "cam" + std::to_string(c);
        camera.enabled = aligned;
        if (aligned) {
            camera.pose = poses[static_cast<std::size_t>(c)];
        }
        chunk.reserve_id(camera.id);
        chunk.cameras().push_back(camera);

        KeypointSet set;
        set.camera_id = c;
        set.keypoints.resize(points.size());
        visible[static_cast<std::size_t>(c)].assign(points.size(), 0);
        const Transform& pose = poses[static_cast<std::size_t>(c)];
        const Eigen::Matrix3d rot = pose.block<3, 3>(0, 0);
        const Eigen::Vector3d trans = pose.block<3, 1>(0, 3);
        for (std::size_t p = 0; p < points.size(); ++p) {
            const Eigen::Vector3d p_cam = rot * points[p] + trans;
            if (!(p_cam.z() > 0.0)) {
                continue;
            }
            const Eigen::Vector2d px = cal.project(p_cam);
            if (px.x() < 0.0 || px.x() > kWidth || px.y() < 0.0 || px.y() > kHeight) {
                continue;
            }
            const double nx = rng::normal(rng, 0.0, layout.sigma);
            const double ny = rng::normal(rng, 0.0, layout.sigma);
            set.keypoints[p].x = static_cast<float>(px.x() + nx - 0.5);
            set.keypoints[p].y = static_cast<float>(px.y() + ny - 0.5);
            visible[static_cast<std::size_t>(c)][p] = 1;
        }
        set.descriptors.resize(set.keypoints.size());
        chunk.tie_points().keypoint_sets.push_back(std::move(set));
    }

    std::map<std::pair<std::int32_t, std::int32_t>, PairMatches> pairs;
    for (std::size_t p = 0; p < points.size(); ++p) {
        Track track;
        for (int c = 0; c < n_cams; ++c) {
            if (visible[static_cast<std::size_t>(c)][p] != 0) {
                track.observations.push_back(Observation{c, static_cast<std::uint32_t>(p)});
            }
        }
        if (track.observations.size() < 2) {
            continue;
        }
        if (aligned) {
            track.point = points[p];
        }
        for (std::size_t i = 0; i < track.observations.size(); ++i) {
            for (std::size_t j = i + 1; j < track.observations.size(); ++j) {
                PairMatches& pair = pairs[{track.observations[i].camera_id,
                                           track.observations[j].camera_id}];
                pair.camera_a = track.observations[i].camera_id;
                pair.camera_b = track.observations[j].camera_id;
                pair.matches.push_back(KeypointMatch{static_cast<std::uint32_t>(p),
                                                     static_cast<std::uint32_t>(p)});
            }
        }
        chunk.tie_points().tracks.push_back(std::move(track));
    }
    for (auto& [key, pair] : pairs) {
        (void)key;
        chunk.tie_points().matches.push_back(std::move(pair));
    }
}

Eigen::Vector3d centre_of(const Transform& pose) {
    const Eigen::Matrix3d rot = pose.block<3, 3>(0, 0);
    return -rot.transpose() * pose.block<3, 1>(0, 3);
}

/// Rotation difference in degrees between two world->camera poses.
double rotation_error_deg(const Transform& a, const Transform& b) {
    const Eigen::Matrix3d ra = a.block<3, 3>(0, 0);
    const Eigen::Matrix3d rb = b.block<3, 3>(0, 0);
    const Eigen::Matrix3d delta = ra * rb.transpose();
    return Eigen::AngleAxisd(delta).angle() * 180.0 / kPi;
}

/// Moves camera `index` by `shift` metres and rotates it by `degrees` about `axis`.
void displace(Chunk& chunk, std::size_t index, const Eigen::Vector3d& shift, double degrees,
              const Eigen::Vector3d& axis) {
    Camera& camera = chunk.cameras()[index];
    const Eigen::Matrix3d rot = camera.pose.block<3, 3>(0, 0);
    const Eigen::Matrix3d rot_new =
        Eigen::AngleAxisd(degrees * kPi / 180.0, axis.normalized()).toRotationMatrix() * rot;
    const Eigen::Vector3d centre = centre_of(camera.pose) + shift;
    camera.pose.block<3, 3>(0, 0) = rot_new;
    camera.pose.block<3, 1>(0, 3) = -rot_new * centre;
}

/// Leaves the camera observing only its first `keep` tracks.
void starve(Chunk& chunk, std::int32_t camera_id, std::size_t keep) {
    std::size_t seen = 0;
    for (Track& track : chunk.tie_points().tracks) {
        auto& obs = track.observations;
        const auto it = std::find_if(obs.begin(), obs.end(), [&](const Observation& o) {
            return o.camera_id == camera_id;
        });
        if (it == obs.end()) {
            continue;
        }
        if (seen++ >= keep) {
            obs.erase(it);
        }
    }
}

bool same_poses_and_points(const Chunk& a, const Chunk& b) {
    if (a.cameras().size() != b.cameras().size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.cameras().size(); ++i) {
        if (a.cameras()[i].enabled != b.cameras()[i].enabled ||
            a.cameras()[i].pose != b.cameras()[i].pose) {
            return false;
        }
    }
    return a.tie_points().tracks == b.tie_points().tracks;
}

constexpr std::size_t kBad = 9;  ///< the camera the tests damage

// ---------------------------------------------------------------------------
// The step on a block with exact tie points
// ---------------------------------------------------------------------------

TEST(PoseOutliers, DisplacedCameraIsResectedBackToTheTruth) {
    Chunk chunk("block");
    fill_chunk(chunk, Layout{}, true);
    const Chunk truth = chunk;
    displace(chunk, kBad, Eigen::Vector3d(5.0, -4.0, 3.0), 10.0, Eigen::Vector3d(0.3, 0.5, 0.8));
    ASSERT_GT((centre_of(chunk.cameras()[kBad].pose) - centre_of(truth.cameras()[kBad].pose)).norm(),
              6.0);

    sfm::PoseOutlierOptions options;
    options.re_resect = true;
    const sfm::PoseOutlierReport report = sfm::fix_pose_outliers(chunk, {}, options);

    ASSERT_EQ(report.actions.size(), 1U);
    const sfm::PoseOutlierAction& action = report.actions[0];
    EXPECT_EQ(action.label, "cam9");
    EXPECT_TRUE(action.kind == sfm::PoseOutlierAction::Kind::Resected);
    EXPECT_NE(action.reason.find("reprojection error"), std::string::npos) << action.reason;
    EXPECT_GT(action.error_before_px, 50.0);
    EXPECT_LT(action.error_after_px, 1.0);
    EXPECT_GT(action.inliers_after, action.inliers_before);

    const Camera& fixed = chunk.cameras()[kBad];
    EXPECT_TRUE(fixed.enabled);
    EXPECT_LT((centre_of(fixed.pose) - centre_of(truth.cameras()[kBad].pose)).norm(), 0.05);
    EXPECT_LT(rotation_error_deg(fixed.pose, truth.cameras()[kBad].pose), 0.05);
    // Every other camera is bit for bit what it was.
    for (std::size_t i = 0; i < chunk.cameras().size(); ++i) {
        if (i != kBad) {
            EXPECT_TRUE(chunk.cameras()[i].pose == truth.cameras()[i].pose) << "camera " << i;
            EXPECT_TRUE(chunk.cameras()[i].enabled);
        }
    }
    // The points the camera sees were triangulated again and sit on the truth.
    double worst = 0.0;
    for (std::size_t t = 0; t < chunk.tie_points().tracks.size(); ++t) {
        const Track& track = chunk.tie_points().tracks[t];
        const Track& exact = truth.tie_points().tracks[t];
        ASSERT_TRUE(track.point.has_value());
        worst = std::max(worst, (*track.point - *exact.point).norm());
    }
    EXPECT_LT(worst, 0.3);
}

TEST(PoseOutliers, DisplacedCameraIsDisabledWhenOnlyDisablingIsAsked) {
    Chunk chunk("block");
    fill_chunk(chunk, Layout{}, true);
    displace(chunk, kBad, Eigen::Vector3d(-6.0, 5.0, 2.0), 15.0, Eigen::Vector3d(1.0, 0.2, 0.1));

    sfm::PoseOutlierOptions options;
    options.disable = true;
    const sfm::PoseOutlierReport report = sfm::fix_pose_outliers(chunk, {}, options);

    ASSERT_EQ(report.actions.size(), 1U);
    EXPECT_TRUE(report.actions[0].kind == sfm::PoseOutlierAction::Kind::Disabled);
    EXPECT_FALSE(chunk.cameras()[kBad].enabled);
    EXPECT_TRUE(chunk.cameras()[kBad].pose == Transform::Identity());
    for (std::size_t i = 0; i < chunk.cameras().size(); ++i) {
        EXPECT_EQ(chunk.cameras()[i].enabled, i != kBad);
    }
    // A track that is left with fewer than two enabled views has no point.
    for (const Track& track : chunk.tie_points().tracks) {
        std::size_t enabled_views = 0;
        for (const Observation& o : track.observations) {
            enabled_views +=
                chunk.cameras()[static_cast<std::size_t>(o.camera_id)].enabled ? 1U : 0U;
        }
        if (enabled_views < 2) {
            EXPECT_FALSE(track.point.has_value());
        }
    }
}

TEST(PoseOutliers, CameraTooPoorlyObservedToResectIsDisabled) {
    Chunk chunk("block");
    fill_chunk(chunk, Layout{}, true);
    starve(chunk, static_cast<std::int32_t>(kBad), 6);
    displace(chunk, kBad, Eigen::Vector3d(5.0, 4.0, -3.0), 12.0, Eigen::Vector3d(0.0, 1.0, 0.3));
    const std::vector<std::pair<std::string, double>> flagged{{"cam9", 47.0}};

    // Re-resection alone cannot repair it (6 tie points), so it stays as it was.
    Chunk resect_only = chunk;
    sfm::PoseOutlierOptions options;
    options.re_resect = true;
    const sfm::PoseOutlierReport kept = sfm::fix_pose_outliers(resect_only, flagged, options);
    ASSERT_EQ(kept.actions.size(), 1U);
    EXPECT_TRUE(kept.actions[0].kind == sfm::PoseOutlierAction::Kind::Unchanged);
    EXPECT_NE(kept.actions[0].reason.find("georeference residual"), std::string::npos);
    EXPECT_TRUE(resect_only.cameras()[kBad].enabled);
    EXPECT_TRUE(resect_only.cameras()[kBad].pose == chunk.cameras()[kBad].pose);

    options.disable = true;
    const sfm::PoseOutlierReport report = sfm::fix_pose_outliers(chunk, flagged, options);
    ASSERT_EQ(report.actions.size(), 1U);
    EXPECT_TRUE(report.actions[0].kind == sfm::PoseOutlierAction::Kind::Disabled);
    EXPECT_FALSE(chunk.cameras()[kBad].enabled);
}

TEST(PoseOutliers, GeoreferenceFlaggedCameraWithAGoodPoseIsLeftAlone) {
    // The pose fits the block perfectly, only its reference is off (a bad tag,
    // not a bad pose): the camera is neither replaced nor disabled, whatever the
    // options, and is reported as a consistent reference.
    Chunk chunk("block");
    fill_chunk(chunk, Layout{}, true);
    const Chunk before = chunk;
    const std::vector<std::pair<std::string, double>> flagged{{"cam4", 47.0}};

    Chunk fix_only = chunk;
    sfm::PoseOutlierOptions options;
    options.re_resect = true;
    const sfm::PoseOutlierReport kept = sfm::fix_pose_outliers(fix_only, flagged, options);
    EXPECT_TRUE(kept.actions.empty());
    ASSERT_EQ(kept.consistent_references.size(), 1U);
    EXPECT_EQ(kept.consistent_references[0].first, "cam4");
    EXPECT_TRUE(same_poses_and_points(fix_only, before));

    options.disable = true;
    const sfm::PoseOutlierReport both = sfm::fix_pose_outliers(chunk, flagged, options);
    EXPECT_TRUE(both.actions.empty());
    EXPECT_EQ(both.consistent_references.size(), 1U);
    EXPECT_TRUE(chunk.cameras()[4].enabled);
    EXPECT_TRUE(same_poses_and_points(chunk, before));

    // Disabling alone behaves the same way.
    Chunk disable_only = before;
    sfm::PoseOutlierOptions only;
    only.disable = true;
    const sfm::PoseOutlierReport alone = sfm::fix_pose_outliers(disable_only, flagged, only);
    EXPECT_TRUE(alone.actions.empty());
    EXPECT_TRUE(disable_only.cameras()[4].enabled);
}

TEST(PoseOutliers, GeoreferenceFlaggedCameraWithADisplacedPoseIsResected) {
    // Flagged by its reference AND badly placed: re-resection repairs it.
    Chunk chunk("block");
    fill_chunk(chunk, Layout{}, true);
    const Chunk truth = chunk;
    displace(chunk, kBad, Eigen::Vector3d(5.0, -4.0, 3.0), 10.0, Eigen::Vector3d(0.3, 0.5, 0.8));
    sfm::PoseOutlierOptions options;
    options.re_resect = true;
    options.disable = true;
    const sfm::PoseOutlierReport report =
        sfm::fix_pose_outliers(chunk, {{"cam9", 47.0}}, options);
    ASSERT_EQ(report.actions.size(), 1U);
    EXPECT_TRUE(report.actions[0].kind == sfm::PoseOutlierAction::Kind::Resected);
    EXPECT_NE(report.actions[0].reason.find("georeference residual"), std::string::npos);
    EXPECT_LT((centre_of(chunk.cameras()[kBad].pose) -
               centre_of(truth.cameras()[kBad].pose)).norm(),
              0.05);
}

TEST(PoseOutliers, OptionsOffLeaveEvenADisplacedBlockUntouched) {
    Chunk chunk("block");
    fill_chunk(chunk, Layout{}, true);
    displace(chunk, kBad, Eigen::Vector3d(5.0, -4.0, 3.0), 10.0, Eigen::Vector3d(0.3, 0.5, 0.8));
    const Chunk before = chunk;
    const sfm::PoseOutlierReport report =
        sfm::fix_pose_outliers(chunk, {{"cam9", 47.0}}, sfm::PoseOutlierOptions{});
    EXPECT_TRUE(report.actions.empty());
    EXPECT_TRUE(same_poses_and_points(chunk, before));
}

TEST(PoseOutliers, CleanBlockIsUntouchedWithBothOptionsOn) {
    Chunk chunk("block");
    fill_chunk(chunk, Layout{}, true);
    const Chunk before = chunk;
    sfm::PoseOutlierOptions options;
    options.re_resect = true;
    options.disable = true;
    const sfm::PoseOutlierReport report = sfm::fix_pose_outliers(chunk, {}, options);
    EXPECT_TRUE(report.actions.empty());
    EXPECT_EQ(report.cameras_scored, 21U);
    EXPECT_LT(report.median_error_px, 1.0);
    EXPECT_TRUE(same_poses_and_points(chunk, before));
}

TEST(PoseOutliers, OnlyTheListedCamerasMayChange) {
    Chunk chunk("block");
    fill_chunk(chunk, Layout{}, true);
    displace(chunk, kBad, Eigen::Vector3d(5.0, -4.0, 3.0), 10.0, Eigen::Vector3d(0.3, 0.5, 0.8));
    const Chunk before = chunk;
    sfm::PoseOutlierOptions options;
    options.re_resect = true;
    options.disable = true;
    options.only_cameras = {0, 1, 2};
    const sfm::PoseOutlierReport report = sfm::fix_pose_outliers(chunk, {}, options);
    EXPECT_TRUE(report.actions.empty());
    EXPECT_TRUE(same_poses_and_points(chunk, before));
}

TEST(PoseOutliers, AWidespreadErrorIsNotTreatedAsSingleOutliers) {
    // Eight of 21 cameras displaced (more than a quarter): the block is bad as a
    // whole, not through single cameras, so nothing is changed.
    Chunk chunk("block");
    fill_chunk(chunk, Layout{}, true);
    for (std::size_t i = 0; i < 8; ++i) {
        displace(chunk, i, Eigen::Vector3d(3.0 + static_cast<double>(i % 4), -2.0, 1.0), 6.0,
                 Eigen::Vector3d(0.2, 0.4, 0.9));
    }
    const Chunk before = chunk;
    sfm::PoseOutlierOptions options;
    options.re_resect = true;
    options.disable = true;
    const sfm::PoseOutlierReport report = sfm::fix_pose_outliers(chunk, {}, options);
    EXPECT_TRUE(report.actions.empty());
    EXPECT_TRUE(same_poses_and_points(chunk, before));
}

// ---------------------------------------------------------------------------
// Through the AlignCameras task
// ---------------------------------------------------------------------------

Document unaligned_document() {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Layout layout;
    layout.cols = 12;
    layout.rows = 1;
    layout.spacing_x = 4.0;
    layout.n_points = 700;
    layout.seed = 61;
    fill_chunk(chunk, layout, false);
    return document;
}

void align(Document& document, bool fix, bool disable, bool set_params) {
    Params params = make_params(builtin_registry().require("AlignCameras"));
    if (set_params) {
        params.set("fix_pose_outliers", ParamValue{fix});
        params.set("disable_pose_outliers", ParamValue{disable});
    }
    run_task(builtin_registry(), document, "AlignCameras", params);
}

TEST(PoseOutliersTask, OptionsAreDeclaredOffAndOnACleanBlockChangeNothing) {
    const Params defaults = make_params(builtin_registry().require("AlignCameras"));
    EXPECT_FALSE(defaults.get_bool("fix_pose_outliers"));
    EXPECT_FALSE(defaults.get_bool("disable_pose_outliers"));

    Document plain = unaligned_document();
    align(plain, false, false, false);
    Document explicit_off = unaligned_document();
    align(explicit_off, false, false, true);
    Document checked = unaligned_document();
    align(checked, true, true, true);

    const Chunk& a = *plain.active_chunk();
    const Chunk& b = *explicit_off.active_chunk();
    const Chunk& c = *checked.active_chunk();
    std::size_t enabled = 0;
    for (const Camera& camera : a.cameras()) {
        enabled += camera.enabled ? 1U : 0U;
    }
    ASSERT_EQ(enabled, 12U);
    EXPECT_TRUE(same_poses_and_points(a, b));
    EXPECT_TRUE(same_poses_and_points(a, c));
    for (const auto& item : c.meta().items) {
        EXPECT_NE(item.first.rfind("align/pose_outlier", 0), 0U) << item.first;
    }
}

}  // namespace
}  // namespace alphashape
