// Rolling-shutter compensation in bundle adjustment (suite RollingShutter).
//
// A synthetic sequence: a camera translates diagonally across the scene (so the rows a
// point falls on change from frame to frame, which is what makes the readout observable) while
// turning slowly about its vertical axis, and every frame is exposed row by row
// over a readout time that is a sizeable fraction of the gap to the next frame.
// The ground truth is the exact trajectory, so the data follow the physical
// model; the solver only sees the frame-start poses it is asked to refine.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"
#include "common/algorithm/sfm/bundle_adjustment.hpp"
#include "model/camera/calibration.hpp"
#include "model/camera/rolling_shutter.hpp"
#include "test_rng_helpers.hpp"

namespace alphashape::sfm {
namespace {

constexpr int kWidth = 800;
constexpr int kHeight = 600;
constexpr double kFocal = 700.0;
constexpr double kFrameGap = 0.1;     // seconds between frame starts
constexpr double kVelocityX = 6.0;    // metres per second along +X
constexpr double kVelocityY = 8.0;    // metres per second along +Y (image down)
constexpr double kYawRate = 0.02;     // radians per second
constexpr double kReadout = 0.05;     // seconds, the true full-frame readout
constexpr std::size_t kCameras = 12;

struct Trajectory {
    Eigen::Matrix3d R0 = Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitX()).toRotationMatrix();

    BAPose pose_at(double t) const {
        BAPose pose;
        pose.R = Eigen::AngleAxisd(kYawRate * t, Eigen::Vector3d::UnitY()).toRotationMatrix() * R0;
        pose.t = -pose.R * Eigen::Vector3d(kVelocityX * t, kVelocityY * t, 0.0);
        return pose;
    }
};

struct Scene {
    BAProblem problem;  ///< global shutter, perturbed start; no rolling-shutter data
    std::vector<BAPose> truth;
    std::vector<Eigen::Vector3d> centres;
};

Calibration make_calibration() {
    Calibration c;
    c.type = CameraType::Frame;
    c.width = kWidth;
    c.height = kHeight;
    c.f = kFocal;
    return c;
}

/// Row-by-row exposure of a world point: the pixel at which camera `index`
/// records it when the readout runs in `direction`. False when it falls outside
/// the image.
bool expose(const Trajectory& trajectory, double frame_start, int direction,
            const Calibration& cal, const Eigen::Vector3d& point, Eigen::Vector2d* pixel) {
    RollingShutter rs;
    rs.enabled = true;
    rs.readout_time_s = kReadout;
    rs.direction = direction;
    double offset = 0.0;
    Eigen::Vector2d px(0.0, 0.0);
    for (int iteration = 0; iteration < 12; ++iteration) {
        const BAPose pose = trajectory.pose_at(frame_start + offset);
        const Eigen::Vector3d p_cam = pose.R * point + pose.t;
        if (!(p_cam.z() > 0.0)) {
            return false;
        }
        px = cal.project(p_cam);
        offset = rs.exposure_offset_s(px.y(), kHeight);
    }
    *pixel = px;
    return px.x() > 2.0 && px.x() < kWidth - 2.0 && px.y() > 2.0 && px.y() < kHeight - 2.0;
}

/// `known_trajectory` fixes every frame-start pose at the truth (a survey-grade
/// trajectory); otherwise the first two poses are the fixed gauge and the rest
/// start perturbed and are free.
Scene make_scene(int direction, std::uint32_t seed, bool known_trajectory = false) {
    Scene scene;
    const Trajectory trajectory{};
    const Calibration cal = make_calibration();
    std::mt19937 rng(seed);
    const auto dx = [](std::mt19937& g) { return rng::uniform_real(g, -3.0, 10.0); };
    const auto dy = [](std::mt19937& g) { return rng::uniform_real(g, -4.0, 14.0); };
    const auto dz = [](std::mt19937& g) { return rng::uniform_real(g, 8.0, 14.0); };
    std::vector<Eigen::Vector3d> true_points;
    for (int i = 0; i < 500; ++i) {
        true_points.push_back(test_rng::draw3(rng, dx, dy, dz));
    }

    BAProblem& problem = scene.problem;
    problem.calibrations.push_back(cal);
    problem.camera_sensor.assign(kCameras, 0);
    const auto jitter = [](std::mt19937& g) { return rng::normal(g, 0.0, 1.0); };
    for (std::size_t c = 0; c < kCameras; ++c) {
        const double t0 = kFrameGap * static_cast<double>(c);
        const BAPose truth = trajectory.pose_at(t0);
        scene.truth.push_back(truth);
        scene.centres.push_back(Eigen::Vector3d(kVelocityX * t0, kVelocityY * t0, 0.0));
        BAPose start = truth;
        if (c >= 2 && !known_trajectory) {
            const Eigen::Vector3d turn = 0.005 * test_rng::draw3(rng, jitter, jitter, jitter);
            const Eigen::Vector3d move = 0.03 * test_rng::draw3(rng, jitter, jitter, jitter);
            start.R = Eigen::AngleAxisd(turn.norm(), turn.normalized()).toRotationMatrix() * truth.R;
            start.t = truth.t + move;
        }
        problem.poses.push_back(start);
    }
    problem.fixed_pose.assign(kCameras, known_trajectory ? 1 : 0);
    problem.fixed_pose[0] = 1;
    problem.fixed_pose[1] = 1;

    const auto noise = [](std::mt19937& g) { return rng::normal(g, 0.0, 0.05); };
    std::vector<std::vector<std::pair<std::size_t, Eigen::Vector2d>>> seen(true_points.size());
    for (std::size_t c = 0; c < kCameras; ++c) {
        for (std::size_t p = 0; p < true_points.size(); ++p) {
            Eigen::Vector2d px;
            if (expose(trajectory, kFrameGap * static_cast<double>(c), direction, cal,
                       true_points[p], &px)) {
                seen[p].emplace_back(c, px + test_rng::draw2(rng, noise, noise));
            }
        }
    }
    const auto spread = [](std::mt19937& g) { return rng::normal(g, 0.0, 0.05); };
    for (std::size_t p = 0; p < true_points.size(); ++p) {
        if (seen[p].size() < 3) {
            continue;
        }
        const std::size_t index = problem.points.size();
        problem.points.push_back(true_points[p] + test_rng::draw3(rng, spread, spread, spread));
        for (const auto& [camera, pixel] : seen[p]) {
            BAObservation obs;
            obs.camera = camera;
            obs.point = index;
            obs.pixel = pixel;
            problem.observations.push_back(obs);
        }
    }

    return scene;
}

void add_rolling_shutter(BAProblem& problem, int direction, double readout, bool fit) {
    RollingShutter rs;
    rs.enabled = true;
    rs.readout_time_s = readout;
    rs.direction = direction;
    problem.rolling_shutter.assign(1, rs);
    problem.camera_motion.assign(kCameras, BACameraMotion{});
    for (std::size_t c = 0; c < kCameras; ++c) {
        if (c + 1 < kCameras) {
            problem.camera_motion[c].partner = static_cast<int>(c + 1);
            problem.camera_motion[c].dt_s = kFrameGap;
        } else {
            problem.camera_motion[c].partner = static_cast<int>(c - 1);
            problem.camera_motion[c].dt_s = -kFrameGap;
        }
    }
    problem.fit_rolling_shutter.assign(1, fit ? 1 : 0);
}

BAOptions solver_options() {
    BAOptions options;
    options.loss_scale_px = 0.0;  // plain least squares: the noise is Gaussian
    options.max_iterations = 200;
    options.num_threads = 1;
    options.function_tolerance = 1e-12;
    return options;
}

/// Mean distance between the estimated and true frame-start camera centres,
/// over the cameras that are free in the solve.
double centre_error(const Scene& scene, const BAProblem& solved) {
    double sum = 0.0;
    std::size_t count = 0;
    for (std::size_t c = 2; c < kCameras; ++c) {
        const Eigen::Vector3d centre = -solved.poses[c].R.transpose() * solved.poses[c].t;
        sum += (centre - scene.centres[c]).norm();
        ++count;
    }
    return sum / static_cast<double>(count);
}

TEST(RollingShutter, ReducesError) {
    for (const int direction : {1, -1}) {
        const Scene scene = make_scene(direction, 21);
        ASSERT_GT(scene.problem.observations.size(), 1500U);

        BAProblem plain = scene.problem;
        const BAReport plain_report = bundle_adjust(plain, solver_options());
        ASSERT_TRUE(plain_report.usable);

        BAProblem compensated = scene.problem;
        add_rolling_shutter(compensated, direction, kReadout, false);
        const BAReport rs_report = bundle_adjust(compensated, solver_options());
        ASSERT_TRUE(rs_report.usable);

        const double plain_error = centre_error(scene, plain);
        const double rs_error = centre_error(scene, compensated);
        // The uncompensated solve is visibly biased; the compensated one is not.
        EXPECT_GT(plain_error, 0.005) << "direction " << direction;
        EXPECT_LE(rs_error, 0.4 * plain_error) << "direction " << direction;
        EXPECT_LT(rs_report.final_rms_px, 0.15) << "direction " << direction;
    }
}

TEST(RollingShutter, FitRecoversLineDelay) {
    // With the trajectory known (the readout is only observable against motion
    // the structure cannot absorb), the solve finds the readout from the rows.
    const Scene scene = make_scene(1, 33, true);
    BAProblem problem = scene.problem;
    // Start 20% below the true readout and let the solve find it.
    add_rolling_shutter(problem, 1, 0.8 * kReadout, true);
    const BAReport report = bundle_adjust(problem, solver_options());
    ASSERT_TRUE(report.usable);

    const double true_line_delay = kReadout / static_cast<double>(kHeight);
    EXPECT_NEAR(problem.rolling_shutter[0].line_delay_s, true_line_delay, 0.1 * true_line_delay);
    EXPECT_NEAR(problem.rolling_shutter[0].readout_time_s, kReadout, 0.1 * kReadout);
    ASSERT_EQ(report.rolling_shutter_readout_s.size(), 1U);
    EXPECT_NEAR(report.rolling_shutter_readout_s[0], kReadout, 0.1 * kReadout);
    EXPECT_LT(report.final_rms_px, 0.15);
}

TEST(RollingShutter, DisabledIsIdentity) {
    const Scene scene = make_scene(1, 5);
    BAProblem reference = scene.problem;
    const BAReport reference_report = bundle_adjust(reference, solver_options());

    // Every way of switching the model off must reproduce the plain solve bit
    // for bit: the data present but disabled, enabled with no readout to apply,
    // and no partner information at all.
    for (int variant = 0; variant < 3; ++variant) {
        BAProblem problem = scene.problem;
        if (variant == 0) {
            add_rolling_shutter(problem, 1, kReadout, true);
            problem.rolling_shutter[0].enabled = false;
        } else if (variant == 1) {
            add_rolling_shutter(problem, 1, 0.0, false);
        } else {
            add_rolling_shutter(problem, 1, kReadout, false);
            problem.camera_motion.assign(kCameras, BACameraMotion{});
        }
        const BAReport report = bundle_adjust(problem, solver_options());
        EXPECT_EQ(report.final_rms_px, reference_report.final_rms_px) << "variant " << variant;
        EXPECT_EQ(report.iterations, reference_report.iterations) << "variant " << variant;
        for (std::size_t c = 0; c < kCameras; ++c) {
            EXPECT_TRUE(problem.poses[c].R == reference.poses[c].R) << "variant " << variant;
            EXPECT_TRUE(problem.poses[c].t == reference.poses[c].t) << "variant " << variant;
        }
        for (std::size_t p = 0; p < problem.points.size(); ++p) {
            ASSERT_TRUE(problem.points[p] == reference.points[p]) << "variant " << variant;
        }
    }
}

TEST(RollingShutter, ExposureTimeFollowsDirection) {
    RollingShutter rs;
    rs.enabled = true;
    rs.readout_time_s = 0.03;
    EXPECT_DOUBLE_EQ(rs.exposure_offset_s(0.0, 600), 0.0);
    EXPECT_DOUBLE_EQ(rs.exposure_offset_s(600.0, 600), 0.03);
    EXPECT_DOUBLE_EQ(rs.exposure_offset_s(300.0, 600), 0.015);
    rs.direction = -1;
    EXPECT_DOUBLE_EQ(rs.exposure_offset_s(0.0, 600), 0.03);
    EXPECT_DOUBLE_EQ(rs.exposure_offset_s(600.0, 600), 0.0);
    // The per-row delay stands in for the readout when that is unset.
    RollingShutter by_line;
    by_line.line_delay_s = 1e-4;
    EXPECT_DOUBLE_EQ(by_line.exposure_offset_s(600.0, 600), 0.06);
}

TEST(RollingShutter, PoseInterpolationEndpoints) {
    const Trajectory trajectory{};
    const BAPose a = trajectory.pose_at(0.0);
    const BAPose b = trajectory.pose_at(0.1);
    Eigen::Matrix3d R;
    Eigen::Vector3d t;
    interpolate_pose(a.R, a.t, b.R, b.t, 0.0, &R, &t);
    EXPECT_TRUE(R == a.R);
    EXPECT_TRUE(t == a.t);
    interpolate_pose(a.R, a.t, b.R, b.t, 1.0, &R, &t);
    EXPECT_LT((R - b.R).norm(), 1e-12);
    EXPECT_LT((t - b.t).norm(), 1e-12);
    // Half way equals the pose halfway along the (constant-rate) trajectory.
    const BAPose mid = trajectory.pose_at(0.05);
    interpolate_pose(a.R, a.t, b.R, b.t, 0.5, &R, &t);
    EXPECT_LT((R - mid.R).norm(), 1e-9);
    EXPECT_LT((t - mid.t).norm(), 2e-3);
}

}  // namespace
}  // namespace alphashape::sfm
