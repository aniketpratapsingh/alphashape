// Spherical (equirectangular) camera model and its use in alignment (suite
// Spherical). The fisheye block test lives here too: it exercises the same
// "the bearing-based pipeline never assumes a frame camera" property.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"
#include "common/algorithm/calibration/calibration_io.hpp"
#include "common/algorithm/sfm/structure_builder.hpp"
#include "common/io/doc_xml_common.hpp"
#include "model/camera/calibration.hpp"
#include "test_rng_helpers.hpp"

namespace alphashape {
namespace {

using sfm::AbsolutePose;
using sfm::BuilderCamera;
using sfm::BuilderInput;
using sfm::BuilderOptions;
using sfm::BuilderResult;

constexpr double kPi = 3.14159265358979323846;

Calibration spherical_calibration(int width = 1024, int height = 512) {
    Calibration c;
    c.type = CameraType::Spherical;
    c.width = width;
    c.height = height;
    c.f = static_cast<double>(width) / (2.0 * kPi);
    return c;
}

class Spherical : public ::testing::Test {
protected:
    void TearDown() override {
        for (const std::string& file : files_) {
            std::error_code ec;
            std::filesystem::remove(file, ec);
        }
    }
    std::string path(const std::string& suffix) {
        files_.push_back(platform::unique_temp_path("alphashape_sph_", suffix));
        return files_.back();
    }

private:
    std::vector<std::string> files_;
};

TEST_F(Spherical, ProjectUnprojectRoundTrip) {
    // Plain equirectangular and a lens with the 2-term angle polynomial plus an
    // offset principal point: both must invert to better than 1e-6 px on a grid.
    Calibration plain = spherical_calibration();
    Calibration poly = spherical_calibration();
    poly.k1 = 0.004;
    poly.k2 = -0.00001;
    poly.cx = 2.5;
    poly.cy = -1.75;
    for (const Calibration& cal : {plain, poly}) {
        double worst = 0.0;
        for (int row = 1; row < 64; ++row) {
            for (int col = 1; col < 128; ++col) {
                const Eigen::Vector2d pixel(cal.width * (col / 128.0), cal.height * (row / 64.0));
                const Eigen::Vector3d ray = cal.unproject(pixel);
                ASSERT_NEAR(ray.norm(), 1.0, 1e-12);
                Eigen::Vector2d back;
                ASSERT_TRUE(cal.try_project(ray * 7.5, &back));
                worst = std::max(worst, (back - pixel).norm());
            }
        }
        EXPECT_LE(worst, 1e-6);
    }
    // The map is the textbook one: +Z forward lands at the image centre, +X to
    // the right of it, +Y below it.
    const Eigen::Vector2d centre = plain.project(Eigen::Vector3d(0, 0, 1));
    EXPECT_NEAR(centre.x(), 512.0, 1e-9);
    EXPECT_NEAR(centre.y(), 256.0, 1e-9);
    EXPECT_GT(plain.project(Eigen::Vector3d(1, 0, 1)).x(), centre.x());
    EXPECT_GT(plain.project(Eigen::Vector3d(0, 1, 1)).y(), centre.y());
    // Behind the camera is valid for a panorama: longitude +-pi, the seam.
    Eigen::Vector2d behind;
    EXPECT_TRUE(plain.try_project(Eigen::Vector3d(0.001, 0, -1), &behind));
    EXPECT_NEAR(behind.x(), 1024.0, 0.5);
}

TEST_F(Spherical, PolarAxisDoesNotProject) {
    const Calibration cal = spherical_calibration();
    Eigen::Vector2d pixel(-1.0, -1.0);
    EXPECT_FALSE(cal.try_project(Eigen::Vector3d(0, 1, 0), &pixel));
    EXPECT_FALSE(cal.try_project(Eigen::Vector3d(0, -3, 0), &pixel));
    EXPECT_FALSE(cal.try_project(Eigen::Vector3d::Zero(), &pixel));
    EXPECT_EQ(pixel.x(), -1.0);  // untouched on failure
    EXPECT_THROW(cal.project(Eigen::Vector3d(0, 1, 0)), ValueError);
    // Just off the axis is fine and lands on the top/bottom pixel row.
    EXPECT_TRUE(cal.try_project(Eigen::Vector3d(1e-9, -1, 0), &pixel));
    EXPECT_NEAR(pixel.y(), 0.0, 1e-3);
}

TEST_F(Spherical, CalibrationRoundTrip) {
    Calibration cal = spherical_calibration(2048, 1024);
    cal.cx = 3.5;
    cal.cy = -2.25;
    cal.k1 = 0.01;
    cal.k2 = -0.002;

    // Our own XML and JSON files keep the type and every coefficient.
    for (const CalibrationFormat format : {CalibrationFormat::Xml, CalibrationFormat::Json}) {
        const std::string file = path(format == CalibrationFormat::Xml ? ".xml" : ".json");
        EXPECT_TRUE(save_calibration(file, cal, format).empty());
        const CalibrationFileResult loaded = load_calibration(file, format);
        EXPECT_EQ(loaded.calibration.type, CameraType::Spherical);
        EXPECT_TRUE(loaded.calibration == cal);
    }
    // The OpenCV pinhole formats cannot hold it, and say so.
    EXPECT_THROW(save_calibration(path(".xml"), cal, CalibrationFormat::OpenCvXml), ValueError);

    // doc.xml spelling.
    EXPECT_EQ(docxml::camera_type_name(CameraType::Spherical), "spherical");
    EXPECT_EQ(docxml::parse_camera_type("spherical"), CameraType::Spherical);

    // A half-resolution copy sees the same directions at half the pixel
    // coordinates.
    const Calibration half = scaled_calibration(cal, 2);
    EXPECT_EQ(half.type, CameraType::Spherical);
    EXPECT_EQ(half.width, 1024);
    EXPECT_EQ(half.height, 512);
    for (int i = 0; i < 40; ++i) {
        const Eigen::Vector3d dir(std::sin(0.31 * i), 0.4 * std::cos(0.7 * i), std::cos(0.31 * i));
        const Eigen::Vector2d full_px = cal.project(dir);
        const Eigen::Vector2d half_px = half.project(dir);
        EXPECT_NEAR(half_px.x(), full_px.x() / 2.0, 1e-9);
        EXPECT_NEAR(half_px.y(), full_px.y() / 2.0, 1e-9);
    }
}

// ---------------------------------------------------------------------------
// Synthetic blocks
// ---------------------------------------------------------------------------

struct Scene {
    BuilderInput input;
    std::vector<AbsolutePose> true_poses;
};

AbsolutePose look_at(const Eigen::Vector3d& centre, const Eigen::Vector3d& target) {
    const Eigen::Vector3d forward = (target - centre).normalized();
    const Eigen::Vector3d right = forward.cross(Eigen::Vector3d::UnitY()).normalized();
    const Eigen::Vector3d up = right.cross(forward);
    Eigen::Matrix3d r_wc;
    r_wc.col(0) = right;
    r_wc.col(1) = -up;
    r_wc.col(2) = forward;
    AbsolutePose pose;
    pose.R = r_wc.transpose();
    pose.t = -pose.R * centre;
    return pose;
}

/// Project every point through every camera, keep what the model accepts and
/// what lands inside the image, add noise, and build tracks/matches from the
/// ground truth (one track per point seen twice or more).
void observe(Scene& scene, const Calibration& cal, const std::vector<Eigen::Vector3d>& points,
             double sigma_px, std::mt19937& rng) {
    const std::size_t n_cameras = scene.true_poses.size();
    const auto noise = [sigma_px](std::mt19937& g) { return rng::normal(g, 0.0, sigma_px); };
    std::vector<std::vector<std::uint8_t>> visible(n_cameras);
    for (std::size_t c = 0; c < n_cameras; ++c) {
        BuilderCamera bc;
        bc.id = static_cast<std::int32_t>(c);
        bc.calibration = cal;
        bc.pixels.assign(points.size(), Eigen::Vector2d(0.0, 0.0));
        visible[c].assign(points.size(), 0);
        for (std::size_t p = 0; p < points.size(); ++p) {
            const Eigen::Vector3d p_cam = scene.true_poses[c].R * points[p] + scene.true_poses[c].t;
            Eigen::Vector2d px;
            if (!cal.try_project(p_cam, &px)) {
                continue;
            }
            if (cal.type != CameraType::Spherical && !(p_cam.z() > 0.0)) {
                continue;
            }
            if (px.x() < 1.0 || px.x() > cal.width - 1.0 || px.y() < 1.0 ||
                px.y() > cal.height - 1.0) {
                continue;
            }
            visible[c][p] = 1;
            bc.pixels[p] = px + test_rng::draw2(rng, noise, noise);
        }
        scene.input.cameras.push_back(bc);
    }
    std::vector<std::size_t> track_point;
    for (std::size_t p = 0; p < points.size(); ++p) {
        Track track;
        for (std::size_t c = 0; c < n_cameras; ++c) {
            if (visible[c][p] != 0) {
                track.observations.push_back(
                    Observation{static_cast<std::int32_t>(c), static_cast<std::uint32_t>(p)});
            }
        }
        if (track.observations.size() >= 2) {
            track_point.push_back(p);
            scene.input.tracks.push_back(track);
        }
    }
    for (std::size_t i = 0; i < n_cameras; ++i) {
        for (std::size_t j = i + 1; j < n_cameras; ++j) {
            PairMatches pair;
            pair.camera_a = static_cast<std::int32_t>(i);
            pair.camera_b = static_cast<std::int32_t>(j);
            for (const std::size_t p : track_point) {
                if (visible[i][p] != 0 && visible[j][p] != 0) {
                    pair.matches.push_back(KeypointMatch{static_cast<std::uint32_t>(p),
                                                         static_cast<std::uint32_t>(p)});
                }
            }
            if (!pair.matches.empty()) {
                scene.input.matches.push_back(pair);
            }
        }
    }
}

/// RMS reprojection error (px) of every observation of a placed point, over the
/// registered cameras, measured with the engine's own projection.
double block_rms(const Scene& scene, const BuilderResult& result, std::size_t* observations) {
    double sum = 0.0;
    std::size_t count = 0;
    for (std::size_t t = 0; t < scene.input.tracks.size(); ++t) {
        if (!result.points[t].has_value()) {
            continue;
        }
        for (const Observation& o : scene.input.tracks[t].observations) {
            const std::size_t c = static_cast<std::size_t>(o.camera_id);
            if (!result.poses[c].has_value()) {
                continue;
            }
            const BuilderCamera& cam = scene.input.cameras[c];
            const Eigen::Vector3d p_cam =
                result.poses[c]->R * *result.points[t] + result.poses[c]->t;
            Eigen::Vector2d px;
            if (!cam.calibration.try_project(p_cam, &px)) {
                sum += 1e6;
                ++count;
                continue;
            }
            sum += (px - cam.pixels[o.keypoint_index]).squaredNorm();
            ++count;
        }
    }
    *observations = count;
    return count == 0 ? 1e9 : std::sqrt(sum / static_cast<double>(count));
}

TEST_F(Spherical, AlignFisheyeBlock) {
    Calibration cal;
    cal.type = CameraType::Fisheye;
    cal.width = 800;
    cal.height = 600;
    cal.f = 260.0;  // about +-81 degrees along the diagonal: well past a frame camera
    std::mt19937 rng(7);
    const auto dx = [](std::mt19937& g) { return rng::uniform_real(g, -6.0, 6.0); };
    const auto dz = [](std::mt19937& g) { return rng::uniform_real(g, -2.5, 2.5); };
    std::vector<Eigen::Vector3d> points;
    for (int i = 0; i < 700; ++i) {
        points.push_back(test_rng::draw3(rng, dx, dx, dz));
    }
    Scene scene;
    const int n_cameras = 14;
    for (int c = 0; c < n_cameras; ++c) {
        const double a = -0.3 * kPi + 0.6 * kPi * c / (n_cameras - 1);
        const Eigen::Vector3d centre = 11.0 * Eigen::Vector3d(std::sin(a), 0.0, std::cos(a));
        scene.true_poses.push_back(look_at(centre, Eigen::Vector3d::Zero()));
    }
    observe(scene, cal, points, 0.3, rng);

    const BuilderResult result = sfm::build_incremental(scene.input, BuilderOptions{});
    EXPECT_GE(static_cast<double>(result.registered), 0.95 * n_cameras);
    std::size_t used = 0;
    EXPECT_LE(block_rms(scene, result, &used), 1.0);
    EXPECT_GT(used, 1000U);
}

TEST_F(Spherical, FullBlock) {
    const Calibration cal = spherical_calibration();
    std::mt19937 rng(11);
    // Points on a thick shell around the rig, so every panorama sees all of them.
    const auto unit = [](std::mt19937& g) { return rng::uniform_real(g, -1.0, 1.0); };
    const auto radius = [](std::mt19937& g) { return rng::uniform_real(g, 6.0, 14.0); };
    std::vector<Eigen::Vector3d> points;
    while (points.size() < 600) {
        const Eigen::Vector3d d = test_rng::draw3(rng, unit, unit, unit);
        if (d.norm() < 0.2 || d.norm() > 1.0) {
            continue;
        }
        const double r = radius(rng);
        points.push_back(d.normalized() * r);
    }
    Scene scene;
    const int n_cameras = 16;
    const auto tilt = [](std::mt19937& g) { return rng::uniform_real(g, -0.25, 0.25); };
    for (int c = 0; c < n_cameras; ++c) {
        const double a = 2.0 * kPi * c / n_cameras;
        const Eigen::Vector3d centre(3.0 * std::cos(a), 0.4 * std::sin(3.0 * a),
                                     3.0 * std::sin(a));
        const Eigen::Vector3d axis = test_rng::draw3(rng, tilt, tilt, tilt);
        const Eigen::Matrix3d r_wc =
            Eigen::AngleAxisd(axis.norm(), axis.normalized()).toRotationMatrix() *
            Eigen::AngleAxisd(a, Eigen::Vector3d::UnitY()).toRotationMatrix();
        AbsolutePose pose;
        pose.R = r_wc.transpose();
        pose.t = -pose.R * centre;
        scene.true_poses.push_back(pose);
    }
    observe(scene, cal, points, 0.3, rng);

    const BuilderResult result = sfm::build_incremental(scene.input, BuilderOptions{});
    EXPECT_GE(static_cast<double>(result.registered), 0.95 * n_cameras);
    std::size_t used = 0;
    EXPECT_LE(block_rms(scene, result, &used), 1.0);
    EXPECT_GT(used, 3000U);
}

}  // namespace
}  // namespace alphashape
