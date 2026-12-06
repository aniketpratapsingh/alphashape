// Tests for the COLMAP model reader/writer and the SfM evaluator
// (engine/tools/colmap_io.*, sfm_eval.*). Everything is synthetic.

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "common/algorithm/sfm/similarity.hpp"
#include "colmap_io.hpp"
#include "sfm_eval.hpp"

namespace alphashape::eval {
namespace {

constexpr int kWidth = 1000;
constexpr int kHeight = 800;
constexpr double kFocal = 900.0;

// A reference block: a 5 x 4 grid of cameras above a lattice of points, every
// camera slightly rotated differently, each image carrying the observations of
// the points it sees. Observations are produced with the same camera model the
// evaluator projects through, so a perfect estimate scores zero.
ColmapModel make_reference() {
    ColmapModel model;
    ColmapCamera cam;
    cam.id = 1;
    cam.model = "PINHOLE";
    cam.width = kWidth;
    cam.height = kHeight;
    cam.params = {kFocal, kFocal, kWidth / 2.0, kHeight / 2.0};
    model.cameras[1] = cam;

    std::uint64_t pid = 1;
    for (int ix = 0; ix < 9; ++ix) {
        for (int iy = 0; iy < 7; ++iy) {
            ColmapPoint3D p;
            p.id = pid++;
            p.xyz = Eigen::Vector3d(-4.0 + ix + 0.3 * std::sin(1.7 * ix + iy),
                                    -3.0 + iy + 0.3 * std::cos(2.3 * iy + ix),
                                    0.5 * std::sin(0.9 * (ix + 2 * iy)));
            p.rgb[0] = 10;
            p.rgb[1] = 20;
            p.rgb[2] = 30;
            p.error = 0.25;
            model.points[p.id] = p;
        }
    }

    const Calibration calib = Calibration::initial(CameraType::Frame, kWidth, kHeight, kFocal);
    std::uint32_t image_id = 1;
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 4; ++j) {
            ColmapImage img;
            img.id = image_id++;
            img.camera_id = 1;
            img.name = "dir/IMG_" + std::to_string(img.id) + ".JPG";
            img.R = (Eigen::AngleAxisd(0.04 * (i - 2), Eigen::Vector3d::UnitY()) *
                     Eigen::AngleAxisd(0.05 * (j - 1.5), Eigen::Vector3d::UnitX()))
                        .toRotationMatrix();
            const Eigen::Vector3d centre(2.0 * (i - 2), 2.0 * (j - 1.5), -12.0 + 0.2 * i);
            img.t = -img.R * centre;
            for (const auto& [id, pt] : model.points) {
                const Eigen::Vector3d pc = img.R * pt.xyz + img.t;
                if (pc.z() <= 0.0) {
                    continue;
                }
                const Eigen::Vector2d px = calib.project(pc);
                if (px.x() < 0 || px.y() < 0 || px.x() >= kWidth || px.y() >= kHeight) {
                    continue;
                }
                img.points2d.push_back({px.x(), px.y(), static_cast<std::int64_t>(id)});
            }
            model.images[img.id] = img;
        }
    }
    return model;
}

// Our estimate: the reference expressed in a frame related to it by `sim`
// (reference = sim(ours)). Poses absorb the scale; pinhole projection does not
// depend on it.
std::vector<EvalCamera> make_estimate(const ColmapModel& ref, const sfm::Similarity& sim) {
    const Calibration calib = Calibration::initial(CameraType::Frame, kWidth, kHeight, kFocal);
    std::vector<EvalCamera> out;
    for (const auto& [id, img] : ref.images) {
        EvalCamera ec;
        ec.name = img.name;
        ec.registered = true;
        ec.calibration = calib;
        const Eigen::Vector3d centre = sim.inverse().apply(img.centre());
        const Eigen::Matrix3d R = img.R * sim.R;
        ec.pose = Eigen::Matrix4d::Identity();
        ec.pose.topLeftCorner<3, 3>() = R;
        ec.pose.topRightCorner<3, 1>() = -R * centre;
        out.push_back(ec);
    }
    return out;
}

sfm::Similarity known_similarity() {
    sfm::Similarity s;
    s.scale = 2.5;
    s.R = (Eigen::AngleAxisd(0.7, Eigen::Vector3d(1, 2, 3).normalized())).toRotationMatrix();
    s.t = Eigen::Vector3d(10.0, -4.0, 7.0);
    return s;
}

std::string scratch_dir(const std::string& tag) {
    const std::string dir = platform::unique_temp_path("evalsfm_" + tag + "_", "");
    std::filesystem::create_directories(dir);
    return dir;
}

void expect_models_equal(const ColmapModel& a, const ColmapModel& b) {
    ASSERT_EQ(a.cameras.size(), b.cameras.size());
    ASSERT_EQ(a.images.size(), b.images.size());
    ASSERT_EQ(a.points.size(), b.points.size());
    for (const auto& [id, ca] : a.cameras) {
        const ColmapCamera& cb = b.cameras.at(id);
        EXPECT_EQ(ca.model, cb.model);
        EXPECT_EQ(ca.width, cb.width);
        EXPECT_EQ(ca.height, cb.height);
        EXPECT_EQ(ca.params, cb.params);
    }
    for (const auto& [id, ia] : a.images) {
        const ColmapImage& ib = b.images.at(id);
        EXPECT_EQ(ia.name, ib.name);
        EXPECT_EQ(ia.camera_id, ib.camera_id);
        EXPECT_LT((ia.R - ib.R).norm(), 1e-12);
        EXPECT_LT((ia.t - ib.t).norm(), 1e-12);
        ASSERT_EQ(ia.points2d.size(), ib.points2d.size());
        for (std::size_t k = 0; k < ia.points2d.size(); ++k) {
            EXPECT_DOUBLE_EQ(ia.points2d[k].x, ib.points2d[k].x);
            EXPECT_DOUBLE_EQ(ia.points2d[k].y, ib.points2d[k].y);
            EXPECT_EQ(ia.points2d[k].point3d_id, ib.points2d[k].point3d_id);
        }
    }
    for (const auto& [id, pa] : a.points) {
        const ColmapPoint3D& pb = b.points.at(id);
        EXPECT_EQ(pa.xyz, pb.xyz);
        EXPECT_EQ(pa.rgb[0], pb.rgb[0]);
        EXPECT_EQ(pa.rgb[2], pb.rgb[2]);
        EXPECT_DOUBLE_EQ(pa.error, pb.error);
        EXPECT_EQ(pa.track.size(), pb.track.size());
    }
}

TEST(ColmapIo, TextRoundTrip) {
    ColmapModel model = make_reference();
    model.points[1].track = {{1, 0}, {2, 3}};
    // An image without observations exercises the empty second line.
    ColmapImage empty = model.images[1];
    empty.id = 99;
    empty.name = "empty.jpg";
    empty.points2d.clear();
    model.images[99] = empty;

    const std::string dir = scratch_dir("text");
    write_colmap_text(model, dir);
    const ColmapModel back = read_colmap_model(dir);
    expect_models_equal(model, back);
    EXPECT_EQ(back.points.at(1).track.size(), 2u);
    std::filesystem::remove_all(dir);
}

TEST(ColmapIo, BinaryRoundTrip) {
    ColmapModel model = make_reference();
    model.points[1].track = {{1, 0}, {2, 3}};
    const std::string dir = scratch_dir("bin");
    write_colmap_binary(model, dir);
    ASSERT_TRUE(std::filesystem::exists(std::filesystem::path(dir) / "cameras.bin"));
    const ColmapModel back = read_colmap_model(dir);
    expect_models_equal(model, back);
    EXPECT_EQ(back.points.at(1).track[1].image_id, 2u);
    EXPECT_EQ(back.points.at(1).track[1].point2d_index, 3u);
    std::filesystem::remove_all(dir);
}

TEST(ColmapIo, MissingFileThrows) {
    const std::string dir = scratch_dir("missing");
    EXPECT_THROW(read_colmap_model(dir), std::exception);
    std::filesystem::remove_all(dir);
}

TEST(EvalSfm, KnownSimilarityGivesZeroError) {
    const ColmapModel ref = make_reference();
    const sfm::Similarity sim = known_similarity();
    // Round-trip the reference through the binary format first, as the tool would.
    const std::string dir = scratch_dir("known");
    write_colmap_binary(ref, dir);
    const ColmapModel loaded = read_colmap_model(dir);
    std::filesystem::remove_all(dir);

    const SfmEvalResult r = evaluate_sfm(make_estimate(ref, sim), loaded);
    ASSERT_TRUE(r.aligned) << r.note;
    EXPECT_EQ(r.reference_images, 20u);
    EXPECT_EQ(r.matched_images, 20u);
    EXPECT_EQ(r.registered_images, 20u);
    EXPECT_DOUBLE_EQ(r.registration_recall, 1.0);
    EXPECT_NEAR(r.scale, sim.scale, 1e-6);
    EXPECT_LT(r.centre_error_rms, 1e-6);
    EXPECT_LT(r.centre_error_relative, 1e-7);
    EXPECT_LT(r.rotation_error_median_deg, 1e-4);
    EXPECT_GT(r.reproj_observations, 500u);
    EXPECT_LT(r.median_reproj_px, 1e-3);

    const std::string text = format_text(r);
    EXPECT_NE(text.find("registration recall"), std::string::npos);
    const std::string json = format_json(r);
    EXPECT_NE(json.find("\"registration_recall\": 1"), std::string::npos);
    EXPECT_NE(json.find("\"cameras\""), std::string::npos);
}

TEST(EvalSfm, RecallCountsUnregisteredCameras) {
    const ColmapModel ref = make_reference();
    std::vector<EvalCamera> cams = make_estimate(ref, known_similarity());
    for (std::size_t i = 0; i < 4; ++i) {
        cams[i * 5].registered = false;
    }
    const SfmEvalResult r = evaluate_sfm(cams, ref);
    ASSERT_TRUE(r.aligned) << r.note;
    EXPECT_EQ(r.matched_images, 16u);
    EXPECT_EQ(r.registered_images, 16u);
    EXPECT_NEAR(r.registration_recall, 0.8, 1e-12);
    EXPECT_LT(r.centre_error_rms, 1e-6);
}

TEST(EvalSfm, MissingCameraIsAbsentNotMatched) {
    const ColmapModel ref = make_reference();
    std::vector<EvalCamera> cams = make_estimate(ref, known_similarity());
    cams.resize(10);
    const SfmEvalResult r = evaluate_sfm(cams, ref);
    EXPECT_EQ(r.matched_images, 10u);
    EXPECT_NEAR(r.registration_recall, 0.5, 1e-12);
}

TEST(EvalSfm, MisplacedCameraFailsRegistration) {
    const ColmapModel ref = make_reference();
    const sfm::Similarity sim = known_similarity();
    std::vector<EvalCamera> cams = make_estimate(ref, sim);
    // Push one camera far off along the optical axis (in our frame); the robust
    // fit must ignore it and the registration tests must reject it.
    EvalCamera& bad = cams[7];
    const Eigen::Matrix3d R = bad.pose.topLeftCorner<3, 3>();
    const Eigen::Vector3d centre = -R.transpose() * bad.pose.topRightCorner<3, 1>();
    const Eigen::Vector3d moved = centre + Eigen::Vector3d(30.0, -25.0, 40.0);
    bad.pose.topRightCorner<3, 1>() = -R * moved;

    const SfmEvalResult r = evaluate_sfm(cams, ref);
    ASSERT_TRUE(r.aligned) << r.note;
    EXPECT_EQ(r.matched_images, 20u);
    EXPECT_EQ(r.registered_images, 19u);
    EXPECT_NEAR(r.registration_recall, 0.95, 1e-12);
    EXPECT_NEAR(r.scale, sim.scale, 1e-3);
}

TEST(EvalSfm, TooFewMatchesReportsFailure) {
    const ColmapModel ref = make_reference();
    std::vector<EvalCamera> cams = make_estimate(ref, known_similarity());
    cams.resize(2);
    const SfmEvalResult r = evaluate_sfm(cams, ref);
    EXPECT_FALSE(r.aligned);
    EXPECT_DOUBLE_EQ(r.registration_recall, 0.0);
    EXPECT_FALSE(r.note.empty());
}

TEST(EvalSfm, ImageStem) {
    EXPECT_EQ(image_stem("dir/sub/IMG_0001.JPG"), "IMG_0001");
    EXPECT_EQ(image_stem("a\\b.png"), "b");
    EXPECT_EQ(image_stem("noext"), "noext");
}

}  // namespace
}  // namespace alphashape::eval
