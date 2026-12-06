// Rig (fixed camera group) constraints in bundle adjustment and OptimizeCameras.
//
// A rig keeps the relative pose of its cameras; the first member of the group is
// the free master. The synthetic scenes below hold two rigs of three cameras
// each, observing one point cloud, with exact (noise-free) projections.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/sfm/bundle_adjustment.hpp"
#include "common/algorithm/sfm/rig_constraints.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/io/project_io.hpp"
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

using sfm::BAObservation;
using sfm::BAPose;
using sfm::BAProblem;

Eigen::Matrix3d rotation_about(const Eigen::Vector3d& axis, double angle) {
    return Eigen::AngleAxisd(angle, axis.normalized()).toRotationMatrix();
}

Calibration test_calibration() {
    Calibration c;
    c.type = CameraType::Frame;
    c.width = 640;
    c.height = 480;
    c.f = 600.0;
    return c;
}

struct RigScene {
    BAProblem problem;
    std::vector<BAPose> truth;
    std::vector<std::size_t> group_a{0, 1, 2};
    std::vector<std::size_t> group_b{3, 4, 5};
};

/// Poses of a rig: the master looks along +z from `centre`; slave k sits 0.4 k to
/// the right of it and is yawed by 0.03 k rad.
void add_rig(RigScene& scene, const Eigen::Vector3d& centre) {
    BAPose master;
    master.R = Eigen::Matrix3d::Identity();
    master.t = -centre;
    scene.truth.push_back(master);
    for (int k = 1; k < 3; ++k) {
        const Eigen::Matrix3d R_ab = rotation_about(Eigen::Vector3d::UnitY(), 0.03 * k);
        const Eigen::Vector3d t_ab(-0.4 * k, 0.02 * k, 0.0);
        BAPose slave;
        slave.R = R_ab * master.R;
        slave.t = R_ab * master.t + t_ab;
        scene.truth.push_back(slave);
    }
}

RigScene make_scene() {
    RigScene scene;
    add_rig(scene, Eigen::Vector3d(-1.5, 0.0, 0.0));
    add_rig(scene, Eigen::Vector3d(1.5, 0.2, 0.1));
    const Calibration cal = test_calibration();
    scene.problem.calibrations.assign(scene.truth.size(), cal);
    scene.problem.poses = scene.truth;
    // A deterministic lattice of points in front of both rigs.
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 5; ++j) {
            for (int k = 0; k < 4; ++k) {
                scene.problem.points.emplace_back(-1.5 + 0.6 * i, -1.2 + 0.6 * j + 0.05 * k,
                                                  8.0 + 1.3 * k + 0.1 * i);
            }
        }
    }
    for (std::size_t p = 0; p < scene.problem.points.size(); ++p) {
        for (std::size_t c = 0; c < scene.truth.size(); ++c) {
            const Eigen::Vector3d x = scene.truth[c].R * scene.problem.points[p] + scene.truth[c].t;
            if (x.z() <= 0.1) {
                continue;
            }
            const Eigen::Vector2d px = cal.project(x);
            if (px.x() < 0.0 || px.x() > cal.width || px.y() < 0.0 || px.y() > cal.height) {
                continue;
            }
            BAObservation obs;
            obs.camera = c;
            obs.point = p;
            obs.pixel = px;
            scene.problem.observations.push_back(obs);
        }
    }
    scene.problem.fixed_pose.assign(scene.truth.size(), 0);
    return scene;
}

void add_rig_constraints(RigScene& scene) {
    for (const auto* group : {&scene.group_a, &scene.group_b}) {
        const auto constraints = sfm::rig_constraints_from_poses(scene.truth, *group);
        scene.problem.rig_constraints.insert(scene.problem.rig_constraints.end(),
                                             constraints.begin(), constraints.end());
    }
}

sfm::BAOptions tight_options() {
    sfm::BAOptions options;
    options.max_iterations = 300;
    options.function_tolerance = 1e-16;
    options.num_threads = 1;
    return options;
}

/// Maximum deviation of the relative poses of `members` from the truth's.
double relative_pose_error(const std::vector<BAPose>& poses, const std::vector<BAPose>& truth,
                           const std::vector<std::size_t>& members) {
    double worst = 0.0;
    for (std::size_t i = 1; i < members.size(); ++i) {
        const BAPose got = sfm::relative_pose(poses[members[0]], poses[members[i]]);
        const BAPose want = sfm::relative_pose(truth[members[0]], truth[members[i]]);
        const Eigen::AngleAxisd delta(got.R * want.R.transpose());
        worst = std::max(worst, std::abs(delta.angle()));
        worst = std::max(worst, (got.t - want.t).norm());
    }
    return worst;
}

/// Pin the two masters' groups entirely: master + scale via two fixed cameras.
void fix_group(RigScene& scene, const std::vector<std::size_t>& group) {
    scene.problem.fixed_pose[group[0]] = 1;
    scene.problem.fixed_pose[group[1]] = 1;
}

}  // namespace

TEST(Rig, FixedRelativePoseMaintained) {
    RigScene scene = make_scene();
    add_rig_constraints(scene);
    // Group A pins the gauge. Group B starts displaced (the rig moved rigidly,
    // plus a small error on one slave) and the points start off.
    fix_group(scene, scene.group_a);
    const Eigen::Matrix3d G = rotation_about(Eigen::Vector3d(0.2, 1.0, 0.3), 0.01);
    for (const std::size_t c : scene.group_b) {
        scene.problem.poses[c].R = scene.problem.poses[c].R * G.transpose();
        scene.problem.poses[c].t += Eigen::Vector3d(0.03, -0.02, 0.04);
    }
    scene.problem.poses[4].t += Eigen::Vector3d(0.0, 0.01, 0.0);  // violates the rig initially
    for (std::size_t p = 0; p < scene.problem.points.size(); ++p) {
        scene.problem.points[p] += Eigen::Vector3d(0.01, -0.01, 0.02);
    }

    const sfm::BAReport report = sfm::bundle_adjust(scene.problem, tight_options());
    ASSERT_TRUE(report.usable);
    EXPECT_LT(relative_pose_error(scene.problem.poses, scene.truth, scene.group_a), 1e-6);
    EXPECT_LT(relative_pose_error(scene.problem.poses, scene.truth, scene.group_b), 1e-6);
}

TEST(Rig, GroupFollowsMaster) {
    RigScene scene = make_scene();
    add_rig_constraints(scene);
    // Group B is pinned; group A is moved rigidly as a body, so only its master
    // pose carries the displacement the solve has to undo, and the slaves must
    // travel with it.
    fix_group(scene, scene.group_b);
    const Eigen::Matrix3d G = rotation_about(Eigen::Vector3d(0.3, 0.2, 1.0), 0.02);
    const Eigen::Vector3d shift(0.05, -0.04, 0.03);
    for (const std::size_t c : scene.group_a) {
        BAPose& pose = scene.problem.poses[c];
        const Eigen::Vector3d centre = -pose.R.transpose() * pose.t;
        const Eigen::Vector3d moved = G * centre + shift;
        pose.R = pose.R * G.transpose();
        pose.t = -pose.R * moved;
    }
    // The body motion keeps the rig relation exactly.
    EXPECT_LT(relative_pose_error(scene.problem.poses, scene.truth, scene.group_a), 1e-12);

    const sfm::BAReport report = sfm::bundle_adjust(scene.problem, tight_options());
    ASSERT_TRUE(report.usable);
    EXPECT_LT(relative_pose_error(scene.problem.poses, scene.truth, scene.group_a), 1e-6);
    for (const std::size_t c : scene.group_a) {
        const Eigen::Vector3d got = -scene.problem.poses[c].R.transpose() * scene.problem.poses[c].t;
        const Eigen::Vector3d want = -scene.truth[c].R.transpose() * scene.truth[c].t;
        EXPECT_LT((got - want).norm(), 1e-4) << "camera " << c;
    }
}

TEST(Rig, RigResidualIsZeroOnTheReferencePose) {
    RigScene scene = make_scene();
    const auto constraints = sfm::rig_constraints_from_poses(scene.truth, scene.group_a);
    ASSERT_EQ(constraints.size(), 2U);
    for (const auto& rig : constraints) {
        const auto r = sfm::rig_residual(scene.truth[rig.camera_a], scene.truth[rig.camera_b], rig);
        EXPECT_LT(r.norm(), 1e-12);
        EXPECT_DOUBLE_EQ(rig.sigma_rotation, 1e-4);
        EXPECT_DOUBLE_EQ(rig.sigma_translation, 1e-4 * rig.t_ab.norm());
    }
}

TEST(Rig, RoundTripsThroughProject) {
    const std::string dir =
        (fs::temp_directory_path() /
         ("alphashape_rig_" + std::to_string(platform::process_id())))
            .string();
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Sensor sensor;
    sensor.label = "rig sensor";
    sensor.type = CameraType::Frame;
    sensor.width = 4;
    sensor.height = 3;
    sensor.calibration = Calibration::initial(CameraType::Frame, 4, 3, 5.0);
    chunk.sensors().push_back(sensor);
    std::vector<std::int32_t> ids;
    for (int i = 0; i < 3; ++i) {
        Camera camera;
        camera.id = chunk.allocate_id();
        camera.sensor_id = 0;
        camera.label = "cam" + std::to_string(i);
        ids.push_back(camera.id);
        chunk.cameras().push_back(camera);
    }
    CameraGroup group;
    group.id = chunk.allocate_id();
    group.label = "Rig";
    group.type = CameraGroupType::Fixed;
    group.members = ids;
    RigOffset offset;
    offset.camera_id = ids[1];
    offset.rotation = {0.99, -0.1, 0.01, 0.1, 0.99, 0.02, -0.01, -0.02, 1.0};
    offset.translation = {-0.4125, 0.02, 1.0 / 3.0};
    group.rig.push_back(offset);
    offset.camera_id = ids[2];
    offset.translation = {-0.8, 0.0, 1e-9};
    group.rig.push_back(offset);
    chunk.camera_groups().push_back(group);

    const std::string project = (fs::path(dir) / "rig.psx").string();
    document.set_path(project);
    ProjectIO::save(document, project);
    const auto loaded = ProjectIO::load(project);
    ASSERT_NE(loaded->active_chunk(), nullptr);
    const Chunk& got = *loaded->active_chunk();
    ASSERT_EQ(got.camera_groups().size(), 1U);
    EXPECT_EQ(got.camera_groups()[0], group);
    fs::remove_all(dir, ec);
}

TEST(Rig, DefaultsUnchanged) {
    // A fixed group in the chunk changes nothing unless fit_rig is set: the
    // default OptimizeCameras result is bit-identical with and without it.
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    std::vector<std::string> files;
    for (int i = 0; i < 8; ++i) {
        files.push_back((kDataDir / ("cal_seq_" + std::to_string(i) + ".jpg")).string());
    }
    Params add = make_params(builtin_registry().require("AddPhotos"));
    add.set("filenames", ParamValue{files});
    run_task(builtin_registry(), document, "AddPhotos", add);
    Params match = make_params(builtin_registry().require("MatchPhotos"));
    match.set("keypoint_limit_per_mpx", std::int64_t{10000});
    run_task(builtin_registry(), document, "MatchPhotos", match);
    Params align = make_params(builtin_registry().require("AlignCameras"));
    align.set("fit_intrinsics", false);
    run_task(builtin_registry(), document, "AlignCameras", align);

    Chunk* active = document.active_chunk();
    ASSERT_NE(active, nullptr);
    ASSERT_GE(active->cameras().size(), 3U);
    const Chunk before = *active;

    Params optimize = make_params(builtin_registry().require("OptimizeCameras"));
    run_task(builtin_registry(), document, "OptimizeCameras", optimize);
    std::vector<Transform> plain;
    for (const Camera& camera : active->cameras()) {
        plain.push_back(camera.pose);
    }

    *active = before;
    CameraGroup group;
    group.id = active->allocate_id();
    group.label = "Rig";
    group.type = CameraGroupType::Fixed;
    for (std::size_t i = 0; i < 3; ++i) {
        group.members.push_back(active->cameras()[i].id);
    }
    active->camera_groups().push_back(group);
    run_task(builtin_registry(), document, "OptimizeCameras", optimize);
    ASSERT_EQ(active->cameras().size(), plain.size());
    for (std::size_t i = 0; i < plain.size(); ++i) {
        EXPECT_TRUE(active->cameras()[i].pose == plain[i]) << "camera " << i;
    }
}

}  // namespace alphashape
