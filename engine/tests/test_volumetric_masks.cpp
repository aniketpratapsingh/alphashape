// test_volumetric_masks.cpp -- carving masked objects out of the fused volume
// (BuildModel volumetric_masks).
//
// The scene is analytic: a floor plane y = -1 with a box standing on it, seen by
// a ring of cameras. Every camera's mask excludes the pixels in which the box is
// the nearest surface, and the depth maps carry no depth there (as a masked
// dense stage would leave them).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/algorithm/mesh/tv_fusion.hpp"
#include "common/algorithm/mesh/volumetric_masks.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/mask.hpp"
#include "common/tasks/registry.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/mesh.hpp"
#include "perf_gate.hpp"

namespace alphashape::meshing {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kFloorY = -1.0;
const Eigen::Vector3d kBoxMin(-0.4, -1.0, -0.4);
const Eigen::Vector3d kBoxMax(0.4, -0.2, 0.4);

struct Pose {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    Eigen::Vector3d eye = Eigen::Vector3d::Zero();
};

Pose look_at(const Eigen::Vector3d& eye, const Eigen::Vector3d& target) {
    const Eigen::Vector3d forward = (target - eye).normalized();
    const Eigen::Vector3d right = forward.cross(Eigen::Vector3d(0.0, 1.0, 0.0)).normalized();
    const Eigen::Vector3d down = forward.cross(right);
    Pose pose;
    pose.R.row(0) = right;
    pose.R.row(1) = down;
    pose.R.row(2) = forward;
    pose.eye = eye;
    pose.t = -pose.R * eye;
    return pose;
}

std::vector<Pose> ring_poses(int count, double height) {
    std::vector<Pose> poses;
    for (int k = 0; k < count; ++k) {
        const double angle = 2.0 * kPi * static_cast<double>(k) / static_cast<double>(count);
        poses.push_back(look_at(
            Eigen::Vector3d(4.0 * std::cos(angle), height, 4.0 * std::sin(angle)),
            Eigen::Vector3d::Zero()));
    }
    return poses;
}

Calibration scene_calibration() { return Calibration::initial(CameraType::Frame, 96, 72, 90.0); }

/// Distance along `direction` from `origin` to the box, or -1.
double box_hit(const Eigen::Vector3d& origin, const Eigen::Vector3d& direction) {
    double t_near = 0.0;
    double t_far = 1e30;
    for (int axis = 0; axis < 3; ++axis) {
        if (std::abs(direction[axis]) < 1e-12) {
            if (origin[axis] < kBoxMin[axis] || origin[axis] > kBoxMax[axis]) {
                return -1.0;
            }
            continue;
        }
        double a = (kBoxMin[axis] - origin[axis]) / direction[axis];
        double b = (kBoxMax[axis] - origin[axis]) / direction[axis];
        if (a > b) {
            std::swap(a, b);
        }
        t_near = std::max(t_near, a);
        t_far = std::min(t_far, b);
        if (t_near > t_far) {
            return -1.0;
        }
    }
    return t_near > 1e-9 ? t_near : -1.0;
}

/// Render the floor-and-box scene: the depth map has no depth on box pixels, the
/// mask (set byte = used) excludes them.
void render(const Calibration& calibration, const Pose& pose, std::int32_t camera_id,
            DepthMap& map, Mask& mask) {
    map = DepthMap{};
    map.camera_id = camera_id;
    map.width = calibration.width;
    map.height = calibration.height;
    const std::size_t pixels =
        static_cast<std::size_t>(map.width) * static_cast<std::size_t>(map.height);
    map.depths.assign(pixels, -1.0F);
    mask = Mask{};
    mask.camera_id = camera_id;
    mask.width = map.width;
    mask.height = map.height;
    mask.data.assign(pixels, 255U);
    const Eigen::Matrix3d world_from_camera = pose.R.transpose();
    for (int j = 0; j < map.height; ++j) {
        for (int i = 0; i < map.width; ++i) {
            const std::size_t index =
                static_cast<std::size_t>(j) * static_cast<std::size_t>(map.width) +
                static_cast<std::size_t>(i);
            const Eigen::Vector3d direction =
                world_from_camera * calibration.unproject(Eigen::Vector2d(i + 0.5, j + 0.5));
            double floor_t = -1.0;
            if (direction.y() < -1e-9) {
                floor_t = (kFloorY - pose.eye.y()) / direction.y();
            }
            const double box_t = box_hit(pose.eye, direction);
            if (box_t > 0.0 && (floor_t < 0.0 || box_t < floor_t)) {
                mask.data[index] = 0U;  // the box: excluded
            } else if (floor_t > 0.0) {
                map.depths[index] = static_cast<float>(floor_t);
            }
        }
    }
}

struct Scene {
    std::vector<Pose> poses;
    std::vector<DepthMap> maps;
    std::vector<Mask> masks;
    Calibration calibration = scene_calibration();
};

Scene make_scene(int cameras, double height = 2.0) {
    Scene scene;
    scene.poses = ring_poses(cameras, height);
    scene.maps.resize(scene.poses.size());
    scene.masks.resize(scene.poses.size());
    for (std::size_t k = 0; k < scene.poses.size(); ++k) {
        render(scene.calibration, scene.poses[k], static_cast<std::int32_t>(k), scene.maps[k],
               scene.masks[k]);
    }
    return scene;
}

std::vector<MaskedView> masked_views(const Scene& scene) {
    std::vector<MaskedView> views;
    for (std::size_t k = 0; k < scene.poses.size(); ++k) {
        MaskedView view;
        view.map = &scene.maps[k];
        view.calibration = scene.calibration;
        view.R = scene.poses[k].R;
        view.t = scene.poses[k].t;
        view.mask = &scene.masks[k];
        views.push_back(view);
    }
    return views;
}

VolumeResult fuse(const Scene& scene, int resolution) {
    std::vector<FusionView> views;
    for (std::size_t k = 0; k < scene.poses.size(); ++k) {
        FusionView view;
        view.map = &scene.maps[k];
        view.calibration = scene.calibration;
        view.R = scene.poses[k].R;
        view.t = scene.poses[k].t;
        views.push_back(view);
    }
    TvFusionOptions options;
    options.max_resolution = resolution;
    options.iterations = 100;
    return tv_l1_fusion(views, Eigen::Vector3d(-1.5, -1.5, -1.5), Eigen::Vector3d(1.5, 1.5, 1.5),
                        options);
}

bool inside_box(const Eigen::Vector3d& p, double shrink) {
    for (int axis = 0; axis < 3; ++axis) {
        if (p[axis] < kBoxMin[axis] + shrink || p[axis] > kBoxMax[axis] - shrink) {
            return false;
        }
    }
    return true;
}

}  // namespace

TEST(VolumetricMasks, CarvesObject) {
    const Scene scene = make_scene(8);
    VolumeResult volume = fuse(scene, 48);
    const VolumeResult before = volume;
    const double voxel = volume.field.spec.voxel;

    const VolumetricMaskResult result =
        carve_masked_volume(volume, masked_views(scene), VolumetricMaskOptions{});
    EXPECT_GT(result.carved, 0U);

    const GridSpec& spec = volume.field.spec;
    std::size_t interior = 0;
    std::size_t far_floor = 0;
    for (int z = 0; z < spec.nz; ++z) {
        for (int y = 0; y < spec.ny; ++y) {
            for (int x = 0; x < spec.nx; ++x) {
                const Eigen::Vector3d c = spec.centre(x, y, z);
                const std::size_t index = spec.index(x, y, z);
                if (inside_box(c, voxel)) {
                    ++interior;
                    EXPECT_GT(volume.field.data[index], volume.iso)
                        << "box voxel (" << x << "," << y << "," << z << ") was not carved";
                }
                // Floor and the space under it, well away from the box footprint.
                if (c.y() < kFloorY + 0.2 && std::max(std::abs(c.x()), std::abs(c.z())) > 0.4 + 0.5) {
                    ++far_floor;
                    EXPECT_EQ(volume.field.data[index], before.field.data[index]);
                }
            }
        }
    }
    EXPECT_GT(interior, 50U);
    EXPECT_GT(far_floor, 1000U);
}

TEST(VolumetricMasks, VotesGateTheCarving) {
    const Scene scene = make_scene(8);
    VolumeResult volume = fuse(scene, 32);
    const VolumeResult before = volume;
    VolumetricMaskOptions options;
    options.min_votes = 9;  // more than there are cameras
    const VolumetricMaskResult result = carve_masked_volume(volume, masked_views(scene), options);
    EXPECT_EQ(result.carved, 0U);
    EXPECT_EQ(volume.field.data, before.field.data);
    options.min_votes = 0;
    EXPECT_THROW(carve_masked_volume(volume, masked_views(scene), options), ValueError);
}

TEST(VolumetricMasks, DilationCarvesAtLeastAsMuch) {
    const Scene scene = make_scene(8);
    VolumeResult plain = fuse(scene, 32);
    VolumeResult grown = plain;
    VolumetricMaskOptions options;
    const std::size_t base =
        carve_masked_volume(plain, masked_views(scene), options).carved;
    options.dilation = 3;
    const std::size_t more = carve_masked_volume(grown, masked_views(scene), options).carved;
    EXPECT_GE(more, base);
}

TEST(VolumetricMasks, ProgressReported) {
    const Scene scene = make_scene(8);
    VolumeResult volume = fuse(scene, 32);
    std::vector<double> fractions;
    carve_masked_volume(volume, masked_views(scene), VolumetricMaskOptions{},
                        [&](double f) { fractions.push_back(f); });
    ASSERT_GT(fractions.size(), 1U);
    EXPECT_DOUBLE_EQ(fractions.back(), 1.0);
    for (std::size_t i = 1; i < fractions.size(); ++i) {
        EXPECT_GE(fractions[i], fractions[i - 1]);
    }
}

TEST(VolumetricMasks, PerfOneTwentyEightCubedTwentyFourMasks) {
    const Scene scene = make_scene(24);
    GridSpec spec;
    spec.origin = Eigen::Vector3d(-1.5, -1.5, -1.5);
    spec.voxel = 3.0 / 128.0;
    spec.nx = spec.ny = spec.nz = 128;
    VolumeResult volume;
    volume.field = VoxelGrid<float>(spec, -1.0F);
    volume.observed.assign(spec.size(), 1U);
    const auto start = std::chrono::steady_clock::now();
    const VolumetricMaskResult result =
        carve_masked_volume(volume, masked_views(scene), VolumetricMaskOptions{});
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "[VolumetricMasks] 128^3 x 24 masks: " << seconds << " s, carved "
              << result.carved << "\n";
    EXPECT_GT(result.carved, 0U);
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(seconds, 10.0);
    }
}

// -- BuildModel task level ----------------------------------------------------

namespace {

Document scene_document(const Scene& scene, bool with_masks) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Sensor sensor;
    sensor.type = CameraType::Frame;
    sensor.calibration = scene.calibration;
    chunk.sensors().push_back(sensor);
    for (std::size_t k = 0; k < scene.poses.size(); ++k) {
        Camera camera;
        camera.id = static_cast<std::int32_t>(k);
        camera.sensor_id = 0;
        camera.enabled = true;
        Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
        pose.block<3, 3>(0, 0) = scene.poses[k].R;
        pose.block<3, 1>(0, 3) = scene.poses[k].t;
        camera.pose = pose;
        chunk.cameras().push_back(camera);
        chunk.depth_maps().push_back(scene.maps[k]);
        if (with_masks) {
            chunk.set_mask(scene.masks[k]);
        }
    }
    // Tie points only bound the volume: a lattice over [-1.2, 1.2]^3.
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 7; ++j) {
            for (int l = 0; l < 7; ++l) {
                Track track;
                track.point = Eigen::Vector3d(-1.2 + 0.4 * i, -1.2 + 0.4 * j, -1.2 + 0.4 * l);
                chunk.tie_points().tracks.push_back(std::move(track));
            }
        }
    }
    return document;
}

Params model_params(bool volumetric) {
    Params params = make_params(builtin_registry().require("BuildModel"));
    params.set("volume_resolution", ParamValue{std::int64_t{32}});
    params.set("face_count", ParamValue{std::string("custom")});
    params.set("face_count_custom", ParamValue{std::int64_t{100000}});
    params.set("vertex_colors", ParamValue{false});
    params.set("vertex_confidence", ParamValue{false});
    params.set("volumetric_masks", ParamValue{volumetric});
    return params;
}

const Mesh& built_mesh(Document& document, bool volumetric) {
    Params params = model_params(volumetric);
    run_task(builtin_registry(), document, "BuildModel", params);
    return *document.active_chunk()->models().back().data;
}

}  // namespace

TEST(VolumetricMasks, OffMatchesNoMask) {
    const Scene scene = make_scene(8);
    Document with_masks = scene_document(scene, true);
    Document without_masks = scene_document(scene, false);
    const Mesh a = built_mesh(with_masks, false);
    const Mesh b = built_mesh(without_masks, false);
    ASSERT_FALSE(a.vertices.empty());
    EXPECT_EQ(a.vertices, b.vertices);
    EXPECT_EQ(a.faces, b.faces);
}

TEST(VolumetricMasks, TaskCarvesTheMaskedBox) {
    const Scene scene = make_scene(8);
    Document document = scene_document(scene, true);
    const Mesh mesh = built_mesh(document, true);
    ASSERT_FALSE(mesh.vertices.empty());
    for (const Eigen::Vector3d& v : mesh.vertices) {
        EXPECT_FALSE(inside_box(v, 0.2)) << v.transpose();
    }
}

TEST(VolumetricMasks, TaskRejectsOtherSources) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Params params = model_params(true);
    params.set("source_data", ParamValue{std::string("point_cloud")});
    EXPECT_THROW(run_task(builtin_registry(), document, "BuildModel", params), ValueError);
    params = model_params(true);
    params.set("surface_type", ParamValue{std::string("height_field")});
    EXPECT_THROW(run_task(builtin_registry(), document, "BuildModel", params), ValueError);
}

}  // namespace alphashape::meshing
