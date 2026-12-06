// Chunk alignment from tie points and chunk merging with track merging.
//
// Every scene here is synthetic: a cloud of 3-D points seen by cameras that all
// look along +z, with one keypoint per observation, a random 63-byte descriptor
// per point (a few flipped bits per observation, as a real detector would
// produce) and tracks that carry the exact 3-D points. Two chunks built from the
// same points and then moved by a known similarity stand for two photographed
// copies of one site in different frames.
//
// What is pinned:
//   * method=points recovers the known similarity from descriptors alone;
//   * without stored keypoints, or with only a dense cloud, the method refuses
//     with a message naming the alternatives, and the marker method still works;
//   * MergeChunks keeps its default output, remaps camera ids, carries assets,
//     and (opt-in) joins tracks of the two sources that coincide in 3-D once;
//   * the optional bundle adjustment after a merge lowers the reprojection error.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"
#include "common/algorithm/chunk/align_chunks_task.hpp"
#include "common/algorithm/sfm/chunk_align.hpp"
#include "common/algorithm/sfm/similarity.hpp"
#include "common/core/chunk.hpp"
#include "common/core/chunk_geometry.hpp"
#include "common/core/chunk_ops.hpp"
#include "common/core/document.hpp"
#include "common/tasks/params.hpp"
#include "common/tasks/registry.hpp"
#include "model/camera/calibration.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

constexpr int kWidth = 640;
constexpr int kHeight = 480;
constexpr double kFocal = 500.0;

sfm::Similarity known_similarity() {
    sfm::Similarity similarity;
    similarity.scale = 1.7;
    similarity.R =
        Eigen::AngleAxisd(23.0 * M_PI / 180.0, Eigen::Vector3d(0.3, -0.5, 0.8).normalized())
            .toRotationMatrix();
    similarity.t = Eigen::Vector3d(100.0, -40.0, 2.0);
    return similarity;
}

std::vector<Eigen::Vector3d> scene_points(int count, std::uint64_t seed) {
    std::mt19937_64 engine(seed);
    std::vector<Eigen::Vector3d> points;
    points.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        const double x = rng::unit_interval(engine);
        const double y = rng::unit_interval(engine);
        const double z = rng::unit_interval(engine);
        points.emplace_back(-3.0 + 6.0 * x, -3.0 + 6.0 * y, 8.0 + 4.0 * z);
    }
    return points;
}

std::vector<Descriptor> scene_descriptors(int count, std::uint64_t seed) {
    std::mt19937_64 engine(seed);
    std::vector<Descriptor> descriptors(static_cast<std::size_t>(count));
    for (Descriptor& descriptor : descriptors) {
        for (std::uint8_t& byte : descriptor.bytes) {
            byte = static_cast<std::uint8_t>(rng::uniform_below(engine, 255));
        }
    }
    return descriptors;
}

struct SceneOptions {
    int cameras = 6;
    Eigen::Vector3d camera_offset = Eigen::Vector3d::Zero();
    std::uint64_t noise_seed = 11;
    bool keypoints = true;
    int camera_phase = 0;  ///< shifts which cameras see which points
};

/// Fill `chunk` with a sensor, `cameras` posed cameras, one keypoint set per
/// camera and one 3-observation track per scene point.
void build_scene(Chunk& chunk, const std::vector<Eigen::Vector3d>& points,
                 const std::vector<Descriptor>& descriptors, const SceneOptions& options) {
    Sensor sensor;
    sensor.label = "sensor";
    sensor.width = kWidth;
    sensor.height = kHeight;
    sensor.calibration = Calibration::initial(CameraType::Frame, kWidth, kHeight, kFocal);
    chunk.sensors().push_back(sensor);

    const int n = options.cameras;
    std::vector<Eigen::Vector3d> centres;
    for (int k = 0; k < n; ++k) {
        const double u = std::fmod(0.6180339887 * (k + 1 + options.camera_phase), 1.0);
        const double v = std::fmod(0.4142135623 * (k + 1 + options.camera_phase), 1.0);
        centres.emplace_back(-2.0 + 4.0 * u, -2.0 + 4.0 * v, 0.0);
        centres.back() += options.camera_offset;
        Camera camera;
        camera.id = k;
        camera.sensor_id = 0;
        camera.label = "cam" + std::to_string(k);
        camera.enabled = true;
        camera.pose = Transform::Identity();
        camera.pose.block<3, 1>(0, 3) = -centres.back();
        chunk.cameras().push_back(camera);
    }

    std::vector<KeypointSet> sets(static_cast<std::size_t>(n));
    for (int k = 0; k < n; ++k) {
        sets[static_cast<std::size_t>(k)].camera_id = k;
    }
    std::mt19937_64 noise(options.noise_seed);
    const int step = std::max(1, n / 3);
    for (std::size_t i = 0; i < points.size(); ++i) {
        Track track;
        track.point = points[i];
        for (int j = 0; j < 3; ++j) {
            const int k = (static_cast<int>(i) + j * step + options.camera_phase) % n;
            KeypointSet& set = sets[static_cast<std::size_t>(k)];
            const Eigen::Vector2d pixel =
                sensor.calibration.project(points[i] - centres[static_cast<std::size_t>(k)]);
            Keypoint keypoint;
            keypoint.x = static_cast<float>(pixel.x() - 0.5);
            keypoint.y = static_cast<float>(pixel.y() - 0.5);
            Descriptor descriptor = descriptors[i];
            for (int flip = 0; flip < 4; ++flip) {
                const std::uint32_t bit = rng::uniform_below(noise, 62U * 8U - 1U);
                descriptor.bytes[bit / 8U] = static_cast<std::uint8_t>(
                    descriptor.bytes[bit / 8U] ^ (1U << (bit % 8U)));
            }
            track.observations.push_back(
                Observation{k, static_cast<std::uint32_t>(set.keypoints.size())});
            set.keypoints.push_back(keypoint);
            set.descriptors.push_back(descriptor);
        }
        std::sort(track.observations.begin(), track.observations.end(),
                  [](const Observation& a, const Observation& b) {
                      return a.camera_id < b.camera_id;
                  });
        chunk.tie_points().tracks.push_back(std::move(track));
    }
    if (options.keypoints) {
        chunk.tie_points().keypoint_sets = std::move(sets);
    }
}

void transform_chunk(Chunk& chunk, const sfm::Similarity& similarity) {
    ChunkGeometry geometry = capture_geometry(chunk);
    apply_similarity_to_geometry(geometry, similarity);
    apply_geometry(chunk, geometry);
}

Eigen::Vector3d camera_centre(const Camera& camera) {
    const Eigen::Matrix3d rotation = camera.pose.block<3, 3>(0, 0);
    const Eigen::Vector3d translation = camera.pose.block<3, 1>(0, 3);
    return -(rotation.inverse() * translation);
}

void add_marker(Chunk& chunk, const std::string& label, const Eigen::Vector3d& position) {
    Marker marker;
    marker.id = chunk.allocate_id();
    marker.label = label;
    marker.position = position;
    marker.valid = true;
    chunk.markers().push_back(std::move(marker));
}

void expect_similarity_near(const sfm::Similarity& fit, const sfm::Similarity& expected) {
    EXPECT_NEAR(fit.scale / expected.scale - 1.0, 0.0, 1e-6);
    const Eigen::Matrix3d delta = fit.R.transpose() * expected.R;
    EXPECT_LE(std::abs(Eigen::AngleAxisd(delta).angle()), 1e-6);
    EXPECT_LE((fit.t - expected.t).norm(), 1e-6);
}

void run_align(Document& document, const Chunk& reference, const std::string& method) {
    Params params = make_params(builtin_registry().require("AlignChunks"));
    params.set("reference_chunk_id", ParamValue{static_cast<std::int64_t>(reference.id())});
    params.set("method", ParamValue{method});
    run_task(builtin_registry(), document, "AlignChunks", params);
}

std::string align_error(Document& document, const Chunk& reference, const std::string& method) {
    try {
        run_align(document, reference, method);
    } catch (const std::exception& error) {
        return error.what();
    }
    return {};
}

void run_merge(Document& document, const std::vector<const Chunk*>& chunks, bool merge_tracks,
               double tolerance, bool optimize) {
    Params params = make_params(builtin_registry().require("MergeChunks"));
    std::vector<std::string> ids;
    for (const Chunk* chunk : chunks) {
        ids.push_back(std::to_string(chunk->id()));
    }
    params.set("chunk_ids", ParamValue{ids});
    params.set("merge_tracks", ParamValue{merge_tracks});
    params.set("merge_tiepoint_tolerance", ParamValue{tolerance});
    params.set("optimize_after_merge", ParamValue{optimize});
    run_task(builtin_registry(), document, "MergeChunks", params);
}

/// RMS reprojection error (pixels) of every triangulated track in its cameras.
double reprojection_rms(const Chunk& chunk) {
    std::unordered_map<std::int32_t, const Camera*> cameras;
    for (const Camera& camera : chunk.cameras()) {
        cameras[camera.id] = &camera;
    }
    double squared = 0.0;
    std::size_t count = 0;
    for (const Track& track : chunk.tie_points().tracks) {
        if (!track.point.has_value()) {
            continue;
        }
        for (const Observation& observation : track.observations) {
            const Camera& camera = *cameras.at(observation.camera_id);
            const Sensor& sensor = chunk.sensors()[static_cast<std::size_t>(camera.sensor_id)];
            const Eigen::Vector4d world(track.point->x(), track.point->y(), track.point->z(),
                                        1.0);
            const Eigen::Vector3d local = (camera.pose * world).head<3>();
            const Eigen::Vector2d pixel = sensor.calibration.project(local);
            const Keypoint& keypoint = chunk.tie_points()
                                           .find_by_camera(observation.camera_id)
                                           ->keypoints[observation.keypoint_index];
            const Eigen::Vector2d measured(static_cast<double>(keypoint.x) + 0.5,
                                           static_cast<double>(keypoint.y) + 0.5);
            squared += (pixel - measured).squaredNorm();
            ++count;
        }
    }
    return count == 0 ? 0.0 : std::sqrt(squared / static_cast<double>(count));
}

// -- alignment ---------------------------------------------------------------

TEST(ChunkAlign, PointsMethod) {
    const std::vector<Eigen::Vector3d> points = scene_points(300, 5);
    const std::vector<Descriptor> descriptors = scene_descriptors(300, 6);
    Document document;
    Chunk& active = document.workspace().add_chunk("Active");
    Chunk& reference = document.workspace().add_chunk("Reference");
    document.set_active_chunk_id(active.id());
    build_scene(active, points, descriptors, SceneOptions{});
    build_scene(reference, points, descriptors, SceneOptions{});
    const sfm::Similarity expected = known_similarity();
    transform_chunk(reference, expected);

    const sfm::ChunkPointAlignment estimate =
        sfm::estimate_chunk_alignment_by_points(active, reference);
    ASSERT_TRUE(estimate.ok) << estimate.reason;
    EXPECT_EQ(estimate.inliers, 300U);
    expect_similarity_near(estimate.similarity, expected);

    std::vector<Eigen::Vector3d> reference_centres;
    for (const Camera& camera : reference.cameras()) {
        reference_centres.push_back(camera_centre(camera));
    }
    run_align(document, reference, "points");
    ASSERT_EQ(active.cameras().size(), reference_centres.size());
    for (std::size_t i = 0; i < reference_centres.size(); ++i) {
        EXPECT_LE((camera_centre(active.cameras()[i]) - reference_centres[i]).norm(), 1e-6)
            << "camera " << i;
    }
    EXPECT_NE(active.meta().find("AlignChunks/" + std::to_string(reference.id()) + "/matrix"),
              nullptr);
}

TEST(ChunkAlign, PointsMethodIgnoresUnmatchedPoints) {
    // The two chunks see overlapping but not identical point sets: 200 shared,
    // 100 private to each, with unrelated descriptors.
    const std::vector<Eigen::Vector3d> shared = scene_points(200, 21);
    const std::vector<Descriptor> shared_descriptors = scene_descriptors(200, 22);
    std::vector<Eigen::Vector3d> points_a = shared;
    std::vector<Eigen::Vector3d> points_b = shared;
    std::vector<Descriptor> descriptors_a = shared_descriptors;
    std::vector<Descriptor> descriptors_b = shared_descriptors;
    const std::vector<Eigen::Vector3d> extra_a = scene_points(100, 23);
    const std::vector<Eigen::Vector3d> extra_b = scene_points(100, 24);
    const std::vector<Descriptor> extra_descriptors_a = scene_descriptors(100, 25);
    const std::vector<Descriptor> extra_descriptors_b = scene_descriptors(100, 26);
    points_a.insert(points_a.end(), extra_a.begin(), extra_a.end());
    points_b.insert(points_b.end(), extra_b.begin(), extra_b.end());
    descriptors_a.insert(descriptors_a.end(), extra_descriptors_a.begin(),
                         extra_descriptors_a.end());
    descriptors_b.insert(descriptors_b.end(), extra_descriptors_b.begin(),
                         extra_descriptors_b.end());

    Document document;
    Chunk& active = document.workspace().add_chunk("Active");
    Chunk& reference = document.workspace().add_chunk("Reference");
    build_scene(active, points_a, descriptors_a, SceneOptions{});
    build_scene(reference, points_b, descriptors_b, SceneOptions{});
    const sfm::Similarity expected = known_similarity();
    transform_chunk(reference, expected);

    const sfm::ChunkPointAlignment estimate =
        sfm::estimate_chunk_alignment_by_points(active, reference);
    ASSERT_TRUE(estimate.ok) << estimate.reason;
    EXPECT_GE(estimate.inliers, 190U);
    expect_similarity_near(estimate.similarity, expected);
}

TEST(ChunkAlign, MarkersFallback) {
    const std::vector<Eigen::Vector3d> points = scene_points(40, 31);
    const std::vector<Descriptor> descriptors = scene_descriptors(40, 32);
    Document document;
    Chunk& active = document.workspace().add_chunk("Active");
    Chunk& reference = document.workspace().add_chunk("Reference");
    Chunk& dense = document.workspace().add_chunk("Dense only");
    document.set_active_chunk_id(active.id());
    SceneOptions without_keypoints;
    without_keypoints.keypoints = false;
    build_scene(active, points, descriptors, without_keypoints);
    build_scene(reference, points, descriptors, without_keypoints);
    const std::vector<Eigen::Vector3d> markers = {
        Eigen::Vector3d(0.0, 0.0, 9.0), Eigen::Vector3d(2.0, 0.0, 10.0),
        Eigen::Vector3d(0.0, 2.5, 11.0), Eigen::Vector3d(-2.0, -1.0, 8.5)};
    for (std::size_t i = 0; i < markers.size(); ++i) {
        add_marker(active, "M" + std::to_string(i), markers[i]);
        add_marker(reference, "M" + std::to_string(i), markers[i]);
    }
    transform_chunk(reference, known_similarity());
    PointCloudAsset& cloud = dense.add_point_cloud("cloud");
    cloud.data->points = points;

    // No stored keypoints: refused, with the way out spelled in the message.
    const std::string missing = align_error(document, reference, "points");
    EXPECT_NE(missing.find("store_keypoints"), std::string::npos) << missing;
    EXPECT_NE(missing.find("markers"), std::string::npos) << missing;
    EXPECT_NE(missing.find("reference"), std::string::npos) << missing;

    // A dense cloud has no 3-D descriptors.
    document.set_active_chunk_id(dense.id());
    const std::string dense_message = align_error(document, reference, "points");
    EXPECT_NE(dense_message.find("dense"), std::string::npos) << dense_message;
    EXPECT_NE(dense_message.find("markers"), std::string::npos) << dense_message;

    // The marker method still aligns the same pair.
    document.set_active_chunk_id(active.id());
    std::vector<Eigen::Vector3d> reference_centres;
    for (const Camera& camera : reference.cameras()) {
        reference_centres.push_back(camera_centre(camera));
    }
    run_align(document, reference, "markers");
    for (std::size_t i = 0; i < reference_centres.size(); ++i) {
        EXPECT_LE((camera_centre(active.cameras()[i]) - reference_centres[i]).norm(), 1e-5);
    }
}

TEST(ChunkAlign, PerfTwoHundredCameras) {
    const std::vector<Eigen::Vector3d> points = scene_points(4000, 41);
    const std::vector<Descriptor> descriptors = scene_descriptors(4000, 42);
    Document document;
    Chunk& active = document.workspace().add_chunk("Active");
    Chunk& reference = document.workspace().add_chunk("Reference");
    SceneOptions options;
    options.cameras = 200;
    build_scene(active, points, descriptors, options);
    build_scene(reference, points, descriptors, options);
    const sfm::Similarity expected = known_similarity();
    transform_chunk(reference, expected);

    const auto start = std::chrono::steady_clock::now();
    const sfm::ChunkPointAlignment estimate =
        sfm::estimate_chunk_alignment_by_points(active, reference);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    ASSERT_TRUE(estimate.ok) << estimate.reason;
    expect_similarity_near(estimate.similarity, expected);
    if (test::perf_asserts_enabled()) {
        EXPECT_LE(seconds, 10.0);
    }
}

// -- merging -----------------------------------------------------------------

TEST(MergeChunks, CamerasAndAssets) {
    const std::vector<Eigen::Vector3d> points_a = scene_points(30, 51);
    const std::vector<Eigen::Vector3d> points_b = scene_points(20, 52);
    Document document;
    Chunk& a = document.workspace().add_chunk("A");
    Chunk& b = document.workspace().add_chunk("B");
    document.set_active_chunk_id(a.id());
    SceneOptions options_a;
    options_a.cameras = 4;
    SceneOptions options_b;
    options_b.cameras = 5;
    build_scene(a, points_a, scene_descriptors(30, 53), options_a);
    build_scene(b, points_b, scene_descriptors(20, 54), options_b);
    a.add_point_cloud("cloud A").data->points.resize(10);
    b.add_point_cloud("cloud B").data->points.resize(7);
    add_marker(a, "GCP", Eigen::Vector3d(0, 0, 9));
    add_marker(b, "GCP", Eigen::Vector3d(1, 0, 9));

    run_merge(document, {&a, &b}, false, 0.0, false);
    const Chunk& merged = *document.workspace().chunks().back();
    ASSERT_NE(&merged, &a);
    EXPECT_EQ(merged.cameras().size(), 9U);
    std::set<std::int32_t> camera_ids;
    for (const Camera& camera : merged.cameras()) {
        camera_ids.insert(camera.id);
    }
    EXPECT_EQ(camera_ids.size(), 9U);
    // Both chunks use the same sensor model, which the merge shares.
    EXPECT_EQ(merged.sensors().size(), 1U);
    EXPECT_EQ(merged.markers().size(), 2U);
    EXPECT_EQ(merged.point_clouds().size(), 2U);
    EXPECT_EQ(merged.tie_points().keypoint_sets.size(), 9U);
    EXPECT_EQ(merged.tie_points().tracks.size(), 50U);
    for (const Track& track : merged.tie_points().tracks) {
        for (const Observation& observation : track.observations) {
            EXPECT_TRUE(camera_ids.count(observation.camera_id) == 1U);
            const KeypointSet* set = merged.tie_points().find_by_camera(observation.camera_id);
            ASSERT_NE(set, nullptr);
            EXPECT_LT(observation.keypoint_index, set->keypoints.size());
        }
    }
    EXPECT_TRUE(merged.validate().empty());
}

TEST(MergeChunks, TracksMerged) {
    // Both chunks reconstructed the same 80 points (B's with 1e-5 of noise), from
    // different cameras. Joined by proximity they are 80 tracks of six
    // observations each, not 160 tracks of three.
    const std::vector<Eigen::Vector3d> points = scene_points(80, 61);
    std::vector<Eigen::Vector3d> noisy = points;
    for (std::size_t i = 0; i < noisy.size(); ++i) {
        noisy[i] += Eigen::Vector3d(1e-5, -1e-5, 0.5e-5);
    }
    Document document;
    Chunk& a = document.workspace().add_chunk("A");
    Chunk& b = document.workspace().add_chunk("B");
    document.set_active_chunk_id(a.id());
    SceneOptions options_b;
    options_b.camera_phase = 2;
    options_b.camera_offset = Eigen::Vector3d(0.3, 0.2, 0.0);
    build_scene(a, points, scene_descriptors(80, 62), SceneOptions{});
    build_scene(b, noisy, scene_descriptors(80, 62), options_b);

    run_merge(document, {&a, &b}, true, 0.0, false);
    const Chunk& merged = *document.workspace().chunks().back();
    ASSERT_EQ(merged.tie_points().tracks.size(), 80U);
    for (const Track& track : merged.tie_points().tracks) {
        EXPECT_EQ(track.observations.size(), 6U);
        std::set<std::int32_t> cameras;
        for (const Observation& observation : track.observations) {
            cameras.insert(observation.camera_id);
        }
        EXPECT_EQ(cameras.size(), 6U);
        ASSERT_TRUE(track.point.has_value());
    }
    EXPECT_TRUE(merged.validate().empty());

    // A tolerance below the noise merges nothing.
    run_merge(document, {&a, &b}, true, 1e-9, false);
    EXPECT_EQ(document.workspace().chunks().back()->tie_points().tracks.size(), 160U);
}

TEST(MergeChunks, DefaultsUnchanged) {
    const std::vector<Eigen::Vector3d> points = scene_points(60, 71);
    Document document;
    Chunk& a = document.workspace().add_chunk("A");
    Chunk& b = document.workspace().add_chunk("B");
    document.set_active_chunk_id(a.id());
    SceneOptions options_b;
    options_b.camera_phase = 1;
    build_scene(a, points, scene_descriptors(60, 72), SceneOptions{});
    build_scene(b, points, scene_descriptors(60, 72), options_b);
    add_marker(a, "GCP", Eigen::Vector3d(0, 0, 9));

    const std::int32_t new_id = document.workspace().next_chunk_id();
    const Chunk direct = merge_chunks({&a, &b}, new_id, "Merged chunk");

    Params params = make_params(builtin_registry().require("MergeChunks"));
    run_task(builtin_registry(), document, "MergeChunks", params);
    const Chunk& merged = *document.workspace().chunks().back();
    ASSERT_EQ(merged.id(), new_id);

    // Overlapping tracks stay separate by default, and the whole result is the
    // plain concatenation.
    EXPECT_EQ(merged.tie_points().tracks.size(), 120U);
    EXPECT_TRUE(merged.tie_points() == direct.tie_points());
    ASSERT_EQ(merged.cameras().size(), direct.cameras().size());
    for (std::size_t i = 0; i < direct.cameras().size(); ++i) {
        EXPECT_EQ(merged.cameras()[i].id, direct.cameras()[i].id);
        EXPECT_EQ(merged.cameras()[i].sensor_id, direct.cameras()[i].sensor_id);
        EXPECT_TRUE(merged.cameras()[i].pose == direct.cameras()[i].pose);
    }
    EXPECT_EQ(merged.markers().size(), direct.markers().size());
    EXPECT_EQ(merged.sensors().size(), direct.sensors().size());
    EXPECT_TRUE(merged.region().centre == direct.region().centre);
    EXPECT_TRUE(merged.region().size == direct.region().size);
}

TEST(MergeChunks, OptionalBa) {
    const std::vector<Eigen::Vector3d> points = scene_points(120, 81);
    Document document;
    Chunk& a = document.workspace().add_chunk("A");
    Chunk& b = document.workspace().add_chunk("B");
    document.set_active_chunk_id(a.id());
    SceneOptions options_a;
    options_a.cameras = 6;
    SceneOptions options_b;
    options_b.cameras = 6;
    options_b.camera_phase = 3;
    options_b.camera_offset = Eigen::Vector3d(0.4, -0.3, 0.0);
    build_scene(a, points, scene_descriptors(120, 82), options_a);
    build_scene(b, points, scene_descriptors(120, 82), options_b);
    // Chunk B's poses drifted: its cameras sit 2 cm and a fraction of a degree
    // away from where its keypoints say.
    for (Camera& camera : b.cameras()) {
        camera.pose(0, 3) += 0.02;
        camera.pose(1, 3) -= 0.015;
        const Eigen::Matrix3d tilt =
            Eigen::AngleAxisd(0.0015, Eigen::Vector3d::UnitY()).toRotationMatrix();
        camera.pose.block<3, 3>(0, 0) = tilt * camera.pose.block<3, 3>(0, 0);
    }

    run_merge(document, {&a, &b}, true, 0.0, false);
    const double before = reprojection_rms(*document.workspace().chunks().back());
    ASSERT_GT(before, 0.5);

    document.set_active_chunk_id(a.id());
    run_merge(document, {&a, &b}, true, 0.0, true);
    const double after = reprojection_rms(*document.workspace().chunks().back());
    EXPECT_LT(after, 0.5 * before) << "before " << before << " after " << after;
}

}  // namespace
}  // namespace alphashape
