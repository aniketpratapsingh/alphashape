// Hierarchical structure-from-motion: camera-graph partition, group merge,
// components, and the guarantee that the default alignment is unchanged.
// Suites: GraphPartition, Hierarchical, HierarchicalComponents.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/utils/portable_rng.hpp"
#include "common/algorithm/feature/detect_features_task.hpp"  // keypoint_to_pixel
#include "common/algorithm/match/match_graph.hpp"
#include "common/algorithm/sfm/align_cameras_task.hpp"
#include "common/algorithm/sfm/components.hpp"
#include "common/algorithm/sfm/graph_partition.hpp"
#include "common/algorithm/sfm/similarity.hpp"
#include "common/algorithm/sfm/structure_builder.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::sfm {
namespace {

// ---------------------------------------------------------------------------
// Camera graph partition
// ---------------------------------------------------------------------------

/// A pair with `count` dummy matches, camera_a < camera_b.
PairMatches pair_with(std::int32_t a, std::int32_t b, std::size_t count) {
    PairMatches pair;
    pair.camera_a = std::min(a, b);
    pair.camera_b = std::max(a, b);
    for (std::size_t i = 0; i < count; ++i) {
        pair.matches.push_back(KeypointMatch{static_cast<std::uint32_t>(i),
                                             static_cast<std::uint32_t>(i)});
    }
    return pair;
}

/// Cameras [first, first + n) joined in a clique of `weight` matches per pair.
void add_clique(std::vector<PairMatches>& matches, std::int32_t first, std::int32_t n,
                std::size_t weight) {
    for (std::int32_t i = first; i < first + n; ++i) {
        for (std::int32_t j = i + 1; j < first + n; ++j) {
            matches.push_back(pair_with(i, j, weight));
        }
    }
}

TEST(GraphPartition, CutsTheWeakLinkBetweenTwoStrongClusters) {
    std::vector<PairMatches> matches;
    add_clique(matches, 0, 5, 50);
    add_clique(matches, 5, 5, 50);
    matches.push_back(pair_with(4, 5, 2));  // the only link between the clusters
    const match::MatchGraph graph = match::MatchGraph::build(matches);

    const auto groups = partition_camera_graph(graph, 6);
    ASSERT_EQ(groups.size(), 2U);
    EXPECT_EQ(groups[0], (std::vector<std::int32_t>{0, 1, 2, 3, 4}));
    EXPECT_EQ(groups[1], (std::vector<std::int32_t>{5, 6, 7, 8, 9}));
}

TEST(GraphPartition, GroupsAreBoundedCoverEveryCameraAndAreDeterministic) {
    // A chain of 37 cameras with varying link strength.
    std::vector<PairMatches> matches;
    for (std::int32_t i = 0; i + 1 < 37; ++i) {
        matches.push_back(pair_with(i, i + 1, 10 + static_cast<std::size_t>((i * 7) % 13)));
    }
    const std::vector<std::int32_t> extra{100, 101};  // isolated cameras
    const match::MatchGraph graph = match::MatchGraph::build(matches, extra);

    const auto first = partition_camera_graph(graph, 8);
    const auto second = partition_camera_graph(graph, 8);
    EXPECT_EQ(first, second);

    std::set<std::int32_t> seen;
    for (const std::vector<std::int32_t>& group : first) {
        EXPECT_LE(group.size(), 8U);
        EXPECT_TRUE(std::is_sorted(group.begin(), group.end()));
        for (const std::int32_t id : group) {
            EXPECT_TRUE(seen.insert(id).second) << "camera " << id << " is in two groups";
        }
    }
    EXPECT_EQ(seen.size(), 39U);
    // The isolated cameras are groups of one.
    std::size_t singles = 0;
    for (const std::vector<std::int32_t>& group : first) {
        singles += group.size() == 1 ? 1U : 0U;
    }
    EXPECT_EQ(singles, 2U);
}

TEST(GraphPartition, NeverSpansDisconnectedComponents) {
    std::vector<PairMatches> matches;
    add_clique(matches, 0, 3, 20);
    add_clique(matches, 10, 3, 20);
    const match::MatchGraph graph = match::MatchGraph::build(matches);
    const auto groups = partition_camera_graph(graph, 50);
    ASSERT_EQ(groups.size(), 2U);
    EXPECT_EQ(groups[0], (std::vector<std::int32_t>{0, 1, 2}));
    EXPECT_EQ(groups[1], (std::vector<std::int32_t>{10, 11, 12}));
}

// ---------------------------------------------------------------------------
// Synthetic nadir strips
// ---------------------------------------------------------------------------

constexpr int kWidth = 640;
constexpr int kHeight = 480;
constexpr double kFocal = 600.0;
constexpr double kSpacing = 4.0;  ///< metres between consecutive exposures

Calibration frame_calibration() {
    Calibration c;
    c.type = CameraType::Frame;
    c.width = kWidth;
    c.height = kHeight;
    c.f = kFocal;
    return c;
}

struct Strip {
    std::vector<BuilderCamera> cameras;
    std::vector<std::vector<Keypoint>> keypoints;  ///< per camera, as the chunk stores them
    std::vector<Track> tracks;
    std::vector<PairMatches> matches;
    std::vector<Eigen::Vector3d> centres;  ///< truth, per camera
};

/// `n_cams` exposures along +x from `x0` at about 30 m, looking down with a few
/// degrees of tilt, over `n_points` random terrain points. Observations carry
/// `sigma` pixels of noise. Camera ids start at `first_id`.
Strip make_strip(std::int32_t first_id, int n_cams, double x0, int n_points, std::uint32_t seed,
                 double sigma = 0.3) {
    Strip strip;
    const Calibration cal = frame_calibration();
    std::mt19937 rng(seed);
    const double x1 = x0 + kSpacing * static_cast<double>(n_cams - 1);

    std::vector<Eigen::Vector3d> points;
    for (int i = 0; i < n_points; ++i) {
        const double x = rng::uniform_real(rng, x0 - 8.0, x1 + 8.0);
        const double y = rng::uniform_real(rng, -10.0, 10.0);
        const double z = rng::uniform_real(rng, 0.0, 6.0);
        points.emplace_back(x, y, z);
    }

    std::vector<AbsolutePose> poses;
    for (int c = 0; c < n_cams; ++c) {
        const double jy = rng::uniform_real(rng, -0.5, 0.5);
        const double jz = rng::uniform_real(rng, -1.0, 1.0);
        const Eigen::Vector3d centre(x0 + kSpacing * static_cast<double>(c), jy, 30.0 + jz);
        strip.centres.push_back(centre);
        const double tilt_x = rng::uniform_real(rng, -0.05, 0.05);
        const double tilt_y = rng::uniform_real(rng, -0.05, 0.05);
        const double yaw = rng::uniform_real(rng, -0.05, 0.05);
        Eigen::Matrix3d R_base;  // columns: right (+x), down (-y), forward (-z)
        R_base.col(0) = Eigen::Vector3d::UnitX();
        R_base.col(1) = -Eigen::Vector3d::UnitY();
        R_base.col(2) = -Eigen::Vector3d::UnitZ();
        const Eigen::Matrix3d R_tilt =
            (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
             Eigen::AngleAxisd(tilt_y, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(tilt_x, Eigen::Vector3d::UnitX()))
                .toRotationMatrix();
        AbsolutePose pose;
        pose.R = (R_tilt * R_base).transpose();
        pose.t = -pose.R * centre;
        poses.push_back(pose);
    }

    std::vector<std::vector<std::uint8_t>> visible(static_cast<std::size_t>(n_cams));
    for (int c = 0; c < n_cams; ++c) {
        BuilderCamera camera;
        camera.id = first_id + c;
        camera.sensor_id = 0;
        camera.calibration = cal;
        std::vector<Keypoint> keypoints(points.size());
        visible[static_cast<std::size_t>(c)].assign(points.size(), 0);
        for (std::size_t p = 0; p < points.size(); ++p) {
            const AbsolutePose& pose = poses[static_cast<std::size_t>(c)];
            const Eigen::Vector3d p_cam = pose.R * points[p] + pose.t;
            if (!(p_cam.z() > 0.0)) {
                continue;
            }
            const Eigen::Vector2d px = cal.project(p_cam);
            if (px.x() < 0.0 || px.x() > kWidth || px.y() < 0.0 || px.y() > kHeight) {
                continue;
            }
            const double nx = rng::normal(rng, 0.0, sigma);
            const double ny = rng::normal(rng, 0.0, sigma);
            keypoints[p].x = static_cast<float>(px.x() + nx - 0.5);
            keypoints[p].y = static_cast<float>(px.y() + ny - 0.5);
            visible[static_cast<std::size_t>(c)][p] = 1;
        }
        // The builder sees exactly the pixels the chunk's keypoints convert to.
        for (const Keypoint& keypoint : keypoints) {
            camera.pixels.push_back(keypoint_to_pixel(keypoint));
        }
        strip.cameras.push_back(std::move(camera));
        strip.keypoints.push_back(std::move(keypoints));
    }

    std::map<std::pair<std::int32_t, std::int32_t>, PairMatches> pairs;
    for (std::size_t p = 0; p < points.size(); ++p) {
        Track track;
        for (int c = 0; c < n_cams; ++c) {
            if (visible[static_cast<std::size_t>(c)][p] != 0) {
                track.observations.push_back(
                    Observation{first_id + c, static_cast<std::uint32_t>(p)});
            }
        }
        if (track.observations.size() < 2) {
            continue;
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
        strip.tracks.push_back(std::move(track));
    }
    for (auto& [key, pair] : pairs) {
        (void)key;
        strip.matches.push_back(std::move(pair));
    }
    return strip;
}

struct Scene {
    BuilderInput input;
    std::vector<std::vector<Keypoint>> keypoints;
    std::vector<Eigen::Vector3d> centres;
};

Scene combine(const std::vector<Strip>& strips) {
    Scene scene;
    BuilderSensor sensor;
    sensor.id = 0;
    scene.input.sensors.push_back(sensor);
    for (const Strip& strip : strips) {
        scene.input.cameras.insert(scene.input.cameras.end(), strip.cameras.begin(),
                                   strip.cameras.end());
        scene.keypoints.insert(scene.keypoints.end(), strip.keypoints.begin(),
                               strip.keypoints.end());
        scene.input.tracks.insert(scene.input.tracks.end(), strip.tracks.begin(),
                                  strip.tracks.end());
        scene.input.matches.insert(scene.input.matches.end(), strip.matches.begin(),
                                   strip.matches.end());
        scene.centres.insert(scene.centres.end(), strip.centres.begin(), strip.centres.end());
    }
    return scene;
}

Eigen::Vector3d camera_centre(const AbsolutePose& pose) { return -pose.R.transpose() * pose.t; }

/// Worst camera-centre residual against the truth after the best similarity, as
/// a fraction of the truth's extent. Only registered cameras take part.
double centre_error_fraction(const BuilderResult& result, const std::vector<Eigen::Vector3d>& truth) {
    std::vector<Eigen::Vector3d> estimated, reference;
    for (std::size_t c = 0; c < result.poses.size(); ++c) {
        if (result.poses[c].has_value()) {
            estimated.push_back(camera_centre(*result.poses[c]));
            reference.push_back(truth[c]);
        }
    }
    const std::optional<Similarity> sim = estimate_similarity(estimated, reference);
    if (!sim) {
        return 1.0e9;
    }
    double worst = 0.0;
    double lo = 1.0e18, hi = -1.0e18;
    for (std::size_t i = 0; i < estimated.size(); ++i) {
        worst = std::max(worst, (sim->apply(estimated[i]) - reference[i]).norm());
        lo = std::min(lo, reference[i].x());
        hi = std::max(hi, reference[i].x());
    }
    return worst / std::max(hi - lo, 1.0e-9);
}

bool bit_identical(const BuilderResult& a, const BuilderResult& b) {
    if (a.poses.size() != b.poses.size() || a.points.size() != b.points.size() ||
        a.registered != b.registered) {
        return false;
    }
    for (std::size_t c = 0; c < a.poses.size(); ++c) {
        if (a.poses[c].has_value() != b.poses[c].has_value()) {
            return false;
        }
        if (a.poses[c].has_value() &&
            (a.poses[c]->R != b.poses[c]->R || a.poses[c]->t != b.poses[c]->t)) {
            return false;
        }
    }
    for (std::size_t t = 0; t < a.points.size(); ++t) {
        if (a.points[t].has_value() != b.points[t].has_value()) {
            return false;
        }
        if (a.points[t].has_value() && *a.points[t] != *b.points[t]) {
            return false;
        }
    }
    return true;
}

HierarchyOptions hierarchy_with_group(std::size_t group_size) {
    HierarchyOptions options;
    options.group_size = group_size;
    return options;
}

// ---------------------------------------------------------------------------
// Hierarchical alignment
// ---------------------------------------------------------------------------

TEST(Hierarchical, MatchesIncrementalOnSmall) {
    const Scene scene = combine({make_strip(0, 32, 0.0, 2000, 11)});
    const BuilderResult plain = build_incremental(scene.input, BuilderOptions{});
    const HierarchyResult grouped =
        build_hierarchical(scene.input, BuilderOptions{}, hierarchy_with_group(10));

    ASSERT_FALSE(grouped.fell_back_to_incremental);
    EXPECT_GE(grouped.groups_initial, 3U);
    EXPECT_EQ(plain.registered, 32U);
    EXPECT_EQ(grouped.build.registered, plain.registered);
    for (std::size_t c = 0; c < plain.poses.size(); ++c) {
        EXPECT_EQ(plain.poses[c].has_value(), grouped.build.poses[c].has_value()) << "camera " << c;
    }
    EXPECT_LE(grouped.build.final_rms_px, 1.10 * plain.final_rms_px + 0.02)
        << "hierarchical " << grouped.build.final_rms_px << " vs incremental "
        << plain.final_rms_px;
    const double plain_error = centre_error_fraction(plain, scene.centres);
    const double grouped_error = centre_error_fraction(grouped.build, scene.centres);
    std::printf("[hierarchical] small: rms %.4f vs %.4f px, centre error %.5f vs %.5f of extent\n",
                grouped.build.final_rms_px, plain.final_rms_px, grouped_error, plain_error);
    EXPECT_LT(grouped_error, 0.005);
    ASSERT_EQ(grouped.components.size(), 1U);
    EXPECT_EQ(grouped.components[0], 32U);
}

TEST(Hierarchical, MergeByTracks) {
    // One continuous strip: the groups it is cut into overlap through the
    // images at the cut, and those shared tracks are the only link.
    const Scene scene = combine({make_strip(0, 24, 0.0, 1500, 23)});
    const HierarchyResult grouped =
        build_hierarchical(scene.input, BuilderOptions{}, hierarchy_with_group(12));

    ASSERT_FALSE(grouped.fell_back_to_incremental);
    EXPECT_GE(grouped.groups_initial, 2U);
    EXPECT_FALSE(grouped.merge_rounds.empty());
    ASSERT_EQ(grouped.components.size(), 1U);
    EXPECT_EQ(grouped.components[0], 24U);
    EXPECT_EQ(grouped.build.registered, 24U);
    const double error = centre_error_fraction(grouped.build, scene.centres);
    std::printf("[hierarchical] merge: centre error %.5f of extent\n", error);
    EXPECT_LE(error, 0.001);
}

TEST(Hierarchical, ComponentsSplit) {
    // Two strips far apart that share no tracks: two components, none discarded.
    const Scene scene =
        combine({make_strip(0, 12, 0.0, 800, 31), make_strip(12, 12, 1000.0, 800, 32)});
    const HierarchyResult grouped =
        build_hierarchical(scene.input, BuilderOptions{}, hierarchy_with_group(12));

    ASSERT_FALSE(grouped.fell_back_to_incremental);
    EXPECT_EQ(grouped.groups_initial, 2U);
    ASSERT_EQ(grouped.components.size(), 2U);
    EXPECT_EQ(grouped.components[0], 12U);
    EXPECT_EQ(grouped.components[1], 12U);
    ASSERT_EQ(grouped.component_cameras.size(), 2U);

    std::set<std::int32_t> covered;
    for (const std::vector<std::int32_t>& cameras : grouped.component_cameras) {
        EXPECT_TRUE(std::is_sorted(cameras.begin(), cameras.end()));
        covered.insert(cameras.begin(), cameras.end());
    }
    EXPECT_EQ(covered.size(), 24U);

    // Only the main component carries poses.
    EXPECT_EQ(grouped.build.registered, 12U);
    std::size_t posed = 0;
    for (const std::optional<AbsolutePose>& pose : grouped.build.poses) {
        posed += pose.has_value() ? 1U : 0U;
    }
    EXPECT_EQ(posed, 12U);
    for (const std::int32_t id : grouped.component_cameras[0]) {
        EXPECT_TRUE(grouped.build.poses[static_cast<std::size_t>(id)].has_value());
    }
}

TEST(Hierarchical, Deterministic) {
    const Scene scene = combine({make_strip(0, 20, 0.0, 1200, 41)});
    const HierarchyResult first =
        build_hierarchical(scene.input, BuilderOptions{}, hierarchy_with_group(8));
    const HierarchyResult second =
        build_hierarchical(scene.input, BuilderOptions{}, hierarchy_with_group(8));
    EXPECT_TRUE(bit_identical(first.build, second.build));
    EXPECT_EQ(first.groups_initial, second.groups_initial);
    EXPECT_EQ(first.merge_rounds, second.merge_rounds);
    EXPECT_EQ(first.components, second.components);
    EXPECT_EQ(first.component_cameras, second.component_cameras);
}

TEST(Hierarchical, DefaultsUnchanged) {
    const Scene scene = combine({make_strip(0, 14, 0.0, 900, 51)});
    const BuilderResult plain = build_incremental(scene.input, BuilderOptions{});

    // One group covers every camera: the hierarchical entry point IS the
    // incremental builder.
    const HierarchyResult one_group =
        build_hierarchical(scene.input, BuilderOptions{}, hierarchy_with_group(50));
    EXPECT_TRUE(one_group.fell_back_to_incremental);
    EXPECT_TRUE(bit_identical(plain, one_group.build));

    // A continued alignment is incremental's job too, whatever the group size.
    BuilderInput seeded = scene.input;
    for (std::size_t c = 0; c < 4; ++c) {
        seeded.cameras[c].initial_pose = plain.poses[c];
    }
    const BuilderResult continued_plain = build_incremental(seeded, BuilderOptions{});
    const HierarchyResult continued =
        build_hierarchical(seeded, BuilderOptions{}, hierarchy_with_group(5));
    EXPECT_TRUE(continued.fell_back_to_incremental);
    EXPECT_TRUE(bit_identical(continued_plain, continued.build));

    // The task's hierarchical switch is off by default.
    Params params;
    AlignCamerasTask().declare_params(params);
    EXPECT_EQ(params.get_int("group_size"), 0);
}

// ---------------------------------------------------------------------------
// AlignCameras and chunk components
// ---------------------------------------------------------------------------

/// A chunk holding the scene's cameras and tie points, ready for AlignCameras.
Document make_document(const Scene& scene) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Sensor sensor;
    sensor.label = "sensor";
    sensor.width = kWidth;
    sensor.height = kHeight;
    sensor.calibration = frame_calibration();
    chunk.sensors().push_back(sensor);
    for (std::size_t c = 0; c < scene.input.cameras.size(); ++c) {
        Camera camera;
        camera.id = scene.input.cameras[c].id;
        camera.sensor_id = 0;
        camera.label = "cam" + std::to_string(camera.id);
        chunk.reserve_id(camera.id);
        chunk.cameras().push_back(camera);
        KeypointSet set;
        set.camera_id = camera.id;
        set.keypoints = scene.keypoints[c];
        set.descriptors.resize(set.keypoints.size());
        chunk.tie_points().keypoint_sets.push_back(std::move(set));
    }
    chunk.tie_points().matches = scene.input.matches;
    chunk.tie_points().tracks = scene.input.tracks;
    return document;
}

void run_align(Document& document, std::int64_t group_size) {
    Params params = make_params(builtin_registry().require("AlignCameras"));
    if (group_size != 0) {
        params.set("group_size", group_size);
    }
    run_task(builtin_registry(), document, "AlignCameras", params);
}

TEST(HierarchicalComponents, DefaultAlignCamerasMatchesTheIncrementalBuilder) {
    const Scene scene = combine({make_strip(0, 12, 0.0, 700, 61)});
    Document document = make_document(scene);
    run_align(document, 0);
    const Chunk& chunk = *document.active_chunk();
    EXPECT_TRUE(chunk.components().empty());

    BuilderOptions options;
    const BuilderResult direct = build_incremental(scene.input, options);
    ASSERT_EQ(direct.registered, 12U);
    for (std::size_t c = 0; c < chunk.cameras().size(); ++c) {
        ASSERT_TRUE(direct.poses[c].has_value());
        EXPECT_TRUE(chunk.cameras()[c].enabled);
        const Eigen::Matrix3d R = chunk.cameras()[c].pose.block<3, 3>(0, 0);
        const Eigen::Vector3d t = chunk.cameras()[c].pose.block<3, 1>(0, 3);
        EXPECT_TRUE(R == direct.poses[c]->R) << "camera " << c;
        EXPECT_TRUE(t == direct.poses[c]->t) << "camera " << c;
    }
}

TEST(HierarchicalComponents, AlignCamerasRecordsComponents) {
    const Scene scene =
        combine({make_strip(0, 10, 0.0, 600, 71), make_strip(10, 10, 1000.0, 600, 72)});
    Document document = make_document(scene);
    run_align(document, 10);

    const Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.components().size(), 2U);
    EXPECT_TRUE(chunk.is_valid());
    EXPECT_TRUE(chunk.components()[0].placed);
    EXPECT_FALSE(chunk.components()[1].placed);
    EXPECT_EQ(chunk.components()[0].camera_ids.size(), 10U);
    EXPECT_EQ(chunk.components()[1].camera_ids.size(), 10U);

    std::size_t enabled = 0;
    for (const Camera& camera : chunk.cameras()) {
        enabled += camera.enabled ? 1U : 0U;
    }
    EXPECT_EQ(enabled, 10U);
    for (const std::int32_t id : chunk.components()[0].camera_ids) {
        EXPECT_TRUE(chunk.cameras()[static_cast<std::size_t>(id)].enabled);
    }

    // A later plain alignment supersedes the components.
    run_align(document, 0);
    EXPECT_TRUE(document.active_chunk()->components().empty());
}

TEST(HierarchicalComponents, RejectsATinyGroupSize) {
    const Scene scene = combine({make_strip(0, 6, 0.0, 300, 81)});
    Document document = make_document(scene);
    EXPECT_ANY_THROW(run_align(document, 2));
}

TEST(HierarchicalComponents, StoreComponentsAllocatesSortedIds) {
    Chunk chunk("c");
    sfm::store_components(chunk, {{0, 1, 2}, {5, 6}});
    ASSERT_EQ(chunk.components().size(), 2U);
    EXPECT_LT(chunk.components()[0].id, chunk.components()[1].id);
    EXPECT_TRUE(chunk.components()[0].placed);
    EXPECT_FALSE(chunk.components()[1].placed);
    EXPECT_EQ(chunk.components()[1].label, "Component 2");
    EXPECT_TRUE(chunk.is_valid());

    const Chunk copy = chunk;
    EXPECT_EQ(copy.components(), chunk.components());
    EXPECT_TRUE(copy == chunk);
}

}  // namespace
}  // namespace alphashape::sfm
