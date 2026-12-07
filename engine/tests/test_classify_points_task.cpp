// The ClassifyPoints and ClassifyOverlapPoints tasks: class restriction, the
// confidence gate, the source filter, the missing-model error and the overlap vote.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/point_cloud/classify_overlap_task.hpp"
#include "common/algorithm/point_cloud/point_classification.hpp"
#include "common/commands/command.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "model/cloud/point_attributes.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

namespace pc = point_classification;
namespace fs = std::filesystem;

constexpr std::uint8_t kUnclassified = class_index(PointClass::Unclassified);
constexpr std::uint8_t kGround = class_index(PointClass::Ground);
constexpr std::uint8_t kHighVeg = class_index(PointClass::HighVegetation);
constexpr std::uint8_t kOverlap = class_index(PointClass::OverlapPoints);

/// A model file that always scores class `winner` highest by `margin`.
std::string write_constant_model(std::uint8_t winner, double margin) {
    std::string text =
        "tree\nversion=v4\nnum_class=18\nnum_tree_per_iteration=18\nmax_feature_idx=23\n"
        "objective=multiclass num_class:18\n\n";
    for (int c = 0; c < 18; ++c) {
        text += "Tree=" + std::to_string(c) + "\nnum_leaves=1\nleaf_value=" +
                std::to_string(c == winner ? margin : 0.0) + "\n\n\n";
    }
    text += "end of trees\n";
    const std::string path = platform::unique_temp_path("alphashape_const_model_", ".txt");
    std::ofstream out(path, std::ios::binary);
    out << text;
    return path;
}

/// A flat 60 x 60 patch (class Ground) with a vertical post of points above its middle
/// (class HighVegetation): the two have clearly different local shape.
PointCloud make_patch_and_post(std::vector<std::uint8_t>& truth) {
    PointCloud cloud;
    for (int y = 0; y < 60; ++y) {
        for (int x = 0; x < 60; ++x) {
            cloud.points.emplace_back(0.1 * x, 0.1 * y, 0.0);
            truth.push_back(kGround);
        }
    }
    for (int h = 1; h <= 40; ++h) {
        for (int k = 0; k < 8; ++k) {
            const double angle = 0.785398163397448 * k;
            cloud.points.emplace_back(3.0 + 0.15 * std::cos(angle), 3.0 + 0.15 * std::sin(angle),
                                      0.1 * h);
            truth.push_back(kHighVeg);
        }
    }
    return cloud;
}

struct CloudScene {
    Document document;
    Chunk* chunk = nullptr;

    explicit CloudScene(PointCloud cloud) {
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());
        chunk->point_cloud() = std::move(cloud);
    }
    CloudScene(const CloudScene&) = delete;
    CloudScene& operator=(const CloudScene&) = delete;

    void run(const char* task, const std::vector<std::pair<std::string, ParamValue>>& extra) {
        Params params = make_params(builtin_registry().require(task));
        for (const auto& [name, value] : extra) {
            params.set(name, value);
        }
        run_task(builtin_registry(), document, task, params);
    }
};

/// Trains the quick classifier on the patch-and-post cloud and saves it.
std::string train_model(const PointCloud& cloud, const std::vector<std::uint8_t>& truth) {
    const pc::PointFeatures features = pc::compute_features(cloud, pc::FeatureOptions{});
    pc::TrainOptions options;
    options.rounds = 25;
    options.learning_rate = 0.2;
    options.leaves = 15;
    const pc::ClassifierModel model = pc::train_classifier(features, truth, options);
    const std::string path = platform::unique_temp_path("alphashape_trained_model_", ".txt");
    model.booster().save_file(path);
    return path;
}

std::size_t count_changed(const std::vector<std::uint8_t>& before,
                          const std::vector<std::uint8_t>& after) {
    std::size_t changed = 0;
    for (std::size_t i = 0; i < before.size(); ++i) {
        if (before[i] != after[i]) {
            ++changed;
        }
    }
    return changed;
}

}  // namespace

TEST(ClassifyPoints, TargetSubsetRespected) {
    std::vector<std::uint8_t> truth;
    PointCloud cloud = make_patch_and_post(truth);
    const std::string model = train_model(cloud, truth);
    CloudScene scene(std::move(cloud));

    // Every class may be assigned: the classifier recovers its training labels.
    scene.run("ClassifyPoints", {{"path_to_model", model}});
    const std::vector<std::uint8_t> all = scene.chunk->point_cloud().classes;
    ASSERT_EQ(all.size(), truth.size());
    std::size_t correct = 0;
    for (std::size_t i = 0; i < all.size(); ++i) {
        correct += all[i] == truth[i] ? 1U : 0U;
    }
    EXPECT_GE(static_cast<double>(correct) / static_cast<double>(all.size()), 0.95);

    // Restricted to Ground and Car: nothing else can be assigned.
    scene.chunk->point_cloud().classes.assign(truth.size(), kUnclassified);
    scene.run("ClassifyPoints",
              {{"path_to_model", model},
               {"target", std::vector<std::string>{"Ground", "Car"}}});
    for (const std::uint8_t value : scene.chunk->point_cloud().classes) {
        EXPECT_TRUE(value == kGround || value == class_index(PointClass::Car));
    }

    // A single target class takes every point.
    scene.chunk->point_cloud().classes.assign(truth.size(), kUnclassified);
    scene.run("ClassifyPoints",
              {{"path_to_model", model},
               {"target", std::vector<std::string>{"HighVegetation"}}});
    for (const std::uint8_t value : scene.chunk->point_cloud().classes) {
        EXPECT_EQ(value, kHighVeg);
    }
    std::error_code ec;
    fs::remove(model, ec);
}

TEST(ClassifyPoints, ConfidenceThresholdBehaviour) {
    std::vector<std::uint8_t> truth;
    PointCloud cloud = make_patch_and_post(truth);
    const std::string model = train_model(cloud, truth);
    cloud.classes.assign(truth.size(), kUnclassified);
    const std::vector<std::uint8_t> before = cloud.classes;
    CloudScene scene(std::move(cloud));

    std::size_t previous = before.size() + 1;
    std::size_t at_zero = 0;
    for (const double confidence : {0.0, 0.5, 0.8, 0.95, 0.999}) {
        scene.chunk->point_cloud().classes = before;
        scene.run("ClassifyPoints", {{"path_to_model", model}, {"confidence", confidence}});
        const std::size_t changed = count_changed(before, scene.chunk->point_cloud().classes);
        EXPECT_LE(changed, previous) << "confidence " << confidence;
        previous = changed;
        if (confidence == 0.0) {
            at_zero = changed;
        }
    }
    EXPECT_GT(at_zero, 0U);
    scene.chunk->point_cloud().classes = before;
    EXPECT_THROW(scene.run("ClassifyPoints", {{"path_to_model", model}, {"confidence", 1.5}}),
                 ValueError);
    std::error_code ec;
    fs::remove(model, ec);
}

TEST(ClassifyPoints, SourceClassAndUndo) {
    std::vector<std::uint8_t> truth;
    PointCloud cloud = make_patch_and_post(truth);
    cloud.classes.assign(truth.size(), kUnclassified);
    cloud.classes[5] = kHighVeg;  // not a candidate for the default source
    CloudScene scene(std::move(cloud));
    const PointCloud before = scene.chunk->point_cloud();
    const std::string model = write_constant_model(kGround, 5.0);

    scene.run("ClassifyPoints", {{"path_to_model", model}});
    const PointCloud& after = scene.chunk->point_cloud();
    EXPECT_EQ(after.classes[5], kHighVeg);
    EXPECT_EQ(after.classes[6], kGround);
    EXPECT_EQ(after.points, before.points);

    // Only point 5 is HighVegetation; it alone may become Water.
    const std::vector<std::uint8_t> classes = after.classes;
    scene.run("ClassifyPoints",
              {{"path_to_model", model}, {"source", std::string("HighVegetation")},
               {"target", std::vector<std::string>{"Water"}}});
    std::vector<std::uint8_t> expected = classes;
    expected[5] = class_index(PointClass::Water);
    EXPECT_EQ(scene.chunk->point_cloud().classes, expected);

    UndoStack stack(&scene.document);
    stack.execute(make_set_point_cloud_command(scene.chunk->id(), before, "Reset"));
    EXPECT_EQ(scene.chunk->point_cloud().classes, before.classes);

    EXPECT_THROW(scene.run("ClassifyPoints",
                           {{"path_to_model", model}, {"source", std::string("Nonsense")}}),
                 ValueError);
    EXPECT_THROW(scene.run("ClassifyPoints",
                           {{"path_to_model", model},
                            {"target", std::vector<std::string>{"Nonsense"}}}),
                 ValueError);
    std::error_code ec;
    fs::remove(model, ec);
}

TEST(ClassifyPoints, MissingModelIsAnError) {
    std::vector<std::uint8_t> truth;
    CloudScene scene(make_patch_and_post(truth));
    const std::string missing = platform::unique_temp_path("alphashape_no_model_", ".txt");
    try {
        scene.run("ClassifyPoints", {{"path_to_model", missing}});
        FAIL() << "a missing model must be an error";
    } catch (const Error& error) {
        EXPECT_NE(std::string(error.what()).find("DownloadModels"), std::string::npos);
    }
    EXPECT_TRUE(scene.chunk->point_cloud().classes.empty());

    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Params params = make_params(builtin_registry().require("ClassifyPoints"));
    EXPECT_THROW(run_task(builtin_registry(), document, "ClassifyPoints", params), ValueError);
}

TEST(ClassifyPoints, PerfOneMillionPoints) {
    PointCloud cloud;
    constexpr int kSide = 1000;
    cloud.points.reserve(static_cast<std::size_t>(kSide) * kSide);
    for (int y = 0; y < kSide; ++y) {
        for (int x = 0; x < kSide; ++x) {
            cloud.points.emplace_back(0.1 * x, 0.1 * y, 0.02 * std::sin(0.05 * x));
        }
    }
    CloudScene scene(std::move(cloud));
    const std::string model = write_constant_model(kGround, 5.0);
    const auto start = std::chrono::steady_clock::now();
    scene.run("ClassifyPoints", {{"path_to_model", model}});
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "[perf] classify 1M points: " << seconds << " s\n";
    EXPECT_EQ(scene.chunk->point_cloud().classes.size(), scene.chunk->point_cloud().points.size());
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(seconds, 60.0);
    }
    std::error_code ec;
    fs::remove(model, ec);
}

namespace {

constexpr int kWidth = 200;
constexpr int kHeight = 100;
constexpr double kFocal = 100.0;
constexpr double kDepth = 10.0;
constexpr double kBaseline = 10.0;

/// Two frame cameras, 100 px focal length, 200 x 100 images. Camera 0 sits at the
/// origin and sees x in [-10, 10] on the plane z = 10; camera 1 sits at x = 10 and
/// sees x in [0, 20]: the overlap strip is x in [0, 10].
void add_stereo_cameras(Chunk& chunk) {
    Sensor sensor;
    sensor.label = "sensor";
    sensor.type = CameraType::Frame;
    sensor.width = kWidth;
    sensor.height = kHeight;
    sensor.calibration.type = CameraType::Frame;
    sensor.calibration.width = kWidth;
    sensor.calibration.height = kHeight;
    sensor.calibration.f = kFocal;
    chunk.sensors().push_back(sensor);
    for (int k = 0; k < 2; ++k) {
        Camera camera;
        camera.id = chunk.allocate_id();
        camera.sensor_id = 0;
        camera.label = k == 0 ? "left" : "right";
        camera.enabled = true;
        camera.pose = Transform::Identity();
        camera.pose(0, 3) = k == 0 ? 0.0 : -kBaseline;  // world -> camera translation
        chunk.cameras().push_back(camera);
    }
}

/// A grid on the plane z = 10 across x in [-9.8, 19.8], y in [-4, 4], skipping the
/// band within a quarter unit of the strip edges (a pixel is 0.1 units there).
PointCloud make_stereo_plane(std::vector<std::uint8_t>& in_strip) {
    PointCloud cloud;
    for (double x = -9.8; x <= 19.8; x += 0.2) {
        if (std::min(std::abs(x), std::abs(x - kBaseline)) < 0.25) {
            continue;
        }
        for (double y = -4.0; y <= 4.0; y += 0.25) {
            cloud.points.emplace_back(x, y, kDepth);
            in_strip.push_back(x > 0.0 && x < kBaseline ? 1 : 0);
        }
    }
    return cloud;
}

double overlap_f1(const std::vector<std::uint8_t>& classes,
                  const std::vector<std::uint8_t>& truth) {
    double tp = 0.0;
    double fp = 0.0;
    double fn = 0.0;
    for (std::size_t i = 0; i < classes.size(); ++i) {
        const bool predicted = classes[i] == kOverlap;
        const bool actual = truth[i] != 0;
        tp += (predicted && actual) ? 1.0 : 0.0;
        fp += (predicted && !actual) ? 1.0 : 0.0;
        fn += (!predicted && actual) ? 1.0 : 0.0;
    }
    return 2.0 * tp / (2.0 * tp + fp + fn);
}

}  // namespace

TEST(ClassifyOverlap, SyntheticStereo) {
    std::vector<std::uint8_t> strip;
    CloudScene scene(make_stereo_plane(strip));
    add_stereo_cameras(*scene.chunk);
    scene.run("ClassifyOverlapPoints", {});
    const std::vector<std::uint8_t>& classes = scene.chunk->point_cloud().classes;
    ASSERT_EQ(classes.size(), strip.size());
    EXPECT_GE(overlap_f1(classes, strip), 0.99);
    // Exactly the strip, and the rest stays Unclassified.
    for (std::size_t i = 0; i < classes.size(); ++i) {
        EXPECT_EQ(classes[i], strip[i] != 0 ? kOverlap : kUnclassified) << i;
    }
}

TEST(ClassifyOverlap, SourceCameraAndCameraSubset) {
    std::vector<std::uint8_t> strip;
    PointCloud cloud = make_stereo_plane(strip);
    // Each point credits the camera on its side; the other camera still has to see it.
    CloudScene scene(std::move(cloud));
    add_stereo_cameras(*scene.chunk);
    // Camera ids come from the chunk's shared allocator, so read them back.
    PointCloud& stored = scene.chunk->point_cloud();
    for (const Eigen::Vector3d& p : stored.points) {
        stored.source_camera.push_back(scene.chunk->cameras()[p.x() < 0.5 * kBaseline ? 0 : 1].id);
    }
    scene.run("ClassifyOverlapPoints", {});
    EXPECT_GE(overlap_f1(scene.chunk->point_cloud().classes, strip), 0.99);

    // One camera alone can never make an overlap.
    scene.chunk->point_cloud().classes.clear();
    scene.run("ClassifyOverlapPoints", {{"cameras", std::vector<std::string>{"left"}}});
    for (const std::uint8_t value : scene.chunk->point_cloud().classes) {
        EXPECT_EQ(value, kUnclassified);
    }
    EXPECT_THROW(
        scene.run("ClassifyOverlapPoints", {{"cameras", std::vector<std::string>{"nobody"}}}),
        ValueError);
}

TEST(ClassifyOverlap, NearerPointHidesOnePointBehindIt) {
    // Two cameras 10 apart, a near point and a far point on the same ray of the left
    // camera: the far point is hidden from it, so only the right camera sees it.
    PointCloud cloud;
    cloud.points.emplace_back(0.0, 0.0, 5.0);   // near the left optical axis
    cloud.points.emplace_back(0.0, 0.0, 10.0);  // behind it, same pixel
    CloudScene scene(std::move(cloud));
    add_stereo_cameras(*scene.chunk);
    const std::vector<std::uint16_t> views =
        count_point_views(*scene.chunk, {}, Progress{});
    ASSERT_EQ(views.size(), 2U);
    EXPECT_EQ(views[1], 1U);
    // The near point is seen by the left camera; the right one sees it at x = -10 / 5 ->
    // u = 100 - 200: outside the image.
    EXPECT_EQ(views[0], 1U);
}

TEST(ClassifyOverlap, NoCloudIsAnError) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Params params = make_params(builtin_registry().require("ClassifyOverlapPoints"));
    EXPECT_THROW(run_task(builtin_registry(), document, "ClassifyOverlapPoints", params),
                 ValueError);
}

}  // namespace alphashape
