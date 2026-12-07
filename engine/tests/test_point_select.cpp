// Point selection and editing: the selection rules, the combine modes, crop / remove /
// invert, class assignment, and the undo round-trips of every edit.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "common/algorithm/point_cloud/select_task.hpp"
#include "common/commands/cloud_commands.hpp"
#include "common/commands/command.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/mask.hpp"
#include "common/core/shapes.hpp"
#include "common/tasks/registry.hpp"
#include "model/camera/calibration.hpp"
#include "model/cloud/cloud_ops.hpp"
#include "model/cloud/point_attributes.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

using TaskArgs = std::vector<std::pair<std::string, ParamValue>>;

struct Scene {
    Document document;
    Chunk* chunk = nullptr;

    explicit Scene(PointCloud cloud) {
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());
        chunk->point_cloud() = std::move(cloud);
    }
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;

    void run(const std::string& task, const TaskArgs& extra = {}) {
        Params params = make_params(builtin_registry().require(task));
        for (const auto& [name, value] : extra) {
            params.set(name, value);
        }
        run_task(builtin_registry(), document, task, params);
    }

    PointCloud& cloud() { return chunk->point_cloud(); }
};

std::size_t count(const std::vector<std::uint8_t>& flags) {
    std::size_t n = 0;
    for (const std::uint8_t f : flags) {
        n += f != 0 ? 1U : 0U;
    }
    return n;
}

/// A hundred points on the Z axis at heights 0..99.
PointCloud make_column() {
    PointCloud cloud;
    for (int i = 0; i < 100; ++i) {
        cloud.points.emplace_back(0.0, 0.0, static_cast<double>(i));
    }
    return cloud;
}

/// A 10 x 10 grid of points at half-unit spacing, cell centres in [0.25, 4.75].
PointCloud make_grid() {
    PointCloud cloud;
    for (int y = 0; y < 10; ++y) {
        for (int x = 0; x < 10; ++x) {
            cloud.points.emplace_back(0.25 + 0.5 * x, 0.25 + 0.5 * y, 1.0);
        }
    }
    return cloud;
}

Shape square(double lo, double hi, const std::string& layer) {
    Shape shape;
    shape.id = 1;
    shape.type = ShapeType::Polygon;
    shape.label = "square";
    shape.layer = layer;
    shape.vertices = {{lo, lo, 0.0}, {hi, lo, 0.0}, {hi, hi, 0.0}, {lo, hi, 0.0}};
    return shape;
}

}  // namespace

TEST(PointSelect, HeightRangeExact) {
    Scene scene(make_column());
    scene.run("SelectPointsByHeight", {{"min", 10.0}, {"max", 19.0}});
    ASSERT_EQ(scene.cloud().selected.size(), 100U);
    EXPECT_EQ(count(scene.cloud().selected), 10U);
    for (std::size_t i = 0; i < 100; ++i) {
        EXPECT_EQ(scene.cloud().selected[i] != 0, i >= 10 && i <= 19) << i;
    }
    // A reversed range is an error and leaves the selection alone.
    EXPECT_THROW(scene.run("SelectPointsByHeight", {{"min", 5.0}, {"max", 1.0}}), ValueError);
    EXPECT_EQ(count(scene.cloud().selected), 10U);
    // The defaults are unbounded: everything.
    scene.run("SelectPointsByHeight");
    EXPECT_EQ(count(scene.cloud().selected), 100U);
}

TEST(PointSelect, CombineModes) {
    Scene scene(make_column());
    scene.run("SelectPointsByHeight", {{"min", 0.0}, {"max", 49.0}});
    scene.run("SelectPointsByHeight",
              {{"min", 40.0}, {"max", 59.0}, {"combine", std::string("add")}});
    EXPECT_EQ(count(scene.cloud().selected), 60U);
    scene.run("SelectPointsByHeight",
              {{"min", 0.0}, {"max", 9.0}, {"combine", std::string("subtract")}});
    EXPECT_EQ(count(scene.cloud().selected), 50U);
    scene.run("SelectPointsByHeight",
              {{"min", 50.0}, {"max", 99.0}, {"combine", std::string("intersect")}});
    EXPECT_EQ(count(scene.cloud().selected), 10U);
    EXPECT_THROW(scene.run("SelectPointsByHeight", {{"combine", std::string("xor")}}),
                 ValueError);
}

TEST(PointSelect, ColourTolerance) {
    PointCloud cloud = make_column();
    for (int i = 0; i < 100; ++i) {
        // Reds 100..199 with fixed green and blue.
        cloud.colours.push_back(static_cast<std::uint8_t>(100 + i));
        cloud.colours.push_back(50);
        cloud.colours.push_back(60);
    }
    Scene scene(std::move(cloud));
    scene.run("SelectPointsByColor", {{"colour", std::string("#963c32")}});  // (150, 60, 50)
    EXPECT_EQ(count(scene.cloud().selected), 0U);  // green is 50, not 60
    scene.run("SelectPointsByColor", {{"colour", std::string("#963280")}});
    EXPECT_EQ(count(scene.cloud().selected), 0U);
    scene.run("SelectPointsByColor", {{"colour", std::string("#96323c")}});  // (150, 50, 60)
    EXPECT_EQ(count(scene.cloud().selected), 1U);
    EXPECT_NE(scene.cloud().selected[50], 0);
    scene.run("SelectPointsByColor",
              {{"colour", std::string("#96323c")}, {"tolerance", std::int64_t{5}}});
    EXPECT_EQ(count(scene.cloud().selected), 11U);  // reds 145..155
    scene.run("SelectPointsByColor",
              {{"colour", std::string("96323c")}, {"tolerance", std::int64_t{255}}});
    EXPECT_EQ(count(scene.cloud().selected), 100U);

    EXPECT_THROW(scene.run("SelectPointsByColor", {{"colour", std::string("red")}}), ValueError);
    EXPECT_THROW(scene.run("SelectPointsByColor"), ValueError);
    EXPECT_THROW(scene.run("SelectPointsByColor", {{"colour", std::string("#ggggggg")}}),
                 ValueError);

    Scene plain(make_column());
    EXPECT_THROW(plain.run("SelectPointsByColor", {{"colour", std::string("#000000")}}),
                 ValueError);
}

TEST(PointSelect, PolygonInside) {
    Scene scene(make_grid());
    scene.chunk->shapes().features.push_back(square(1.0, 3.0, "crop"));
    scene.run("SelectPointsByShapes", {{"shapes_layer", std::string("crop")}});
    // Cell centres 1.25, 1.75, 2.25, 2.75 on each axis: a 4 x 4 block.
    EXPECT_EQ(count(scene.cloud().selected), 16U);
    for (std::size_t i = 0; i < scene.cloud().points.size(); ++i) {
        const Eigen::Vector3d& p = scene.cloud().points[i];
        const bool in = p.x() > 1.0 && p.x() < 3.0 && p.y() > 1.0 && p.y() < 3.0;
        EXPECT_EQ(scene.cloud().selected[i] != 0, in) << i;
    }
    scene.run("SelectPointsByShapes",
              {{"shapes_layer", std::string("crop")}, {"mode", std::string("outside")}});
    EXPECT_EQ(count(scene.cloud().selected), 84U);

    // The other layer is empty: inside selects nothing (and warns).
    scene.run("SelectPointsByShapes", {{"shapes_layer", std::string("other")}});
    EXPECT_EQ(count(scene.cloud().selected), 0U);
}

TEST(PointSelect, PolygonConcaveAndAltitude) {
    Scene scene(make_grid());
    Shape ell;
    ell.id = 2;
    ell.type = ShapeType::Polygon;
    ell.layer = "ell";
    // An L: the 0..4 square minus its upper right 2..4 corner.
    ell.vertices = {{0.0, 0.0, 0.0}, {4.0, 0.0, 0.0}, {4.0, 2.0, 0.0},
                    {2.0, 2.0, 0.0}, {2.0, 4.0, 0.0}, {0.0, 4.0, 0.0}};
    scene.chunk->shapes().features.push_back(ell);
    scene.run("SelectPointsByShapes", {{"shapes_layer", std::string("ell")}});
    EXPECT_EQ(count(scene.cloud().selected), 48U);  // 8 x 8 block minus the 4 x 4 corner

    // An altitude range that excludes z = 1 selects nothing.
    scene.chunk->shapes().features[0].attributes["min_altitude"] = "2.0";
    scene.run("SelectPointsByShapes", {{"shapes_layer", std::string("ell")}});
    EXPECT_EQ(count(scene.cloud().selected), 0U);
    scene.chunk->shapes().features[0].attributes["min_altitude"] = "abc";
    EXPECT_THROW(scene.run("SelectPointsByShapes", {{"shapes_layer", std::string("ell")}}),
                 ValueError);
    scene.chunk->shapes().features[0].attributes.clear();
    scene.chunk->shapes().features[0].attributes["EPSG"] = "4326";
    EXPECT_THROW(scene.run("SelectPointsByShapes", {{"shapes_layer", std::string("ell")}}),
                 ValueError);
}

TEST(PointSelect, MaskProjection) {
    constexpr int kWidth = 100;
    constexpr int kHeight = 80;
    PointCloud cloud;
    // Points at depth 5; u = 20 x + 50, so x in (-2.5, 2.5) lands inside the image and
    // no point sits on the mask edge (x = 0).
    for (int row = 0; row < 4; ++row) {
        for (int k = -10; k < 10; ++k) {
            cloud.points.emplace_back((k + 0.5) * 0.2, -0.3 + 0.2 * row, 5.0);
        }
    }
    // One point behind the camera and one far outside the image.
    cloud.points.emplace_back(-1.0, 0.0, -5.0);
    cloud.points.emplace_back(-30.0, 0.0, 5.0);
    Scene scene(std::move(cloud));

    Sensor sensor;
    sensor.width = kWidth;
    sensor.height = kHeight;
    sensor.calibration = Calibration::initial(CameraType::Frame, kWidth, kHeight, 100.0);
    scene.chunk->sensors().push_back(sensor);
    Camera camera;
    camera.id = 0;
    camera.sensor_id = 0;
    camera.enabled = true;
    camera.pose = Transform::Identity();
    scene.chunk->cameras().push_back(camera);

    Mask mask;
    mask.camera_id = 0;
    mask.width = kWidth;
    mask.height = kHeight;
    mask.data.assign(static_cast<std::size_t>(kWidth) * static_cast<std::size_t>(kHeight), 255);
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth / 2; ++x) {
            mask.data[static_cast<std::size_t>(y) * static_cast<std::size_t>(kWidth) +
                      static_cast<std::size_t>(x)] = 0;
        }
    }
    scene.chunk->set_mask(mask);

    scene.run("SelectPointsByMask");
    ASSERT_EQ(scene.cloud().selected.size(), scene.cloud().points.size());
    EXPECT_EQ(count(scene.cloud().selected), 40U);  // the left half of every row
    for (std::size_t i = 0; i < 80; ++i) {
        EXPECT_EQ(scene.cloud().selected[i] != 0, scene.cloud().points[i].x() < 0.0) << i;
    }
    EXPECT_EQ(scene.cloud().selected[80], 0);
    EXPECT_EQ(scene.cloud().selected[81], 0);

    // A mask of another size is sampled by scaling the pixel position.
    Mask coarse;
    coarse.camera_id = 0;
    coarse.width = 10;
    coarse.height = 8;
    coarse.data.assign(80, 255);
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 5; ++x) {
            coarse.data[static_cast<std::size_t>(y) * 10 + static_cast<std::size_t>(x)] = 0;
        }
    }
    scene.chunk->set_mask(coarse);
    scene.run("SelectPointsByMask", {{"require", std::string("all")}});
    EXPECT_EQ(count(scene.cloud().selected), 40U);

    // A chunk with no masks selects nothing.
    scene.chunk->remove_mask(0);
    scene.run("SelectPointsByMask");
    EXPECT_EQ(count(scene.cloud().selected), 0U);
    EXPECT_THROW(scene.run("SelectPointsByMask", {{"require", std::string("some")}}),
                 ValueError);
}

TEST(PointSelect, MaskRequireAllNeedsEveryCamera) {
    constexpr int kSize = 40;
    PointCloud cloud;
    cloud.points.emplace_back(-0.5, 0.0, 5.0);  // left in both cameras
    Scene scene(std::move(cloud));
    Sensor sensor;
    sensor.width = kSize;
    sensor.height = kSize;
    sensor.calibration = Calibration::initial(CameraType::Frame, kSize, kSize, 40.0);
    scene.chunk->sensors().push_back(sensor);
    for (int id = 0; id < 2; ++id) {
        Camera camera;
        camera.id = id;
        camera.sensor_id = 0;
        camera.enabled = true;
        scene.chunk->cameras().push_back(camera);
        Mask mask;
        mask.camera_id = id;
        mask.width = kSize;
        mask.height = kSize;
        // Camera 0 masks the left half; camera 1 masks nothing.
        mask.data.assign(static_cast<std::size_t>(kSize) * static_cast<std::size_t>(kSize), 255);
        if (id == 0) {
            for (int y = 0; y < kSize; ++y) {
                for (int x = 0; x < kSize / 2; ++x) {
                    mask.data[static_cast<std::size_t>(y) * static_cast<std::size_t>(kSize) +
                              static_cast<std::size_t>(x)] = 0;
                }
            }
        }
        scene.chunk->set_mask(mask);
    }
    scene.run("SelectPointsByMask", {{"require", std::string("any")}});
    EXPECT_EQ(count(scene.cloud().selected), 1U);
    scene.run("SelectPointsByMask", {{"require", std::string("all")}});
    EXPECT_EQ(count(scene.cloud().selected), 0U);
}

TEST(PointSelect, RegionBox) {
    Scene scene(make_grid());
    scene.chunk->region().centre = Eigen::Vector3d(2.5, 2.5, 1.0);
    scene.chunk->region().size = Eigen::Vector3d(2.0, 2.0, 4.0);
    scene.chunk->region().rotation = Eigen::Matrix3d::Identity();
    scene.run("SelectPointsByRegion");
    EXPECT_EQ(count(scene.cloud().selected), 16U);  // x, y in [1.5, 3.5]: 1.75 .. 3.25
    scene.run("SelectPointsByRegion", {{"mode", std::string("outside")}});
    EXPECT_EQ(count(scene.cloud().selected), 84U);
    EXPECT_THROW(scene.run("SelectPointsByRegion", {{"mode", std::string("near")}}), ValueError);
}

TEST(PointSelect, WithoutACloudIsAnError) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    for (const char* task : {"SelectPointsByHeight", "InvertSelection", "CropSelectedPoints",
                             "RemoveSelectedPoints", "AssignClass"}) {
        Params params = make_params(builtin_registry().require(task));
        EXPECT_THROW(run_task(builtin_registry(), document, task, params), ValueError) << task;
    }
}

TEST(PointEdit, CropRemovesOutside) {
    PointCloud cloud = make_column();
    cloud.confidence.assign(100, 0.5F);
    for (int i = 0; i < 100; ++i) {
        cloud.colours.push_back(static_cast<std::uint8_t>(i));
        cloud.colours.push_back(1);
        cloud.colours.push_back(2);
    }
    Scene scene(std::move(cloud));
    scene.run("SelectPointsByHeight", {{"min", 20.0}, {"max", 29.0}});
    scene.run("CropSelectedPoints");
    const PointCloud& after = scene.cloud();
    ASSERT_EQ(after.points.size(), 10U);
    EXPECT_EQ(after.points.front().z(), 20.0);
    EXPECT_EQ(after.points.back().z(), 29.0);
    EXPECT_EQ(after.colours.size(), 30U);
    EXPECT_EQ(after.colours[0], 20);
    EXPECT_EQ(after.confidence.size(), 10U);
    // The cropped points stay selected.
    EXPECT_EQ(count(after.selected), 10U);
    // Nothing selected: cropping would empty the cloud.
    scene.run("InvertSelection");
    EXPECT_EQ(count(scene.cloud().selected), 0U);
    EXPECT_THROW(scene.run("CropSelectedPoints"), ValueError);
    EXPECT_EQ(scene.cloud().points.size(), 10U);
}

TEST(PointEdit, RemoveAndInvert) {
    Scene scene(make_column());
    scene.run("SelectPointsByHeight", {{"min", 0.0}, {"max", 29.0}});
    EXPECT_EQ(count(scene.cloud().selected), 30U);
    scene.run("InvertSelection");
    EXPECT_EQ(count(scene.cloud().selected), 70U);  // 30 + 70 = N
    scene.run("InvertSelection");
    EXPECT_EQ(count(scene.cloud().selected), 30U);
    scene.run("RemoveSelectedPoints");
    ASSERT_EQ(scene.cloud().points.size(), 70U);
    EXPECT_EQ(scene.cloud().points.front().z(), 30.0);
    EXPECT_EQ(count(scene.cloud().selected), 0U);
    // Nothing selected: removing is a no-op.
    scene.run("RemoveSelectedPoints");
    EXPECT_EQ(scene.cloud().points.size(), 70U);
    // Everything selected: refused, the cloud survives.
    scene.run("InvertSelection");
    EXPECT_EQ(count(scene.cloud().selected), 70U);
    EXPECT_THROW(scene.run("RemoveSelectedPoints"), ValueError);
    EXPECT_EQ(scene.cloud().points.size(), 70U);
}

TEST(PointEdit, UndoRestoresSelection) {
    Scene scene(make_column());
    UndoStack stack(&scene.document);
    const std::int32_t id = scene.chunk->id();
    EXPECT_TRUE(scene.cloud().selected.empty());

    std::vector<std::uint8_t> first(100, 0);
    for (std::size_t i = 0; i < 25; ++i) {
        first[i] = 1;
    }
    stack.execute(make_set_point_selection_command(id, first));
    EXPECT_EQ(scene.cloud().selected, first);

    std::vector<std::uint8_t> second(100, 1);
    stack.execute(make_set_point_selection_command(id, second, "Invert"));
    EXPECT_EQ(scene.cloud().selected, second);

    stack.undo();
    EXPECT_EQ(scene.cloud().selected, first);
    stack.undo();
    EXPECT_TRUE(scene.cloud().selected.empty());
    stack.redo();
    EXPECT_EQ(scene.cloud().selected, first);

    // A selection of the wrong length is refused and changes nothing.
    EXPECT_THROW(stack.execute(make_set_point_selection_command(id, std::vector<std::uint8_t>(7, 1))),
                 ValueError);
    EXPECT_EQ(scene.cloud().selected, first);
    EXPECT_THROW(stack.execute(make_set_point_selection_command(id + 99, first)), ValueError);

    // Crop is one undoable step that brings every point and the selection back.
    const PointCloud before = scene.cloud();
    stack.execute(make_crop_selected_points_command(*scene.chunk));
    EXPECT_EQ(scene.cloud().points.size(), 25U);
    stack.undo();
    EXPECT_EQ(scene.cloud(), before);
}

TEST(PointEdit, AssignClass) {
    Scene scene(make_column());

    // Nothing selected: every point takes the class.
    scene.run("AssignClass", {{"class_value", std::int64_t{2}}});
    ASSERT_EQ(scene.cloud().classes.size(), 100U);
    for (const std::uint8_t c : scene.cloud().classes) {
        EXPECT_EQ(c, 2);
    }
    // Selected: only those.
    scene.run("SelectPointsByHeight", {{"min", 0.0}, {"max", 9.0}});
    scene.run("AssignClass", {{"class_value", std::int64_t{5}}});
    for (std::size_t i = 0; i < 100; ++i) {
        EXPECT_EQ(scene.cloud().classes[i], i < 10 ? 5 : 2) << i;
    }
    // Class 0 resets.
    scene.run("AssignClass", {{"class_value", std::int64_t{0}}});
    for (std::size_t i = 0; i < 10; ++i) {
        EXPECT_EQ(scene.cloud().classes[i], 0);
    }
    EXPECT_EQ(scene.cloud().classes[50], 2);
    EXPECT_THROW(scene.run("AssignClass", {{"class_value", std::int64_t{18}}}), ValueError);
    EXPECT_THROW(scene.run("AssignClass", {{"class_value", std::int64_t{-1}}}), ValueError);

    // The command restores the previous classes, absence included.
    Scene fresh(make_column());
    UndoStack fresh_stack(&fresh.document);
    fresh_stack.execute(make_assign_class_command(*fresh.chunk, 3));
    EXPECT_EQ(fresh.cloud().classes.size(), 100U);
    fresh_stack.undo();
    EXPECT_TRUE(fresh.cloud().classes.empty());
}

TEST(PointEdit, AssignClassMillionPoints) {
    PointCloud cloud;
    cloud.points.assign(1000000, Eigen::Vector3d::Zero());
    cloud.selected.assign(cloud.points.size(), 0);
    for (std::size_t i = 0; i < cloud.selected.size(); i += 3) {
        cloud.selected[i] = 1;
    }
    Scene scene(std::move(cloud));
    const auto start = std::chrono::steady_clock::now();
    scene.run("AssignClass", {{"class_value", std::int64_t{2}}});
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "[perf] AssignClass on 1M points: " << seconds << " s\n";
    std::size_t assigned = 0;
    for (const std::uint8_t c : scene.cloud().classes) {
        assigned += c == 2 ? 1U : 0U;
    }
    EXPECT_EQ(assigned, 333334U);
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(seconds, 2.0);
    }
}

}  // namespace alphashape
