// Gui.*: the point-cloud and model tools of the 3-D view and the PointCloud / Model menus.
// Pure pieces (the class palette, the display colours, the brush, the screen selection, the
// count line) are checked directly; the menus, the viewport and the undo history through the
// offscreen harness.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <QAction>
#include <QLabel>
#include <QMenu>
#include <QSettings>
#include <QString>
#include <QStringList>

#include <Eigen/Core>

#include "apps/gui/model_tools.hpp"
#include "apps/gui/task_dialog.hpp"
#include "apps/gui/viewer/camera_controller.hpp"
#include "apps/gui/viewer/cloud_palette.hpp"
#include "apps/gui/viewer/cloud_tools.hpp"
#include "apps/gui/viewer/scene.hpp"
#include "apps/gui/viewer/viewport_widget.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "harness.hpp"
#include "model/cloud/cloud_ops.hpp"
#include "model/cloud/point_attributes.hpp"
#include "model/mesh/point_cloud.hpp"

using namespace alphashape;
using namespace alphashape::gui;
using alphashape::gui::testing::GuiTest;

namespace {

class Gui : public GuiTest {
protected:
    void SetUp() override {
        GuiTest::SetUp();
        Chunk& added = app().document().workspace().add_chunk("Chunk 1");
        chunk_id_ = added.id();
        app().document().set_active_chunk_id(chunk_id_);
        window().set_error_handler([this](const QString& title, const QString& message) {
            errors_.push_back(title + QStringLiteral(": ") + message);
        });
        window().cloud_model_tools().set_error_handler(
            [this](const QString& title, const QString& message) {
                errors_.push_back(title + QStringLiteral(": ") + message);
            });
    }

    Chunk& chunk() {
        for (const std::shared_ptr<Chunk>& candidate : app().document().workspace().chunks()) {
            if (candidate != nullptr && candidate->id() == chunk_id_) {
                return *candidate;
            }
        }
        throw std::runtime_error("the test chunk is gone");
    }

    /// `count` points on the X axis, 0.1 apart.
    void give_line_cloud(std::size_t count) {
        PointCloud& cloud = chunk().point_cloud();
        cloud.points.clear();
        for (std::size_t i = 0; i < count; ++i) {
            cloud.points.emplace_back(0.1 * static_cast<double>(i), 0.0, 0.0);
        }
        cloud.classes.clear();
        cloud.selected.clear();
    }

    std::int32_t chunk_id_ = -1;
    QStringList errors_;
};

std::size_t count_value(const std::vector<std::uint8_t>& values, std::uint8_t value) {
    std::size_t count = 0;
    for (const std::uint8_t entry : values) {
        count += entry == value ? 1U : 0U;
    }
    return count;
}

}  // namespace

TEST_F(Gui, CloudDialogsConstruct) {
    const std::vector<std::string> tasks = CloudModelTools::registered_tasks();
    ASSERT_FALSE(tasks.empty());
    // The tasks that exist on main are all offered.
    for (const char* expected : {"ClassifyGroundPoints", "ClassifyPoints", "FilterPointCloud",
                                 "SmoothPointCloud", "CleanPointCloud", "ColorizePointCloud",
                                 "SmoothModel", "DecimateModel", "CleanModel", "AssignClass"}) {
        EXPECT_NE(std::find(tasks.begin(), tasks.end(), std::string(expected)), tasks.end())
            << expected;
    }
    for (const std::string& task : tasks) {
        SCOPED_TRACE(task);
        const TaskEntry& entry = builtin_registry().require(task);
        QSettings store(scratch(QString::fromStdString(task) + QStringLiteral(".ini")),
                        QSettings::IniFormat);
        TaskDialog dialog(task, builtin_registry(), store);
        // Generated from the schema: every declared parameter has an editor, nothing else.
        for (const ParamSpec& spec : entry.schema.specs()) {
            EXPECT_NE(dialog.editor(spec.name), nullptr) << spec.name;
        }
        dialog.set_info_line(QStringLiteral("10 points"));
        ASSERT_NE(dialog.info_label(), nullptr);
        EXPECT_EQ(dialog.info_label()->text(), QStringLiteral("10 points"));
        dialog.set_destructive(true);
    }
    // Both menus exist and hold an action for every registered entry of their tables.
    EXPECT_NE(menu("menu.pointcloud"), nullptr);
    EXPECT_NE(menu("menu.model"), nullptr);
    CloudModelTools& tools = window().cloud_model_tools();
    std::vector<ToolEntry> entries = CloudModelTools::point_cloud_entries();
    for (ToolEntry& item : CloudModelTools::model_entries()) {
        entries.push_back(std::move(item));
    }
    for (const ToolEntry& item : entries) {
        const TaskEntry* found = builtin_registry().find(item.task);
        if (found != nullptr && found->enabled) {
            EXPECT_NE(tools.action(item.task), nullptr) << item.task;
        } else {
            EXPECT_EQ(tools.action(item.task), nullptr) << item.task;
        }
    }
}

TEST_F(Gui, MenuEnablingFollowsTheData) {
    CloudModelTools& tools = window().cloud_model_tools();
    tools.update_enabled();
    QAction* filter = tools.action("FilterPointCloud");
    ASSERT_NE(filter, nullptr);
    EXPECT_FALSE(filter->isEnabled());
    EXPECT_FALSE(filter->toolTip().isEmpty());

    give_line_cloud(10);
    tools.update_enabled();
    EXPECT_TRUE(filter->isEnabled());
    QAction* crop = action(QStringLiteral("action.pointcloud.crop"));
    ASSERT_NE(crop, nullptr);
    EXPECT_FALSE(crop->isEnabled());  // nothing selected yet

    chunk().point_cloud().selected.assign(10, 0);
    chunk().point_cloud().selected[3] = 1;
    tools.update_enabled();
    EXPECT_TRUE(crop->isEnabled());
}

TEST_F(Gui, TaskEntryRunsThroughTheHooks) {
    give_line_cloud(100);
    chunk().point_cloud().selected.assign(100, 0);
    for (std::size_t i = 0; i < 25; ++i) {
        chunk().point_cloud().selected[i] = 1;
    }
    CloudModelTools& tools = window().cloud_model_tools();
    QString seen_info;
    std::vector<std::string> submitted;
    tools.set_params_handler(
        [&](const std::string& task, const QString& info, bool) -> std::optional<Params> {
            seen_info = info;
            return make_params(builtin_registry().require(task));
        });
    tools.set_submit_handler([&](const std::string& task, Params, std::int32_t id) {
        submitted.push_back(task);
        EXPECT_EQ(id, chunk_id_);
    });
    ASSERT_TRUE(tools.run("FilterPointCloud"));
    ASSERT_EQ(submitted.size(), 1U);
    EXPECT_EQ(submitted[0], "FilterPointCloud");
    EXPECT_EQ(seen_info.toStdString(), selection_count_line(100, 25));
}

TEST(GuiPure, ClassPaletteDistinct) {
    ASSERT_EQ(kClassPalette.size(), kPointClassCount);
    ASSERT_EQ(kPointClassCount, 18U);
    for (std::size_t a = 0; a < kClassPalette.size(); ++a) {
        for (std::size_t b = a + 1; b < kClassPalette.size(); ++b) {
            EXPECT_GT(palette_delta_e(kClassPalette[a], kClassPalette[b]), kMinPaletteDeltaE)
                << a << " vs " << b;
        }
    }
    // A stray class byte draws as Unclassified instead of reading past the table.
    EXPECT_EQ(class_colour(200), class_colour(class_index(PointClass::Unclassified)));
}

TEST(GuiPure, DisplayColoursPerMode) {
    PointCloud cloud;
    cloud.points = {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(0, 0, 1), Eigen::Vector3d(0, 0, 2),
                    Eigen::Vector3d(0, 0, 3)};
    cloud.colours = {255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30};
    cloud.classes = {2, 5, 7, 1};
    cloud.confidence = {0.0F, 1.0F, 2.0F, 4.0F};
    cloud.normals.assign(4, Eigen::Vector3f(0.0F, 0.0F, 1.0F));
    cloud.selected = {0, 1, 0, 0};
    const CloudColourScale scale = colour_scale_for(cloud);
    CloudDisplayColours colours;
    colours.theme = Eigen::Vector3f(0.5F, 0.5F, 0.5F);
    colours.selection = Eigen::Vector3f(0.0F, 1.0F, 1.0F);

    const auto at = [&](std::size_t i, PointCloudRenderMode mode) {
        return point_display_colour(cloud, i, mode, scale, colours);
    };
    EXPECT_EQ(at(0, PointCloudRenderMode::Solid), colours.theme);
    EXPECT_EQ(at(0, PointCloudRenderMode::Colors), Eigen::Vector3f(1.0F, 0.0F, 0.0F));
    EXPECT_EQ(at(1, PointCloudRenderMode::Classes), class_colour(5));
    EXPECT_EQ(at(0, PointCloudRenderMode::Elevation), ramp_colour(0.0F));
    EXPECT_EQ(at(3, PointCloudRenderMode::Elevation), ramp_colour(1.0F));
    EXPECT_EQ(at(3, PointCloudRenderMode::Confidence), ramp_colour(1.0F));
    EXPECT_EQ(at(0, PointCloudRenderMode::Normal), Eigen::Vector3f(0.5F, 0.5F, 1.0F));
    EXPECT_EQ(at(1, PointCloudRenderMode::SelectionHighlight), colours.selection);
    EXPECT_EQ(at(2, PointCloudRenderMode::SelectionHighlight),
              Eigen::Vector3f(0.0F, 0.0F, 1.0F));

    // A mode whose attribute is missing falls back on the theme colour.
    PointCloud bare;
    bare.points = {Eigen::Vector3d::Zero()};
    for (const PointCloudRenderMode mode :
         {PointCloudRenderMode::Classes, PointCloudRenderMode::Confidence,
          PointCloudRenderMode::Normal, PointCloudRenderMode::Colors}) {
        EXPECT_EQ(point_display_colour(bare, 0, mode, colour_scale_for(bare), colours),
                  colours.theme);
    }
    for (const PointCloudRenderMode mode : all_render_modes()) {
        EXPECT_EQ(parse_render_mode(render_mode_name(mode)), mode);
    }
    EXPECT_EQ(all_render_modes().size(), 7U);
}

TEST_F(Gui, DisplayModeSwitches) {
    PointCloud& cloud = chunk().point_cloud();
    cloud.points = {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(0.1, 0, 1),
                    Eigen::Vector3d(0.2, 0, 2), Eigen::Vector3d(0.3, 0, 3)};
    cloud.colours = {255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30};
    cloud.classes = {2, 5, 7, 1};
    cloud.selected = {0, 1, 0, 0};
    ViewportWidget* viewport = window().viewport();
    ASSERT_NE(viewport, nullptr);
    viewport->refresh_scene();
    const SceneStyle style = scene_style_for(viewport->canvas_mode());

    // The default is the original behaviour: the stored colours.
    EXPECT_EQ(viewport->cloud_render_mode(), PointCloudRenderMode::Colors);
    ASSERT_EQ(viewport->scene().dense_points.size(), 4U);
    EXPECT_EQ(viewport->scene().dense_points[0].colour, Eigen::Vector3f(1.0F, 0.0F, 0.0F));

    viewport->set_cloud_render_mode(PointCloudRenderMode::Classes);
    EXPECT_EQ(viewport->scene().dense_points[1].colour, class_colour(5));
    EXPECT_EQ(viewport->scene().dense_points[2].colour, class_colour(7));

    viewport->set_cloud_render_mode(PointCloudRenderMode::Solid);
    for (const ScenePointVertex& vertex : viewport->scene().dense_points) {
        EXPECT_EQ(vertex.colour, style.point_cloud);
    }

    viewport->set_cloud_render_mode(PointCloudRenderMode::Elevation);
    EXPECT_EQ(viewport->scene().dense_points[0].colour, ramp_colour(0.0F));
    EXPECT_EQ(viewport->scene().dense_points[3].colour, ramp_colour(1.0F));

    viewport->set_cloud_render_mode(PointCloudRenderMode::SelectionHighlight);
    EXPECT_EQ(viewport->scene().dense_points[1].colour, style.selection);
    EXPECT_EQ(viewport->scene().dense_points[0].colour, Eigen::Vector3f(1.0F, 0.0F, 0.0F));

    // The menu drives the same switch.
    ASSERT_TRUE(trigger(QStringLiteral("action.pointcloud.display.Classes")));
    EXPECT_EQ(viewport->cloud_render_mode(), PointCloudRenderMode::Classes);
    ASSERT_TRUE(trigger(QStringLiteral("action.pointcloud.display.Colors")));
    EXPECT_EQ(viewport->cloud_render_mode(), PointCloudRenderMode::Colors);
}

TEST_F(Gui, BrushStrokeIsOneUndo) {
    give_line_cloud(100);
    ViewportWidget* viewport = window().viewport();
    ASSERT_NE(viewport, nullptr);
    viewport->set_cloud_tool(CloudTool::Brush);
    viewport->set_brush_class(static_cast<std::uint8_t>(PointClass::HighVegetation));
    const std::size_t before = app().undo_stack().size();

    // Synthetic pick hits, injected through the tool's interface.
    ASSERT_TRUE(viewport->begin_brush_stroke(false, false));
    EXPECT_GT(viewport->brush_dab(Eigen::Vector3d(1.0, 0.0, 0.0), 0.25), 0U);
    EXPECT_GT(viewport->brush_dab(Eigen::Vector3d(2.0, 0.0, 0.0), 0.25), 0U);
    EXPECT_EQ(app().undo_stack().size(), before);  // nothing is pushed while painting
    ASSERT_TRUE(viewport->end_brush_stroke());
    EXPECT_EQ(app().undo_stack().size(), before + 1);  // one entry for the whole stroke

    const std::vector<std::uint8_t>& classes = chunk().point_cloud().classes;
    ASSERT_EQ(classes.size(), 100U);
    EXPECT_EQ(count_value(classes, class_index(PointClass::HighVegetation)), 10U);
    EXPECT_EQ(count_value(classes, class_index(PointClass::Unclassified)), 90U);

    // Shift erases to Unclassified, again as one entry.
    ASSERT_TRUE(viewport->begin_brush_stroke(true, false));
    EXPECT_GT(viewport->brush_dab(Eigen::Vector3d(1.0, 0.0, 0.0), 0.25), 0U);
    ASSERT_TRUE(viewport->end_brush_stroke());
    EXPECT_EQ(app().undo_stack().size(), before + 2);
    EXPECT_EQ(count_value(chunk().point_cloud().classes,
                          class_index(PointClass::HighVegetation)),
              5U);

    // A stroke that changes nothing pushes nothing.
    ASSERT_TRUE(viewport->begin_brush_stroke(false, false));
    EXPECT_EQ(viewport->brush_dab(Eigen::Vector3d(500.0, 0.0, 0.0), 0.25), 0U);
    EXPECT_FALSE(viewport->end_brush_stroke());
    EXPECT_EQ(app().undo_stack().size(), before + 2);

    app().undo();
    EXPECT_EQ(count_value(chunk().point_cloud().classes,
                          class_index(PointClass::HighVegetation)),
              10U);
    app().undo();
    EXPECT_TRUE(chunk().point_cloud().classes.empty());
}

TEST(GuiPure, BrushRadiusProjectsToTheWorld) {
    CameraController camera;
    camera.set_scene_bounds(Eigen::Vector3d(-1, -1, -1), Eigen::Vector3d(1, 1, 1));
    camera.fit(1.0);
    const int size = 400;
    const Eigen::Matrix4d view_projection = camera.view_projection(1.0);
    const double pixels = 24.0;
    const double radius = world_radius_at(view_projection, size, size, camera.pivot(), pixels);
    const double expected = pixels * 2.0 * camera.distance() *
                            std::tan(CameraController::kFieldOfViewY / 2.0) /
                            static_cast<double>(size);
    EXPECT_NEAR(radius, expected, expected * 0.01);

    // Constant size keeps the first dab's radius, however the depth changes afterwards.
    PointCloud cloud;
    cloud.points = {Eigen::Vector3d::Zero()};
    ClassBrush brush;
    BrushOptions options;
    options.constant_size = true;
    options.radius_px = pixels;
    brush.begin(cloud, options);
    const double first =
        brush.radius_for(view_projection, size, size, camera.pivot());
    const double later = brush.radius_for(view_projection, size, size,
                                          camera.pivot() + camera.forward() * 3.0);
    EXPECT_DOUBLE_EQ(first, later);
    brush.cancel();
    options.constant_size = false;
    brush.begin(cloud, options);
    static_cast<void>(brush.radius_for(view_projection, size, size, camera.pivot()));
    EXPECT_GT(brush.radius_for(view_projection, size, size,
                               camera.pivot() + camera.forward() * 3.0),
              first);
}

TEST(GuiPure, ScreenSelectionAndPick) {
    CameraController camera;
    camera.set_scene_bounds(Eigen::Vector3d(-1, -1, -1), Eigen::Vector3d(1, 1, 1));
    camera.fit(1.0);
    const Eigen::Matrix4d view_projection = camera.view_projection(1.0);
    const int size = 400;
    // Two points either side of the pivot along the camera's right axis.
    const std::vector<Eigen::Vector3d> points = {camera.pivot() - camera.right() * 0.3,
                                                 camera.pivot() + camera.right() * 0.3};
    const std::vector<std::uint8_t> left_half = select_in_screen_polygon(
        points, view_projection, size, size, rect_polygon({0.0, 0.0}, {200.0, 400.0}));
    EXPECT_EQ(left_half, (std::vector<std::uint8_t>{1, 0}));
    const std::vector<std::uint8_t> everything = select_in_screen_polygon(
        points, view_projection, size, size, rect_polygon({400.0, 400.0}, {0.0, 0.0}));
    EXPECT_EQ(everything, (std::vector<std::uint8_t>{1, 1}));
    // A lasso is any polygon; fewer than three vertices select nothing.
    EXPECT_EQ(count_value(select_in_screen_polygon(points, view_projection, size, size,
                                                   {{0.0, 0.0}, {400.0, 400.0}}),
                          1),
              0U);

    PickedPoint picked;
    const std::optional<Eigen::Vector3d> ndc = camera.project(points[0], 1.0);
    ASSERT_TRUE(ndc.has_value());
    const Eigen::Vector2d pixel((ndc->x() + 1.0) * 0.5 * size, (1.0 - ndc->y()) * 0.5 * size);
    EXPECT_TRUE(pick_nearest_to_pixel(points, view_projection, size, size, pixel, 1.0, &picked));
    EXPECT_EQ(picked.index, 0U);
    EXPECT_FALSE(pick_nearest_to_pixel(points, view_projection, size, size, Eigen::Vector2d(5.0, 5.0),
                                       2.0, &picked));
}

TEST_F(Gui, RectangleSelectionIsOneUndo) {
    give_line_cloud(100);
    ViewportWidget* viewport = window().viewport();
    ASSERT_NE(viewport, nullptr);
    viewport->resize(640, 480);
    viewport->refresh_scene();
    viewport->fit_scene();
    viewport->set_cloud_tool(CloudTool::Rectangle);
    const std::size_t before = app().undo_stack().size();
    ASSERT_TRUE(viewport->begin_selection_gesture({0.0, 0.0}));
    viewport->update_selection_gesture({640.0, 480.0});
    EXPECT_TRUE(viewport->selection_gesture_active());
    ASSERT_TRUE(viewport->end_selection_gesture(cloud::SelectCombine::Replace));
    EXPECT_FALSE(viewport->selection_gesture_active());
    EXPECT_EQ(app().undo_stack().size(), before + 1);
    EXPECT_EQ(cloud::count_selected(chunk().point_cloud()), 100U);
    app().undo();
    EXPECT_EQ(cloud::count_selected(chunk().point_cloud()), 0U);
}

TEST(GuiPure, SelectionCountLabel) {
    EXPECT_EQ(selection_count_line(4218932, 523148),
              "4 218 932 points \xC2\xB7 12.4% selected");
    EXPECT_EQ(selection_count_line(100, 0), "100 points \xC2\xB7 0.0% selected");
    EXPECT_EQ(selection_count_line(1000, 1000), "1 000 points \xC2\xB7 100.0% selected");
    EXPECT_EQ(selection_count_line(0, 0), "No points");
}

TEST_F(Gui, CropRemoveAndInvertAreUndoable) {
    give_line_cloud(10);
    chunk().point_cloud().selected.assign(10, 0);
    chunk().point_cloud().selected[2] = 1;
    chunk().point_cloud().selected[3] = 1;
    CloudModelTools& tools = window().cloud_model_tools();
    const std::size_t before = app().undo_stack().size();

    ASSERT_TRUE(tools.invert_point_selection());
    EXPECT_EQ(cloud::count_selected(chunk().point_cloud()), 8U);
    ASSERT_TRUE(tools.remove_selected_points());
    EXPECT_EQ(chunk().point_cloud().points.size(), 2U);
    EXPECT_EQ(app().undo_stack().size(), before + 2);
    app().undo();
    EXPECT_EQ(chunk().point_cloud().points.size(), 10U);
    app().undo();
    EXPECT_EQ(cloud::count_selected(chunk().point_cloud()), 2U);
    ASSERT_TRUE(tools.crop_selected_points());
    EXPECT_EQ(chunk().point_cloud().points.size(), 2U);
    EXPECT_TRUE(errors_.isEmpty()) << errors_.join(QLatin1Char('\n')).toStdString();
}
