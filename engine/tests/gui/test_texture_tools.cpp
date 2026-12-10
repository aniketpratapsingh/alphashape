// GuiTextureTools.*: the texture view mode, the UV overlay, the Assign Images dialog and the
// BuildTexture / BuildUV parameter dialogs generated from the task schema.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <QAction>
#include <QColor>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QImage>
#include <QListWidget>
#include <QSettings>
#include <QSpinBox>
#include <QStandardItemModel>

#include <Eigen/Core>

#include "apps/gui/assign_image_dialog.hpp"
#include "apps/gui/model_tools.hpp"
#include "apps/gui/task_dialog.hpp"
#include "apps/gui/viewer/texture_tools.hpp"
#include "apps/gui/viewer/uv_view.hpp"
#include "apps/gui/viewer/viewport_widget.hpp"
#include "common/algorithm/texture/transfer.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "harness.hpp"

using namespace alphashape;
using namespace alphashape::gui;
using alphashape::gui::testing::GuiTest;
using EditorKind = TaskDialog::EditorKind;

namespace {

Image solid(int w, int h, int channels, std::uint8_t a, std::uint8_t b, std::uint8_t c) {
    Image image(w, h, channels);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            image.at(x, y, 0) = a;
            if (channels >= 3) {
                image.at(x, y, 1) = b;
                image.at(x, y, 2) = c;
            }
        }
    }
    return image;
}

/// Pixels of `image` that differ from `background`.
std::size_t count_not(const QImage& image, const QColor& background) {
    std::size_t count = 0;
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            if (QColor::fromRgba(image.pixel(x, y)) != background) {
                ++count;
            }
        }
    }
    return count;
}

class GuiTextureTools : public GuiTest {
protected:
    void SetUp() override {
        GuiTest::SetUp();
        Chunk& added = app().document().workspace().add_chunk("Chunk 1");
        chunk_id_ = added.id();
        app().document().set_active_chunk_id(chunk_id_);
        Chunk& c = chunk();
        Mesh& mesh = c.model();
        mesh.vertices = {Eigen::Vector3d(-1, -1, 0), Eigen::Vector3d(1, -1, 0),
                         Eigen::Vector3d(1, 1, 0), Eigen::Vector3d(-1, 1, 0)};
        mesh.faces = {Eigen::Vector3i(0, 1, 2), Eigen::Vector3i(0, 2, 3)};
        // Two disjoint charts: face 0 in the left half of the page, face 1 in the right half.
        mesh.uvs = {Eigen::Vector2f(0.05F, 0.05F), Eigen::Vector2f(0.45F, 0.05F),
                    Eigen::Vector2f(0.45F, 0.95F), Eigen::Vector2f(0.55F, 0.05F),
                    Eigen::Vector2f(0.95F, 0.05F), Eigen::Vector2f(0.95F, 0.95F)};
        mesh.uv_faces = {Eigen::Vector3i(0, 1, 2), Eigen::Vector3i(3, 4, 5)};
        c.model_textures().push_back(solid(4, 4, 3, 200, 10, 20));
        TextureMap normal;
        normal.kind = "normal";
        normal.pages.push_back(solid(4, 4, 3, 128, 129, 255));
        TextureMap occlusion;
        occlusion.kind = "occlusion";
        occlusion.pages.push_back(solid(4, 4, 1, 77, 0, 0));
        TextureMap displacement;
        displacement.kind = "displacement";
        displacement.pages.push_back(solid(4, 4, 1, 222, 0, 0));
        c.model_texture_maps() = {normal, occlusion, displacement};
        for (int i = 0; i < 3; ++i) {
            Camera camera;
            camera.id = i;
            camera.label = "IMG_" + std::to_string(i);
            camera.enabled = i != 2;
            Transform pose = Transform::Identity();
            pose(0, 3) = 1.0 + i;
            camera.pose = pose;
            c.cameras().push_back(camera);
        }
        window().viewport()->refresh_scene();
    }

    Chunk& chunk() {
        for (const std::shared_ptr<Chunk>& candidate : app().document().workspace().chunks()) {
            if (candidate != nullptr && candidate->id() == chunk_id_) {
                return *candidate;
            }
        }
        throw std::runtime_error("the test chunk is gone");
    }

    std::int32_t chunk_id_ = -1;
};

std::uint8_t first_red(const Scene& scene) { return scene.texture.rgba.at(0); }

}  // namespace

TEST_F(GuiTextureTools, TextureViewModeSwitches) {
    ViewportWidget* viewport = window().viewport();
    const TextureFacts& facts = viewport->texture_facts();
    EXPECT_TRUE(facts.has_uv);
    for (TextureViewMode mode : kTextureViewModes) {
        EXPECT_TRUE(facts.is_available(mode));
    }
    ASSERT_TRUE(viewport->scene().has_texture());
    EXPECT_EQ(viewport->texture_view_mode(), TextureViewMode::Diffuse);
    EXPECT_EQ(first_red(viewport->scene()), 200U);

    // The selected map is composited into the displayed page: one or three channels both read
    // as grey / colour in the RGBA page.
    ASSERT_TRUE(viewport->set_texture_view_mode(TextureViewMode::Normal));
    EXPECT_EQ(viewport->scene().texture_view, TextureViewMode::Normal);
    EXPECT_EQ(first_red(viewport->scene()), 128U);
    EXPECT_EQ(viewport->scene().texture.rgba[2], 255U);
    ASSERT_TRUE(viewport->set_texture_view_mode(TextureViewMode::Occlusion));
    EXPECT_EQ(first_red(viewport->scene()), 77U);
    EXPECT_EQ(viewport->scene().texture.rgba[2], 77U);
    ASSERT_TRUE(viewport->set_texture_view_mode(TextureViewMode::Displacement));
    EXPECT_EQ(first_red(viewport->scene()), 222U);
    ASSERT_TRUE(viewport->set_texture_view_mode(TextureViewMode::Diffuse));
    EXPECT_EQ(first_red(viewport->scene()), 200U);

    // The combo drives the same path.
    auto* combo = viewport->findChild<QComboBox*>(QStringLiteral("viewport.texture_mode"));
    ASSERT_NE(combo, nullptr);
    EXPECT_EQ(combo->count(), 4);
    EXPECT_FALSE(combo->parentWidget()->isHidden());
    combo->setCurrentIndex(static_cast<int>(TextureViewMode::Normal));
    EXPECT_EQ(viewport->texture_view_mode(), TextureViewMode::Normal);
    EXPECT_EQ(first_red(viewport->scene()), 128U);

    // A model without the maps: the entries are disabled, the mode falls back to diffuse.
    chunk().model_texture_maps().clear();
    viewport->refresh_scene();
    EXPECT_EQ(viewport->texture_view_mode(), TextureViewMode::Diffuse);
    EXPECT_EQ(combo->currentIndex(), 0);
    EXPECT_FALSE(viewport->set_texture_view_mode(TextureViewMode::Occlusion));
    auto* model = qobject_cast<QStandardItemModel*>(combo->model());
    ASSERT_NE(model, nullptr);
    EXPECT_TRUE(model->item(0)->isEnabled());
    EXPECT_FALSE(model->item(1)->isEnabled());
    EXPECT_FALSE(model->item(2)->isEnabled());
    EXPECT_FALSE(model->item(3)->isEnabled());
}

TEST_F(GuiTextureTools, UvOverlayDrawsCharts) {
    const UvLayout layout = extract_uv_layout(chunk().model(), 4);
    EXPECT_EQ(layout.triangles.size(), 2U);
    EXPECT_EQ(layout.boundary.size(), 6U);  // two charts of three edges
    EXPECT_EQ(layout.page_count, 1);
    ASSERT_EQ(layout.stats.pages.size(), 1U);
    EXPECT_NEAR(layout.stats.pages[0].fill_ratio, 0.36, 1e-4);
    EXPECT_FALSE(layout.stats.pages[0].has_overlap);

    constexpr int kSide = 200;
    UvOverlayOptions options;
    const QColor background = options.background;
    UvPaintStats stats;
    const QImage drawn = render_uv_page(layout, 0, kSide, options, &stats);
    EXPECT_EQ(stats.triangles_filled, 2U);
    EXPECT_EQ(stats.edges_drawn, 6U);
    const QImage empty = render_uv_page(UvLayout{}, 0, kSide, options);

    // Counts, not hashes: the charts cover about 36% of the page; an empty page is only the frame.
    const std::size_t area = static_cast<std::size_t>(kSide) * kSide;
    const std::size_t chart_pixels = count_not(drawn, background);
    EXPECT_GT(chart_pixels, area * 25U / 100U);
    EXPECT_LT(chart_pixels, area * 50U / 100U);
    EXPECT_LT(count_not(empty, background), static_cast<std::size_t>(kSide) * 5U);

    // The gap between the two charts (u in 0.46..0.54) stays background; each half has ink.
    std::size_t gap = 0;
    std::size_t left = 0;
    std::size_t right = 0;
    for (int y = 4; y < kSide - 4; ++y) {
        for (int x = 4; x < kSide - 4; ++x) {
            const bool ink = QColor::fromRgba(drawn.pixel(x, y)) != background;
            if (x > 0.47 * kSide && x < 0.53 * kSide && ink) {
                ++gap;
            } else if (x < 0.47 * kSide && ink) {
                ++left;
            } else if (x > 0.53 * kSide && ink) {
                ++right;
            }
        }
    }
    EXPECT_EQ(gap, 0U);
    EXPECT_GT(left, 1000U);
    EXPECT_GT(right, 1000U);

    // Flat fill covers the same area as the heat map (within a few percent).
    options.heat_map = false;
    const std::size_t flat = count_not(render_uv_page(layout, 0, kSide, options), background);
    EXPECT_NEAR(static_cast<double>(flat), static_cast<double>(chart_pixels),
                0.05 * static_cast<double>(chart_pixels));

    // The viewport shows the same chart, with the readout, and the View action drives it.
    ViewportWidget* viewport = window().viewport();
    auto* view = viewport->findChild<UvView*>(QStringLiteral("viewport.uv_view"));
    ASSERT_NE(view, nullptr);
    EXPECT_TRUE(view->isHidden());
    ASSERT_TRUE(trigger(QStringLiteral("action.view.uv_overlay")));
    EXPECT_TRUE(viewport->uv_overlay());
    EXPECT_FALSE(view->isHidden());
    ASSERT_NE(viewport->uv_layout(), nullptr);
    EXPECT_NE(view->readout().indexOf(QStringLiteral("fill")), -1);
    EXPECT_GT(count_not(view->render_chart(kSide), QColor(20, 26, 30)), area * 25U / 100U);
    ASSERT_TRUE(viewport->set_uv_overlay(false));
    EXPECT_TRUE(view->isHidden());
}

TEST_F(GuiTextureTools, AssignImageDialogListsCameras) {
    AssignImageDialog dialog(app(), chunk_id_, {1, 1, 1, 0});
    EXPECT_EQ(dialog.camera_list()->count(), 3);
    EXPECT_EQ(dialog.listed_cameras(), (std::vector<std::int32_t>{0, 1, 2}));
    EXPECT_EQ(dialog.assignable_cameras(), (std::vector<std::int32_t>{0, 1}));
    EXPECT_FALSE(dialog.select_camera(2)) << "a disabled camera cannot be chosen";
    ASSERT_TRUE(dialog.select_camera(1));
    EXPECT_EQ(dialog.selected_camera().value_or(-1), 1);

    EXPECT_FALSE(dialog.assign(0, 5, 1)) << "outside the model's two faces";
    EXPECT_FALSE(dialog.assign(1, 1, 2)) << "disabled camera";
    // Only face 0 has all three vertices inside the viewport selection.
    EXPECT_EQ(dialog.assign_viewport_selection(), 1);
    ASSERT_EQ(dialog.pending().size(), 1U);
    EXPECT_EQ(dialog.pending()[0], (AssignedRange{0, 0, 1}));
    EXPECT_TRUE(dialog.assign(0, 1, 0));
    EXPECT_EQ(dialog.assignment_list()->count(), 2);
    EXPECT_TRUE(dialog.remove_pending(1));

    dialog.accept();
    EXPECT_TRUE(dialog.changed());
    const Chunk& after = chunk();
    const std::string* value = after.meta().find("AssignImage/0");
    ASSERT_NE(value, nullptr);
    EXPECT_EQ(*value, "1");
    // The engine reads exactly what the dialog wrote.
    std::vector<std::pair<std::int32_t, std::string>> cameras;
    for (const Camera& camera : after.cameras()) {
        cameras.emplace_back(camera.id, camera.label);
    }
    const auto parsed = texturing::parse_assigned_images(after.meta(), after.model().faces.size(), cameras);
    ASSERT_EQ(parsed.size(), 1U);
    EXPECT_EQ(parsed[0].camera_id, 1);

    // One undo entry restores the meta; redo brings it back.
    app().undo();
    EXPECT_EQ(chunk().meta().find("AssignImage/0"), nullptr);
    app().redo();
    EXPECT_NE(chunk().meta().find("AssignImage/0"), nullptr);

    // A second dialog starts from what the chunk records.
    AssignImageDialog again(app(), chunk_id_, {});
    ASSERT_EQ(again.pending().size(), 1U);
    EXPECT_EQ(again.pending()[0], (AssignedRange{0, 0, 1}));

    // The Model menu entry reaches the dialog through the hook.
    std::int32_t seen = -1;
    window().cloud_model_tools().set_assign_images_handler(
        [&seen](std::int32_t id, std::vector<std::uint8_t>) {
            seen = id;
            return false;
        });
    window().cloud_model_tools().update_enabled();
    ASSERT_TRUE(trigger(QStringLiteral("action.model.assign_images")));
    EXPECT_EQ(seen, chunk_id_);
}

TEST_F(GuiTextureTools, TaskDialogsFromSchema) {
    const TaskRegistry& registry = builtin_registry();
    const std::vector<std::string> texture_params = {
        "blending_mode", "texture_size", "fill_holes", "ghosting_filter", "remove_ghosts",
        "ghost_threshold", "out_of_focus_filter", "color_correction", "anti_aliasing", "sharpening",
        "dilation_px", "photoconsistency", "zncc_window", "texture_type", "use_occlusion_texture",
        "occlusion_rays", "occlusion_radius", "min_zncc", "transfer_texture", "source_model",
        "transfer_uv", "use_assigned_images"};
    for (const char* task : {"BuildTexture", "BuildUV"}) {
        SCOPED_TRACE(task);
        const TaskEntry& entry = registry.require(task);
        QSettings store(scratch(QString::fromUtf8(task) + QStringLiteral(".ini")),
                        QSettings::IniFormat);
        TaskDialog dialog(task, registry, store);
        if (std::string(task) == "BuildTexture") {
            for (const std::string& name : texture_params) {
                EXPECT_NE(dialog.editor(name), nullptr) << name;
            }
        } else {
            for (const char* name : {"mapping_mode", "camera_label", "page_count", "texture_size"}) {
                EXPECT_NE(dialog.editor(name), nullptr) << name;
            }
        }
        std::map<std::string, ParamValue> expected;
        for (const ParamSpec& spec : entry.schema.specs()) {
            SCOPED_TRACE(spec.name);
            QWidget* editor = dialog.editor(spec.name);
            ASSERT_NE(editor, nullptr);
            ParamValue value = spec.default_value;
            // A required parameter (no default) has no value to perturb; give it
            // a type-appropriate one so the dialog can validate and round-trip.
            if (std::holds_alternative<std::monostate>(spec.default_value)) {
                switch (spec.type) {
                    case ParamType::Bool: value = true; break;
                    case ParamType::Int: value = std::int64_t{1}; break;
                    case ParamType::Float: value = 1.0; break;
                    case ParamType::String: value = std::string("x"); break;
                    case ParamType::StringList:
                        value = std::vector<std::string>{"x"};
                        break;
                }
                dialog.set_value(spec.name, value);
                expected[spec.name] = value;
                continue;
            }
            switch (spec.type) {
                case ParamType::Bool:
                    EXPECT_EQ(dialog.kind(spec.name), EditorKind::CheckBox);
                    value = !std::get<bool>(spec.default_value);
                    break;
                case ParamType::Int: {
                    EXPECT_EQ(dialog.kind(spec.name), EditorKind::SpinBox);
                    std::int64_t v = std::get<std::int64_t>(spec.default_value);
                    const std::int64_t hi = std::holds_alternative<std::int64_t>(spec.maximum)
                                                ? std::get<std::int64_t>(spec.maximum)
                                                : v + 1;
                    const std::int64_t lo = std::holds_alternative<std::int64_t>(spec.minimum)
                                                ? std::get<std::int64_t>(spec.minimum)
                                                : v - 1;
                    if (spec.power_of_two) {
                        value = v;  // not every integer is legal; the default is enough
                    } else {
                        value = v < hi ? v + 1 : std::max(lo, v - 1);
                    }
                    break;
                }
                case ParamType::Float: {
                    EXPECT_EQ(dialog.kind(spec.name), EditorKind::DoubleSpinBox);
                    const double v = std::get<double>(spec.default_value);
                    const double hi = std::holds_alternative<double>(spec.maximum)
                                          ? std::get<double>(spec.maximum)
                                          : v + 1.0;
                    value = v + 0.25 <= hi ? v + 0.25 : v - 0.25 < hi ? hi : v;
                    break;
                }
                case ParamType::String:
                    if (!spec.choices.empty()) {
                        EXPECT_EQ(dialog.kind(spec.name), EditorKind::ComboBox);
                        auto* combo = qobject_cast<QComboBox*>(editor);
                        ASSERT_NE(combo, nullptr);
                        QStringList items;
                        for (int i = 0; i < combo->count(); ++i) {
                            items << combo->itemText(i);
                        }
                        QStringList wanted;
                        for (const std::string& choice : spec.choices) {
                            wanted << QString::fromStdString(choice);
                        }
                        EXPECT_EQ(items, wanted);
                        const std::string& def = std::get<std::string>(spec.default_value);
                        value = spec.choices.back() != def ? spec.choices.back() : spec.choices.front();
                    }
                    break;
                case ParamType::StringList:
                    break;
            }
            dialog.set_value(spec.name, value);
            expected[spec.name] = value;
        }
        ASSERT_TRUE(dialog.validate());
        const Params result = dialog.params();
        for (const ParamSpec& spec : entry.schema.specs()) {
            EXPECT_EQ(format_param_value(result.get(spec.name)),
                      format_param_value(expected.at(spec.name)))
                << spec.name;
        }
    }
}
