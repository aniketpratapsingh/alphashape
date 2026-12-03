// MaskTools.*: the Photo view's mask tools (WP-15.15). A real PNG is written into the test's
// scratch directory and linked to a camera, so the tools decode it through the engine's image IO
// exactly as the application does. Every gesture must land as ONE undo entry and the committed
// bytes are the full-resolution mask, so the assertions read the document's mask bytes.
//
// The rectangle test drives the tool with real mouse events (with the Shift / Alt modifiers) on
// the view's viewport; the others call the same entry points the mouse handlers call.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <QLabel>
#include <QPointF>
#include <QPushButton>
#include <QString>
#include <QStringList>
#include <QTest>

#include "apps/gui/app.hpp"
#include "apps/gui/generate_masks_dialog.hpp"
#include "apps/gui/mask_tools.hpp"
#include "apps/gui/photo_view.hpp"
#include "common/core/chunk.hpp"
#include "common/tasks/params.hpp"
#include "common/tasks/registry.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/core/mask.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "model/camera/calibration.hpp"
#include "harness.hpp"

using namespace alphashape;
using namespace alphashape::gui;
using alphashape::gui::testing::GuiTest;
using alphashape::gui::testing::pump;

namespace {

constexpr int kSize = 64;

std::size_t at(int x, int y) {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(kSize) +
           static_cast<std::size_t>(x);
}

class MaskTools : public GuiTest {
protected:
    using Colour = std::array<std::uint8_t, 3>;

    /// A chunk with one aligned camera whose 64 x 64 frame is a PNG painted by `colour(x, y)`.
    Chunk& build_chunk(const std::function<Colour(int, int)>& colour) {
        const QString path = scratch(QStringLiteral("mask_frame.png"));
        Image image(kSize, kSize, 3);
        for (int y = 0; y < kSize; ++y) {
            for (int x = 0; x < kSize; ++x) {
                const Colour c = colour(x, y);
                image.at(x, y, 0) = c[0];
                image.at(x, y, 1) = c[1];
                image.at(x, y, 2) = c[2];
            }
        }
        write_png(path.toStdString(), image);

        Document& document = app().document();
        Chunk& chunk = document.workspace().add_chunk("Masks");
        Sensor sensor;
        sensor.width = kSize;
        sensor.height = kSize;
        sensor.calibration = Calibration::initial(CameraType::Frame, kSize, kSize, 50.0);
        chunk.sensors().push_back(sensor);

        Camera camera;
        camera.id = 0;
        camera.sensor_id = 0;
        camera.label = "cam0";
        camera.enabled = true;
        chunk.cameras().push_back(camera);

        auto frame = std::make_shared<Frame>(path.toStdString(), kSize, kSize);
        frame->set_id(0);
        frame->set_camera_id(0);
        chunk.frames().push_back(frame);
        document.set_active_chunk_id(chunk.id());
        return chunk;
    }

    static Colour grey(int, int) { return Colour{128, 128, 128}; }

    std::unique_ptr<PhotoView> make_view() {
        auto view = std::make_unique<PhotoView>(app());
        view->set_error_handler(
            [this](const QString&, const QString& message) { errors_ << message; });
        return view;
    }

    const Mask* mask() { return app().document().active_chunk()->find_mask(0); }

    QStringList errors_;
};

TEST_F(MaskTools, PaintStrokeIsOneCommand) {
    build_chunk(grey);
    const std::unique_ptr<PhotoView> view = make_view();
    ASSERT_TRUE(view->set_camera(0));
    ASSERT_EQ(mask(), nullptr);
    view->set_brush(4.0, 1.0);

    const std::size_t before = app().undo_stack().size();
    // An L-shaped stroke through three points: many dabs, one undo entry.
    ASSERT_TRUE(view->mask_stroke({QPointF(10.0, 10.0), QPointF(40.0, 10.0), QPointF(40.0, 40.0)},
                                  MaskEditMode::Add));
    EXPECT_EQ(app().undo_stack().size(), before + 1);

    ASSERT_NE(mask(), nullptr);
    EXPECT_EQ(mask()->width, kSize);
    EXPECT_EQ(mask()->height, kSize);
    // Masked (0) along the whole stroke, untouched (255) away from it.
    for (int x = 10; x <= 40; ++x) {
        EXPECT_EQ(mask()->data[at(x, 10)], 0) << "x " << x;
    }
    for (int y = 10; y <= 40; ++y) {
        EXPECT_EQ(mask()->data[at(40, y)], 0) << "y " << y;
    }
    EXPECT_EQ(mask()->data[at(20, 30)], 255);
    EXPECT_EQ(mask()->data[at(55, 55)], 255);
    EXPECT_EQ(mask()->kind, MaskKind::Drawn);

    // One undo removes the whole stroke, and with it the mask the stroke created.
    app().undo();
    EXPECT_EQ(mask(), nullptr);
    EXPECT_TRUE(errors_.isEmpty()) << errors_.join(", ").toStdString();
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

TEST_F(MaskTools, RectAddSubtract) {
    build_chunk(grey);
    const std::unique_ptr<PhotoView> view = make_view();
    view->resize(640, 640);
    view->show();
    pump(50);
    ASSERT_TRUE(view->set_camera(0));
    view->fit_image();
    pump(30);
    view->set_mask_tool(MaskTool::Rectangle);
    ASSERT_EQ(view->mask_tool(), MaskTool::Rectangle);

    const auto position = [&view](double x, double y) {
        return view->mapFromScene(QPointF(x + 0.5, y + 0.5));
    };
    const auto drag = [&](double x0, double y0, double x1, double y1, Qt::KeyboardModifier key) {
        QTest::mousePress(view->viewport(), Qt::LeftButton, key, position(x0, y0));
        QTest::mouseMove(view->viewport(), position(x1, y1));
        QTest::mouseRelease(view->viewport(), Qt::LeftButton, key, position(x1, y1));
    };

    // Shift adds: the 11 x 11 block between the two corner pixels (corners included) is masked.
    std::size_t entries = app().undo_stack().size();
    drag(10, 10, 20, 20, Qt::ShiftModifier);
    EXPECT_EQ(app().undo_stack().size(), entries + 1);
    ASSERT_NE(mask(), nullptr);
    std::vector<std::uint8_t> expected(static_cast<std::size_t>(kSize * kSize), 255);
    for (int y = 10; y <= 20; ++y) {
        for (int x = 10; x <= 20; ++x) {
            expected[at(x, y)] = 0;
        }
    }
    EXPECT_EQ(mask()->data, expected);

    // Alt subtracts: the 4 x 4 block in the middle becomes usable again.
    entries = app().undo_stack().size();
    drag(12, 12, 15, 15, Qt::AltModifier);
    EXPECT_EQ(app().undo_stack().size(), entries + 1);
    for (int y = 12; y <= 15; ++y) {
        for (int x = 12; x <= 15; ++x) {
            expected[at(x, y)] = 255;
        }
    }
    ASSERT_NE(mask(), nullptr);
    EXPECT_EQ(mask()->data, expected);
    EXPECT_NEAR(mask()->coverage, 1.0 - (121.0 - 16.0) / 4096.0, 1e-12);

    // Subtracting where nothing is masked changes nothing and records nothing.
    entries = app().undo_stack().size();
    EXPECT_FALSE(view->mask_rectangle(QPointF(40.5, 40.5), QPointF(50.5, 50.5),
                                      MaskEditMode::Subtract));
    EXPECT_EQ(app().undo_stack().size(), entries);
    EXPECT_TRUE(errors_.isEmpty()) << errors_.join(", ").toStdString();
}

TEST_F(MaskTools, WandContiguous) {
    // A grey ground with two identical red islands.
    const auto island = [](int x, int y) {
        const bool first = x >= 5 && x <= 15 && y >= 5 && y <= 15;
        const bool second = x >= 40 && x <= 50 && y >= 40 && y <= 50;
        return first || second ? Colour{220, 30, 30} : Colour{200, 200, 200};
    };
    build_chunk(island);
    const std::unique_ptr<PhotoView> view = make_view();
    ASSERT_TRUE(view->set_camera(0));

    view->set_wand(5.0, true);
    ASSERT_TRUE(view->mask_wand(QPointF(10.5, 10.5), MaskEditMode::Add));
    ASSERT_NE(mask(), nullptr);
    std::size_t masked = 0;
    for (int y = 0; y < kSize; ++y) {
        for (int x = 0; x < kSize; ++x) {
            const bool in_first = x >= 5 && x <= 15 && y >= 5 && y <= 15;
            EXPECT_EQ(mask()->data[at(x, y)], in_first ? 0 : 255) << x << "," << y;
            masked += mask()->data[at(x, y)] == 0 ? 1U : 0U;
        }
    }
    EXPECT_EQ(masked, 121U);

    // Not contiguous: the identical second island is selected too.
    app().undo();
    view->set_wand(5.0, false);
    ASSERT_TRUE(view->mask_wand(QPointF(10.5, 10.5), MaskEditMode::Add));
    masked = 0;
    for (const std::uint8_t byte : mask()->data) {
        masked += byte == 0 ? 1U : 0U;
    }
    EXPECT_EQ(masked, 242U);
    EXPECT_EQ(mask()->data[at(45, 45)], 0);

    // Tolerance 100 selects everything.
    view->set_wand(100.0, true);
    ASSERT_TRUE(view->mask_wand(QPointF(30.5, 30.5), MaskEditMode::Add));
    for (const std::uint8_t byte : mask()->data) {
        EXPECT_EQ(byte, 0);
    }
    EXPECT_TRUE(errors_.isEmpty()) << errors_.join(", ").toStdString();
}

TEST_F(MaskTools, ScissorsCloses) {
    // A vertical step edge between x = 31 and x = 32.
    const auto step = [](int x, int) {
        return x < 32 ? Colour{0, 0, 0} : Colour{255, 255, 255};
    };
    build_chunk(step);
    const std::unique_ptr<PhotoView> view = make_view();
    ASSERT_TRUE(view->set_camera(0));
    view->set_mask_tool(MaskTool::Scissors);

    ASSERT_TRUE(view->scissors_click(QPointF(32.0, 5.0)));
    ASSERT_TRUE(view->scissors_click(QPointF(32.0, 58.0)));
    // The wire between the first two clicks follows the step within 2 px.
    const std::vector<QPointF> wire = view->scissors_outline();
    ASSERT_GT(wire.size(), 10U);
    for (const QPointF& point : wire) {
        EXPECT_LE(std::abs(point.x() - 32.0), 2.0) << point.x() << "," << point.y();
    }
    EXPECT_EQ(wire.front(), QPointF(32.0, 5.0));
    EXPECT_EQ(wire.back(), QPointF(32.0, 58.0));

    // A live wire prefers an edge to flat ground, so a long flat side next to the step would
    // detour along it. The closed shape is therefore a small square far from the edge, where
    // every side is shorter than any detour.
    view->cancel_pending_shape();
    ASSERT_TRUE(view->scissors_click(QPointF(10.0, 10.0)));
    ASSERT_TRUE(view->scissors_click(QPointF(16.0, 10.0)));
    ASSERT_TRUE(view->scissors_click(QPointF(16.0, 16.0)));
    ASSERT_TRUE(view->scissors_click(QPointF(10.0, 16.0)));
    EXPECT_EQ(view->scissors_anchor_count(), 4);
    EXPECT_EQ(mask(), nullptr) << "nothing is committed before the chain is closed";

    const std::size_t before = app().undo_stack().size();
    ASSERT_TRUE(view->scissors_close(MaskEditMode::Add));
    EXPECT_EQ(app().undo_stack().size(), before + 1);
    EXPECT_EQ(view->scissors_anchor_count(), 0);
    ASSERT_NE(mask(), nullptr);
    // Inside the closed outline: masked. Outside it: untouched.
    EXPECT_EQ(mask()->data[at(13, 13)], 0);
    EXPECT_EQ(mask()->data[at(12, 12)], 0);
    EXPECT_EQ(mask()->data[at(20, 13)], 255);
    EXPECT_EQ(mask()->data[at(5, 13)], 255);
    EXPECT_EQ(mask()->data[at(13, 20)], 255);

    // Esc cancels a chain in progress; fewer than three clicks cannot be closed.
    ASSERT_TRUE(view->scissors_click(QPointF(40.0, 10.0)));
    ASSERT_TRUE(view->scissors_click(QPointF(50.0, 10.0)));
    EXPECT_FALSE(view->scissors_close(MaskEditMode::Add));
    view->cancel_pending_shape();
    EXPECT_EQ(view->scissors_anchor_count(), 0);
    EXPECT_TRUE(errors_.isEmpty()) << errors_.join(", ").toStdString();
}

TEST_F(MaskTools, UndoRestoresBytes) {
    Chunk& chunk = build_chunk(grey);
    // An imported mask with a masked column: the edits must give back exactly these bytes.
    Mask original;
    original.camera_id = 0;
    original.width = kSize;
    original.height = kSize;
    original.data.assign(static_cast<std::size_t>(kSize * kSize), 255);
    for (int y = 0; y < kSize; ++y) {
        original.data[at(3, y)] = 0;
    }
    original.kind = MaskKind::Imported;
    original.source = "file";
    chunk.set_mask(original);

    const std::unique_ptr<PhotoView> view = make_view();
    ASSERT_TRUE(view->set_camera(0));
    view->set_brush(6.0, 1.0);
    ASSERT_TRUE(view->mask_stroke({QPointF(20.0, 20.0), QPointF(40.0, 30.0)}, MaskEditMode::Add));
    const std::vector<std::uint8_t> after_first = mask()->data;
    ASSERT_TRUE(view->mask_rectangle(QPointF(0.5, 40.5), QPointF(30.5, 60.5), MaskEditMode::Add));
    const std::vector<std::uint8_t> after_second = mask()->data;
    EXPECT_NE(after_first, original.data);
    EXPECT_NE(after_second, after_first);
    EXPECT_EQ(mask()->kind, MaskKind::Drawn);

    app().undo();
    EXPECT_EQ(mask()->data, after_first);
    app().undo();
    ASSERT_NE(mask(), nullptr);
    EXPECT_EQ(mask()->data, original.data);
    EXPECT_EQ(mask()->kind, MaskKind::Imported);
    EXPECT_EQ(mask()->source, "file");

    app().redo();
    app().redo();
    EXPECT_EQ(mask()->data, after_second);
    EXPECT_TRUE(errors_.isEmpty()) << errors_.join(", ").toStdString();
}

TEST_F(MaskTools, InvertedMaskKeepsItsPolarity) {
    // With invert set a byte >= 128 means "masked": Add must write 255 there.
    Chunk& chunk = build_chunk(grey);
    Mask inverted;
    inverted.camera_id = 0;
    inverted.width = kSize;
    inverted.height = kSize;
    inverted.invert = true;
    inverted.data.assign(static_cast<std::size_t>(kSize * kSize), 0);
    chunk.set_mask(inverted);

    const std::unique_ptr<PhotoView> view = make_view();
    ASSERT_TRUE(view->set_camera(0));
    ASSERT_TRUE(view->mask_rectangle(QPointF(10.5, 10.5), QPointF(12.5, 12.5), MaskEditMode::Add));
    EXPECT_EQ(mask()->data[at(11, 11)], 255);
    EXPECT_FALSE(mask()->uses_pixel(11, 11));
    EXPECT_TRUE(mask()->uses_pixel(30, 30));
    EXPECT_TRUE(mask()->invert);
}

TEST_F(MaskTools, SoftBrushBlendsAtTheEdge) {
    MaskEditSession session(kSize, kSize,
                            std::vector<std::uint8_t>(static_cast<std::size_t>(kSize * kSize), 255),
                            false);
    session.stamp(MaskPoint{32.0, 32.0}, 10.0, 0.5, MaskEditMode::Add);
    EXPECT_EQ(session.working()[at(32, 32)], 0);  // full strength inside the hard core
    const std::uint8_t edge = session.working()[at(39, 31)];  // ~7.5 px out: about half way
    EXPECT_GT(edge, 100);
    EXPECT_LT(edge, 156);
    EXPECT_EQ(session.working()[at(45, 32)], 255);  // outside the radius
    EXPECT_TRUE(session.changed());
    const MaskRect rect = session.changed_rect();
    EXPECT_GE(rect.x, 21);
    EXPECT_LE(rect.x + rect.width, 44);
    session.discard();
    EXPECT_FALSE(session.changed());
}

TEST_F(MaskTools, BrushSizeKeysAndEscape) {
    build_chunk(grey);
    const std::unique_ptr<PhotoView> view = make_view();
    ASSERT_TRUE(view->set_camera(0));
    view->set_brush(20.0, 1.0);
    view->set_brush(1.0, 2.0);  // clamped to the documented range
    EXPECT_EQ(view->brush_radius(), static_cast<double>(PhotoView::kMinBrushRadius));
    EXPECT_EQ(view->brush_hardness(), 1.0);
    view->set_brush(500.0, 0.25);
    EXPECT_EQ(view->brush_radius(), static_cast<double>(PhotoView::kMaxBrushRadius));

    view->set_brush(20.0, 1.0);
    QTest::keyClick(view.get(), Qt::Key_BracketRight);
    EXPECT_GT(view->brush_radius(), 20.0);
    QTest::keyClick(view.get(), Qt::Key_BracketLeft);
    QTest::keyClick(view.get(), Qt::Key_BracketLeft);
    EXPECT_LT(view->brush_radius(), 20.0);

    view->set_mask_tool(MaskTool::Scissors);
    ASSERT_TRUE(view->scissors_click(QPointF(5.0, 5.0)));
    EXPECT_EQ(view->scissors_anchor_count(), 1);
    QTest::keyClick(view.get(), Qt::Key_Escape);
    EXPECT_EQ(view->scissors_anchor_count(), 0);
}

// The Generate Masks dialog explains the chosen mode and previews the generator on the first
// photos without touching the project.
TEST_F(MaskTools, GenerateDialogPreview) {
    // A dark subject on a light backdrop: "background" masks the backdrop.
    const auto subject = [](int x, int y) {
        const bool inside = x >= 16 && x < 48 && y >= 16 && y < 48;
        return inside ? Colour{30, 30, 30} : Colour{230, 230, 230};
    };
    build_chunk(subject);

    GenerateMasksDialog dialog(builtin_registry(), app().settings());
    EXPECT_FALSE(dialog.preview_button()->isEnabled()) << "no provider, no preview";
    dialog.set_preview_provider(
        [this](const Params& params) { return generate_mask_preview(app(), params); });
    EXPECT_TRUE(dialog.preview_button()->isEnabled());

    // The explanation follows the mode box.
    dialog.set_value("masking_mode", ParamValue(std::string("ai")));
    EXPECT_EQ(dialog.current_mode(), QStringLiteral("ai"));
    EXPECT_EQ(dialog.mode_help()->text(), GenerateMasksDialog::mode_description("ai"));
    EXPECT_NE(dialog.mode_help()->text().indexOf(QStringLiteral("U2-Net")), -1);
    for (const char* mode : {"alpha", "file", "background", "model", "ai", "defocus"}) {
        EXPECT_FALSE(GenerateMasksDialog::mode_description(QString::fromLatin1(mode)).isEmpty())
            << mode;
    }

    dialog.set_value("masking_mode", ParamValue(std::string("background")));
    dialog.set_value("fix_coverage", ParamValue(false));
    dialog.refresh_preview();
    ASSERT_EQ(dialog.preview_images().size(), 1U) << dialog.preview_status()->text().toStdString();
    EXPECT_FALSE(dialog.preview_sheet()->isHidden());
    const QImage& cell = dialog.preview_images().front();
    EXPECT_EQ(cell.width(), kSize);
    EXPECT_EQ(qGray(cell.pixel(32, 32)), 255) << "the subject is kept (white)";
    EXPECT_EQ(qGray(cell.pixel(4, 4)), 0) << "the backdrop is masked (black)";
    // A preview is a scratch computation: the project holds no mask and nothing was recorded.
    EXPECT_EQ(mask(), nullptr);

    // The model mode needs geometry the preview does not have.
    dialog.set_value("masking_mode", ParamValue(std::string("model")));
    dialog.refresh_preview();
    EXPECT_TRUE(dialog.preview_images().empty());
    EXPECT_TRUE(dialog.preview_sheet()->isHidden());
    EXPECT_FALSE(dialog.preview_status()->text().isEmpty());

    // A zero budget cannot finish: the sheet says so instead of blocking.
    Params params = make_params(builtin_registry().require("GenerateMasks"));
    params.set("masking_mode", ParamValue(std::string("background")));
    const MaskPreview late = generate_mask_preview(app(), params, 3, /*budget_ms=*/-1);
    EXPECT_TRUE(late.images.empty());
    EXPECT_FALSE(late.unavailable_reason.isEmpty());
}

}  // namespace
