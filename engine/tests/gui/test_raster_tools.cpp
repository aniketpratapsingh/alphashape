// Gui.RasterCalculatorPreview, Gui.RasterCalculatorParseError, Gui.MeasureProfileReadout,
// Gui.MeasureVolumeReadout and Gui.MeasureSaveShapeUndo: the raster calculator dialog, the
// transform raster dialog and the DEM profile/volume measurement tools.
//
// Every fixture builds a small synthetic raster in memory, so the tests never need a project
// or a flight. The calculator preview is checked against the engine calculator on the same
// cell; the measurements are checked against analytic values on a plane DEM.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include <gtest/gtest.h>

#include <QComboBox>
#include <QLineEdit>
#include <QPointF>
#include <QPushButton>
#include <QString>

#include "apps/gui/app.hpp"
#include "apps/gui/dialogs/raster_calculator_dialog.hpp"
#include "apps/gui/dialogs/transform_raster_dialog.hpp"
#include "apps/gui/measure_dem.hpp"
#include "apps/gui/views2d/ortho_view.hpp"
#include "common/algorithm/raster/raster_calculator.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/shapes.hpp"
#include "gui_fixture.hpp"
#include "harness.hpp"
#include "model/raster/band_image.hpp"
#include "model/raster/geo_raster.hpp"

using namespace alphashape;
using namespace alphashape::gui;
using alphashape::gui::testing::Gui;
using alphashape::gui::testing::pump;

namespace {

/// A 4-band raster on a width x height grid. Band 1 (NIR) is 0.8, band 2 (Red) is 0.2,
/// band 3 (Green) is 0.4, band 4 (Blue) is 0.1, so NDVI = (0.8 - 0.2) / (0.8 + 0.2) = 0.6.
BandImage make_four_band(int width, int height) {
    BandImage image;
    image.bands = 4;
    image.bits = 8;
    const float values[4] = {0.8F, 0.2F, 0.4F, 0.1F};
    for (int band = 0; band < 4; ++band) {
        GeoRaster<float> plane;
        plane.grid.width = width;
        plane.grid.height = height;
        plane.grid.pixel_size_x = 1.0;
        plane.grid.pixel_size_y = 1.0;
        plane.channels = 1;
        plane.data.assign(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                          values[band]);
        image.planes.push_back(std::move(plane));
    }
    return image;
}

}  // namespace

TEST_F(Gui, RasterCalculatorPreview) {
    show_window();
    RasterCalculatorDialog dialog(app(), -1);
    dialog.set_bands(make_four_band(64, 48));
    // NDVI over NIR (band 1) and Red (band 2).
    ASSERT_TRUE(dialog.set_preset(QStringLiteral("NDVI")));
    ASSERT_TRUE(dialog.set_band_selection(QStringLiteral("NIR"), 1));
    ASSERT_TRUE(dialog.set_band_selection(QStringLiteral("Red"), 2));
    dialog.refresh_preview();
    ASSERT_TRUE(dialog.wait_for_preview());
    ASSERT_TRUE(dialog.preview_ready());
    // The preview is at most 1024 on its long side (it is 64 here, so unchanged).
    EXPECT_LE(std::max(dialog.preview_width(), dialog.preview_height()),
              RasterCalculatorDialog::kPreviewMax);
    // The preview pixel equals the engine calculator on the same cell.
    const BandImage bands = make_four_band(64, 48);
    std::vector<const GeoRaster<float>*> planes;
    for (const GeoRaster<float>& plane : bands.planes) {
        planes.push_back(&plane);
    }
    const GeoRaster<float> expected =
        evaluate_raster_expression("(B1 - B2) / (B1 + B2)", planes, bands.grid());
    EXPECT_NEAR(dialog.preview_value(10, 10), static_cast<double>(expected.at(10, 10)), 1e-4);
    EXPECT_NEAR(dialog.preview_value(10, 10), 0.6, 1e-4);
    EXPECT_TRUE(dialog.error_text().isEmpty());
}

TEST_F(Gui, RasterCalculatorParseError) {
    show_window();
    RasterCalculatorDialog dialog(app(), -1);
    dialog.set_bands(make_four_band(16, 16));
    dialog.set_expression(QStringLiteral("(B1 - B2"));
    dialog.refresh_preview();
    // The error names the position and Apply is disabled.
    EXPECT_FALSE(dialog.error_text().isEmpty());
    EXPECT_GE(dialog.error_position(), 0);
    EXPECT_FALSE(dialog.can_apply());
    QPushButton* apply = dialog.apply_button();
    ASSERT_NE(apply, nullptr);
    EXPECT_FALSE(apply->isEnabled());
}

TEST_F(Gui, MeasureProfileReadout) {
    show_window();
    Chunk& ortho_chunk = build_ortho_chunk();
    view().set_orthomosaic(make_ortho());
    // The fixture DEM is z = 0.1 * col + 0.2 * row + 5 on a 1-unit grid. A horizontal line
    // along row 50 from col 10 to col 110 has length 100 and heights 0.1*col + 15, so the
    // range is 16 .. 26.
    const std::vector<QPointF> line = {QPointF(10.0, 50.0), QPointF(110.0, 50.0)};
    MeasureDem& measure = *window().measure_dem();
    measure.set_tool(MeasureTool::Profile);
    ASSERT_TRUE(measure.measure_profile(line));
    const ProfileResult& result = measure.profile_result();
    EXPECT_NEAR(result.length, 100.0, 1e-6);
    ASSERT_TRUE(result.has_range);
    EXPECT_NEAR(result.min_height, 16.0, 1e-3);
    EXPECT_NEAR(result.max_height, 26.0, 1e-3);
    EXPECT_FALSE(result.samples.empty());
    (void)ortho_chunk;
}

TEST_F(Gui, MeasureVolumeReadout) {
    show_window();
    build_ortho_chunk();
    view().set_orthomosaic(make_ortho());
    // A box over cells [20, 80) x [20, 80) on the plane DEM, measured against a constant base
    // at the plane's value at the box centre. The plane is z = 0.1*col + 0.2*row + 5; the
    // centre cell (50, 50) has z = 20. The volume above/below cancels to a small net, and the
    // area is 60 * 60 = 3600.
    const std::vector<QPointF> box = {QPointF(20.0, 20.0), QPointF(80.0, 20.0),
                                      QPointF(80.0, 80.0), QPointF(20.0, 80.0)};
    MeasureDem& measure = *window().measure_dem();
    measure.set_tool(MeasureTool::Volume);
    measure.set_volume_base(VolumeBase::Constant);
    measure.set_base_height(20.0);
    ASSERT_TRUE(measure.measure_volume(box));
    const VolumeMeasurement& result = measure.volume_result();
    EXPECT_NEAR(result.area, 3600.0, 1.0);
    // The plane is symmetric about its centre, so cut and fill are equal and the net is ~0.
    EXPECT_NEAR(result.net, 0.0, 1.0);
    EXPECT_GT(result.cut, 0.0);
    EXPECT_GT(result.fill, 0.0);
}

TEST_F(Gui, MeasureSaveShapeUndo) {
    show_window();
    Chunk& ortho_chunk = build_ortho_chunk();
    view().set_orthomosaic(make_ortho());
    const std::size_t before = ortho_chunk.shapes().features.size();
    const std::vector<QPointF> line = {QPointF(10.0, 50.0), QPointF(110.0, 50.0)};
    MeasureDem& measure = *window().measure_dem();
    measure.set_tool(MeasureTool::Profile);
    ASSERT_TRUE(measure.measure_profile(line));
    ASSERT_TRUE(measure.save_as_shape());
    EXPECT_EQ(ortho_chunk.shapes().features.size(), before + 1U);
    const Shape& saved = ortho_chunk.shapes().features.back();
    EXPECT_EQ(saved.type, ShapeType::Polyline);
    EXPECT_TRUE(saved.attributes.count("length") == 1U);
    // Undo removes it.
    app().undo();
    EXPECT_EQ(ortho_chunk.shapes().features.size(), before);
}
