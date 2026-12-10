// Gui.OrthoViewLoadsTiles, Gui.SeamEditorMoveVertex, Gui.DemEditUndo and the rest of the Ortho
// tab's suite: the tiled orthomosaic view, the seamline vertex editor and the DEM edit tools.
// Every fixture builds a small synthetic orthomosaic (and DEM) in memory, so the tests never
// need a project or a flight. The seam and DEM edits go through the command layer, which is
// what makes the undo assertions meaningful.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include <gtest/gtest.h>

#include <QImage>
#include <QPointF>
#include <QRgb>
#include <QString>
#include <QTabWidget>

#include "apps/gui/app.hpp"
#include "apps/gui/views2d/dem_edit_tools.hpp"
#include "apps/gui/views2d/ortho_view.hpp"
#include "apps/gui/views2d/seam_editor.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/shapes.hpp"
#include "gui_fixture.hpp"
#include "harness.hpp"

using namespace alphashape;
using namespace alphashape::gui;
using alphashape::gui::testing::Gui;
using alphashape::gui::testing::pump;

// --- OrthoView ------------------------------------------------------------------------------

TEST_F(Gui, OrthoViewLoadsTiles) {
    show_window();
    build_ortho_chunk();
    view().set_orthomosaic(make_ortho());
    ASSERT_TRUE(view().has_orthomosaic());
    // The raster is 300x200, so it is two tiles across and one down at full resolution.
    const QSize grid = view().tile_grid(0);
    EXPECT_EQ(grid.width(), 2);
    EXPECT_EQ(grid.height(), 1);
    // The viewport is small, so the fit zoom is below 1 and the view may pick a coarser level;
    // force full resolution and decode every tile so the assertions are about level 0.
    view().set_zoom(1.0);
    view().request_all_tiles();
    ASSERT_TRUE(view().wait_until_idle());
    EXPECT_GT(view().decoded_tiles(), 0);
    // The first tile is decoded and holds the left half's colour at its top-left cell.
    EXPECT_EQ(view().tile_state(0, 0, 0), TileState::Ready);
    const QImage tile = view().tile_pixmap(0, 0, 0);
    ASSERT_FALSE(tile.isNull());
    EXPECT_EQ(tile.width(), 256);
    EXPECT_EQ(tile.height(), 200);
    const QRgb left = tile.pixel(0, 0);
    EXPECT_EQ(qRed(left), 200);
    EXPECT_EQ(qGreen(left), 40);
    EXPECT_EQ(qAlpha(left), 255);
    // The second tile starts at column 256, which is the right half.
    EXPECT_EQ(view().tile_state(0, 1, 0), TileState::Ready);
    const QImage right = view().tile_pixmap(0, 1, 0);
    ASSERT_FALSE(right.isNull());
    EXPECT_EQ(right.width(), kWidth - 256);
    EXPECT_EQ(qRed(right.pixel(0, 0)), 40);
    EXPECT_EQ(qGreen(right.pixel(0, 0)), 200);
    // displayed_cell reads through the decoded tile.
    EXPECT_EQ(qRed(view().displayed_cell(10, 10)), 200);
    EXPECT_EQ(qRed(view().displayed_cell(280, 10)), 40);
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

TEST_F(Gui, OrthoViewEmptyRasterShowsAMessage) {
    show_window();
    view().set_orthomosaic(Orthomosaic{});
    EXPECT_FALSE(view().has_orthomosaic());
    EXPECT_TRUE(view().is_idle());
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

TEST_F(Gui, OrthoViewZoomSelectsACoarserLevel) {
    show_window();
    view().set_orthomosaic(make_ortho());
    view().set_zoom(1.0);
    EXPECT_EQ(view().current_level(), 0);
    // A zoom of 0.1 asks for a cell of 10 screen pixels, so the view picks a coarser level.
    view().set_zoom(0.1);
    EXPECT_GT(view().current_level(), 0);
    ASSERT_TRUE(view().wait_until_idle());
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

TEST_F(Gui, OrthoViewLazyWhenHidden) {
    show_window();
    build_ortho_chunk();
    // Put the project view (the central tabs) on screen. The Ortho tab is not current, so the
    // view is hidden and holds no raster.
    window().open_ortho_view();
    QTabWidget* tabs = window().central_tabs();
    ASSERT_NE(tabs, nullptr);
    // Tab 0 is the Model view; making it current hides the Ortho tab.
    tabs->setCurrentWidget(tabs->widget(0));
    pump(30);
    ASSERT_FALSE(view().isVisible());
    // A reload while hidden must not copy the orthomosaic: it releases and marks itself stale.
    view().reload_from_document();
    EXPECT_FALSE(view().has_loaded_raster());
    // Making the tab current shows the view, which reloads the raster.
    tabs->setCurrentWidget(&view());
    pump(30);
    ASSERT_TRUE(view().isVisible());
    EXPECT_TRUE(view().has_loaded_raster());
    EXPECT_TRUE(view().has_orthomosaic());
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

// --- SeamEditor -----------------------------------------------------------------------------

TEST_F(Gui, SeamEditorMoveVertex) {
    show_window();
    Chunk& ortho_chunk = build_ortho_chunk();
    view().set_orthomosaic(make_ortho());
    // A seam polyline in the seamlines layer: three vertices along the middle. The ortho grid
    // is north-up (origin_y is the top edge, y decreases with row), so a vertex at chunk-local
    // y = -100 is row 100.
    Shape seam;
    seam.id = ortho_chunk.allocate_id();
    seam.type = ShapeType::Polyline;
    seam.layer = SeamEditor::kLayer;
    seam.vertices = {Eigen::Vector3d(100.0, 0.0, 0.0), Eigen::Vector3d(100.0, -100.0, 0.0),
                     Eigen::Vector3d(100.0, -200.0, 0.0)};
    ortho_chunk.shapes().features.push_back(seam);
    seams().refresh();
    ASSERT_EQ(seams().polyline_count(), 1);
    const std::vector<QPointF> before = seams().shape_cells(seam.id);
    ASSERT_EQ(before.size(), 3U);
    // The middle vertex sits at cell (100, 100) (origin 0, 1-unit cells, y flipped).
    EXPECT_NEAR(before[1].x(), 100.0, 1e-9);
    EXPECT_NEAR(before[1].y(), 100.0, 1e-9);

    // Move it to cell (140, 60): one undoable command.
    ASSERT_TRUE(seams().move_vertex(seam.id, 1, QPointF(140.0, 60.0)));
    const std::vector<QPointF> after = seams().shape_cells(seam.id);
    ASSERT_EQ(after.size(), 3U);
    EXPECT_NEAR(after[1].x(), 140.0, 1e-9);
    EXPECT_NEAR(after[1].y(), 60.0, 1e-9);
    // The document holds the moved vertex (y is flipped back to chunk-local).
    const Shape& stored = ortho_chunk.shapes().features.front();
    EXPECT_NEAR(stored.vertices[1].x(), 140.0, 1e-9);
    EXPECT_NEAR(stored.vertices[1].y(), -60.0, 1e-9);

    // Undo restores the exact vertex.
    app().undo();
    seams().refresh();
    const std::vector<QPointF> undone = seams().shape_cells(seam.id);
    ASSERT_EQ(undone.size(), 3U);
    EXPECT_NEAR(undone[1].x(), 100.0, 1e-9);
    EXPECT_NEAR(undone[1].y(), 100.0, 1e-9);
    // Redo moves it again.
    app().redo();
    seams().refresh();
    const std::vector<QPointF> redone = seams().shape_cells(seam.id);
    EXPECT_NEAR(redone[1].x(), 140.0, 1e-9);
    EXPECT_NEAR(redone[1].y(), 60.0, 1e-9);
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

TEST_F(Gui, SeamEditorIgnoresOtherLayers) {
    show_window();
    Chunk& ortho_chunk = build_ortho_chunk();
    view().set_orthomosaic(make_ortho());
    Shape other;
    other.id = ortho_chunk.allocate_id();
    other.type = ShapeType::Polyline;
    other.layer = "Default";
    other.vertices = {Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(10.0, 10.0, 0.0)};
    ortho_chunk.shapes().features.push_back(other);
    seams().refresh();
    EXPECT_EQ(seams().polyline_count(), 0);
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

// --- DemEditTools ---------------------------------------------------------------------------

TEST_F(Gui, DemEditUndo) {
    show_window();
    Chunk& ortho_chunk = build_ortho_chunk();
    view().set_orthomosaic(make_ortho());
    const std::int32_t dem_id = ortho_chunk.active_elevation_id();
    ASSERT_GE(dem_id, 0);
    const Elevation& dem = *find_asset(ortho_chunk.elevations(), dem_id)->data;
    // A square over cells [50, 100) x [50, 100).
    const std::vector<QPointF> square = {QPointF(50.0, 50.0), QPointF(100.0, 50.0),
                                         QPointF(100.0, 100.0), QPointF(50.0, 100.0)};
    const float before = dem.raster.at(75, 75);
    const float before_outside = dem.raster.at(10, 10);

    // Fill with a constant: the cells inside take the value, the edited flag is set.
    tools().set_tool(DemTool::FillConstant);
    tools().set_fill_value(42.0);
    ASSERT_TRUE(tools().apply_polygon(square));
    const Elevation& filled = *find_asset(ortho_chunk.elevations(), dem_id)->data;
    EXPECT_FLOAT_EQ(filled.raster.at(75, 75), 42.0F);
    // Outside the polygon the plane DEM keeps its own value (8.0 at (10, 10)), not the
    // inside cell's value.
    EXPECT_FLOAT_EQ(filled.raster.at(10, 10), before_outside);
    EXPECT_FALSE(filled.edited.empty());

    // Undo restores the exact previous raster.
    app().undo();
    const Elevation& undone = *find_asset(ortho_chunk.elevations(), dem_id)->data;
    EXPECT_FLOAT_EQ(undone.raster.at(75, 75), before);
    EXPECT_TRUE(undone.edited.empty());

    // Erase writes nodata inside the polygon; undo restores the value.
    tools().set_tool(DemTool::Erase);
    ASSERT_TRUE(tools().apply_polygon(square));
    const Elevation& erased = *find_asset(ortho_chunk.elevations(), dem_id)->data;
    EXPECT_FLOAT_EQ(erased.raster.at(75, 75), kNodata);
    app().undo();
    const Elevation& restored = *find_asset(ortho_chunk.elevations(), dem_id)->data;
    EXPECT_FLOAT_EQ(restored.raster.at(75, 75), before);
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

TEST_F(Gui, DemEditNeedsAPolygon) {
    show_window();
    build_ortho_chunk();
    view().set_orthomosaic(make_ortho());
    tools().set_tool(DemTool::FillConstant);
    // Two vertices are not a polygon.
    EXPECT_FALSE(tools().apply_polygon({QPointF(0.0, 0.0), QPointF(10.0, 10.0)}));
    // The click path: add vertices, then close.
    EXPECT_TRUE(tools().add_vertex(QPointF(10.0, 10.0)));
    EXPECT_TRUE(tools().add_vertex(QPointF(40.0, 10.0)));
    EXPECT_TRUE(tools().add_vertex(QPointF(40.0, 40.0)));
    EXPECT_TRUE(tools().drawing());
    EXPECT_TRUE(tools().close_polygon());
    EXPECT_FALSE(tools().drawing());
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

TEST_F(Gui, DemEditWithoutADemReports) {
    show_window();
    Document& document = app().document();
    Chunk& no_dem = document.workspace().add_chunk("NoDem");
    document.set_active_chunk_id(no_dem.id());
    view().set_orthomosaic(make_ortho());
    tools().set_tool(DemTool::FillConstant);
    QString reported;
    tools().set_error_handler(
        [&](const QString&, const QString& message) { reported = message; });
    EXPECT_FALSE(tools().apply_polygon(
        {QPointF(0.0, 0.0), QPointF(10.0, 0.0), QPointF(10.0, 10.0)}));
    EXPECT_FALSE(reported.isEmpty());
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}
