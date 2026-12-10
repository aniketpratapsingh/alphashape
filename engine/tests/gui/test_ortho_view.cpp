// OrthoView.*, SeamEditor.*, DemEditTools.*: the Ortho tab's tiled orthomosaic view, the
// seamline vertex editor and the DEM edit tools. Every fixture builds a small synthetic
// orthomosaic (and DEM) in memory, so the tests never need a project or a flight. The seam and
// DEM edits go through the command layer, which is what makes the undo assertions meaningful.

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

#include "apps/gui/app.hpp"
#include "apps/gui/views2d/dem_edit_tools.hpp"
#include "apps/gui/views2d/ortho_view.hpp"
#include "apps/gui/views2d/seam_editor.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/shapes.hpp"
#include "harness.hpp"

using namespace alphashape;
using namespace alphashape::gui;
using alphashape::gui::testing::GuiTest;
using alphashape::gui::testing::pump;

namespace {

constexpr int kWidth = 300;  // wider than one 256-cell tile on purpose
constexpr int kHeight = 200;
constexpr float kNodata = -9999.0F;

/// A synthetic orthomosaic: a left half of one colour and a right half of another, so a tile
/// decode and a seam edit are both visible in the pixels.
Orthomosaic make_ortho() {
    Orthomosaic ortho;
    ortho.raster.channels = 4;
    ortho.raster.grid.width = kWidth;
    ortho.raster.grid.height = kHeight;
    ortho.raster.grid.origin_x = 0.0;
    ortho.raster.grid.origin_y = 0.0;
    ortho.raster.grid.pixel_size_x = 1.0;
    ortho.raster.grid.pixel_size_y = 1.0;
    ortho.raster.data.resize(static_cast<std::size_t>(kWidth) * kHeight * 4);
    for (int row = 0; row < kHeight; ++row) {
        for (int col = 0; col < kWidth; ++col) {
            const std::size_t index =
                (static_cast<std::size_t>(row) * kWidth + col) * 4;
            const bool left = col < kWidth / 2;
            ortho.raster.data[index + 0] = left ? 200 : 40;
            ortho.raster.data[index + 1] = left ? 40 : 200;
            ortho.raster.data[index + 2] = 40;
            ortho.raster.data[index + 3] = 255;
        }
    }
    ortho.surface = "elevation";
    return ortho;
}

/// A plane DEM on the same grid: z = 0.1 * col + 0.2 * row + 5.
Elevation make_dem() {
    Elevation dem;
    dem.raster.channels = 1;
    dem.raster.grid.width = kWidth;
    dem.raster.grid.height = kHeight;
    dem.raster.grid.origin_x = 0.0;
    dem.raster.grid.origin_y = 0.0;
    dem.raster.grid.pixel_size_x = 1.0;
    dem.raster.grid.pixel_size_y = 1.0;
    dem.nodata = kNodata;
    dem.source = "point_cloud";
    dem.raster.data.resize(static_cast<std::size_t>(kWidth) * kHeight);
    for (int row = 0; row < kHeight; ++row) {
        for (int col = 0; col < kWidth; ++col) {
            dem.raster.at(col, row) = static_cast<float>(0.1 * col + 0.2 * row + 5.0);
        }
    }
    return dem;
}

class OrthoViewFixture : public GuiTest {
protected:
    OrthoView& view() { return *window().ortho_view(); }
    SeamEditor& seams() { return *window().seam_editor(); }
    DemEditTools& tools() { return *window().dem_edit_tools(); }

    /// A chunk with the synthetic ortho and DEM as its active assets.
    Chunk& build_chunk() {
        Document& document = app().document();
        Chunk& chunk = document.workspace().add_chunk("Ortho");
        document.set_active_chunk_id(chunk.id());
        OrthomosaicAsset& ortho = chunk.add_orthomosaic("Ortho");
        *ortho.data = make_ortho();
        ElevationAsset& dem = chunk.add_elevation("DEM");
        *dem.data = make_dem();
        return chunk;
    }
};

}  // namespace

// --- OrthoView ------------------------------------------------------------------------------

TEST_F(OrthoViewFixture, LoadsTiles) {
    show_window();
    build_chunk();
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

TEST_F(OrthoViewFixture, EmptyRasterShowsAMessage) {
    show_window();
    view().set_orthomosaic(Orthomosaic{});
    EXPECT_FALSE(view().has_orthomosaic());
    EXPECT_TRUE(view().is_idle());
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

TEST_F(OrthoViewFixture, ZoomSelectsACoarserLevel) {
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

// --- SeamEditor -----------------------------------------------------------------------------

TEST_F(OrthoViewFixture, SeamEditorMoveVertex) {
    show_window();
    Chunk& chunk = build_chunk();
    view().set_orthomosaic(make_ortho());
    // A seam polyline in the seamlines layer: three vertices along the middle. The ortho grid
    // is north-up (origin_y is the top edge, y decreases with row), so a vertex at chunk-local
    // y = -100 is row 100.
    Shape seam;
    seam.id = chunk.allocate_id();
    seam.type = ShapeType::Polyline;
    seam.layer = SeamEditor::kLayer;
    seam.vertices = {Eigen::Vector3d(100.0, 0.0, 0.0), Eigen::Vector3d(100.0, -100.0, 0.0),
                     Eigen::Vector3d(100.0, -200.0, 0.0)};
    chunk.shapes().features.push_back(seam);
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
    const Shape& stored = chunk.shapes().features.front();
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

TEST_F(OrthoViewFixture, SeamEditorIgnoresOtherLayers) {
    show_window();
    Chunk& chunk = build_chunk();
    view().set_orthomosaic(make_ortho());
    Shape other;
    other.id = chunk.allocate_id();
    other.type = ShapeType::Polyline;
    other.layer = "Default";
    other.vertices = {Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(10.0, 10.0, 0.0)};
    chunk.shapes().features.push_back(other);
    seams().refresh();
    EXPECT_EQ(seams().polyline_count(), 0);
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

// --- DemEditTools ---------------------------------------------------------------------------

TEST_F(OrthoViewFixture, DemEditUndo) {
    show_window();
    Chunk& chunk = build_chunk();
    view().set_orthomosaic(make_ortho());
    const std::int32_t dem_id = chunk.active_elevation_id();
    ASSERT_GE(dem_id, 0);
    const Elevation& dem = *find_asset(chunk.elevations(), dem_id)->data;
    // A square over cells [50, 100) x [50, 100).
    const std::vector<QPointF> square = {QPointF(50.0, 50.0), QPointF(100.0, 50.0),
                                         QPointF(100.0, 100.0), QPointF(50.0, 100.0)};
    const float before = dem.raster.at(75, 75);

    // Fill with a constant: the cells inside take the value, the edited flag is set.
    tools().set_tool(DemTool::FillConstant);
    tools().set_fill_value(42.0);
    ASSERT_TRUE(tools().apply_polygon(square));
    const Elevation& filled = *find_asset(chunk.elevations(), dem_id)->data;
    EXPECT_FLOAT_EQ(filled.raster.at(75, 75), 42.0F);
    EXPECT_FLOAT_EQ(filled.raster.at(10, 10), before);  // outside the polygon
    EXPECT_FALSE(filled.edited.empty());

    // Undo restores the exact previous raster.
    app().undo();
    const Elevation& undone = *find_asset(chunk.elevations(), dem_id)->data;
    EXPECT_FLOAT_EQ(undone.raster.at(75, 75), before);
    EXPECT_TRUE(undone.edited.empty());

    // Erase writes nodata inside the polygon; undo restores the value.
    tools().set_tool(DemTool::Erase);
    ASSERT_TRUE(tools().apply_polygon(square));
    const Elevation& erased = *find_asset(chunk.elevations(), dem_id)->data;
    EXPECT_FLOAT_EQ(erased.raster.at(75, 75), kNodata);
    app().undo();
    const Elevation& restored = *find_asset(chunk.elevations(), dem_id)->data;
    EXPECT_FLOAT_EQ(restored.raster.at(75, 75), before);
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

TEST_F(OrthoViewFixture, DemEditNeedsAPolygon) {
    show_window();
    build_chunk();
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

TEST_F(OrthoViewFixture, DemEditWithoutADemReports) {
    show_window();
    Document& document = app().document();
    Chunk& chunk = document.workspace().add_chunk("NoDem");
    document.set_active_chunk_id(chunk.id());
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
