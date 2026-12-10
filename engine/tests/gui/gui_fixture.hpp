#pragma once

// The shared `Gui` fixture: a GuiTest with one empty chunk already active, an error handler
// that records what the window reports, and the helpers the point-cloud and ortho-view tests
// use. It lives in a header because gtest requires one fixture class per suite name, and
// several test files register cases under the `Gui` suite.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <QString>
#include <QStringList>

#include "apps/gui/model_tools.hpp"
#include "apps/gui/views2d/dem_edit_tools.hpp"
#include "apps/gui/views2d/ortho_view.hpp"
#include "apps/gui/views2d/seam_editor.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "harness.hpp"
#include "model/mesh/point_cloud.hpp"

namespace alphashape::gui::testing {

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

    // --- Ortho view -------------------------------------------------------------------------

    OrthoView& view() { return *window().ortho_view(); }
    SeamEditor& seams() { return *window().seam_editor(); }
    DemEditTools& tools() { return *window().dem_edit_tools(); }

    /// A chunk with the synthetic ortho and DEM as its active assets.
    Chunk& build_ortho_chunk() {
        Document& document = app().document();
        Chunk& added = document.workspace().add_chunk("Ortho");
        document.set_active_chunk_id(added.id());
        OrthomosaicAsset& ortho = added.add_orthomosaic("Ortho");
        *ortho.data = make_ortho();
        ElevationAsset& dem = added.add_elevation("DEM");
        *dem.data = make_dem();
        return added;
    }

    static constexpr int kWidth = 300;  // wider than one 256-cell tile on purpose
    static constexpr int kHeight = 200;
    static constexpr float kNodata = -9999.0F;

    /// A synthetic orthomosaic: a left half of one colour and a right half of another, so a
    /// tile decode and a seam edit are both visible in the pixels.
    static Orthomosaic make_ortho() {
        Orthomosaic ortho;
        ortho.raster.channels = 4;
        ortho.raster.grid.width = kWidth;
        ortho.raster.grid.height = kHeight;
        ortho.raster.grid.origin_x = 0.0;
        ortho.raster.grid.origin_y = 0.0;
        ortho.raster.grid.pixel_size_x = 1.0;
        ortho.raster.grid.pixel_size_y = 1.0;
        ortho.raster.data.resize(static_cast<std::size_t>(kWidth) *
                                 static_cast<std::size_t>(kHeight) * 4U);
        for (int row = 0; row < kHeight; ++row) {
            for (int col = 0; col < kWidth; ++col) {
                const std::size_t index =
                    (static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth) +
                     static_cast<std::size_t>(col)) *
                    4U;
                const bool left = col < kWidth / 2;
                ortho.raster.data[index] = static_cast<std::uint8_t>(left ? 200 : 40);
                ortho.raster.data[index + 1U] = static_cast<std::uint8_t>(left ? 40 : 200);
                ortho.raster.data[index + 2U] = static_cast<std::uint8_t>(40);
                ortho.raster.data[index + 3U] = static_cast<std::uint8_t>(255);
            }
        }
        ortho.surface = "elevation";
        return ortho;
    }

    /// A plane DEM on the same grid: z = 0.1 * col + 0.2 * row + 5.
    static Elevation make_dem() {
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
        dem.raster.data.resize(static_cast<std::size_t>(kWidth) *
                               static_cast<std::size_t>(kHeight));
        for (int row = 0; row < kHeight; ++row) {
            for (int col = 0; col < kWidth; ++col) {
                dem.raster.at(col, row) = static_cast<float>(0.1 * col + 0.2 * row + 5.0);
            }
        }
        return dem;
    }

    std::int32_t chunk_id_ = -1;
    QStringList errors_;
};

}  // namespace alphashape::gui::testing
