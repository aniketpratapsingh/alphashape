// test_dem_edit.cpp -- DEM editing: patch fills, erase, clip, update from a
// source, merge, the undo round trip and the project save/reload of an edited
// DEM. Everything runs on small synthetic rasters in an unreferenced chunk.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/elevation/dem_builder.hpp"
#include "common/algorithm/elevation/dem_edit.hpp"
#include "common/algorithm/elevation/dem_edit_task.hpp"
#include "common/commands/dem_commands.hpp"
#include "common/core/document.hpp"
#include "common/io/project_io.hpp"
#include "common/tasks/registry.hpp"

namespace alphashape {
namespace {

using elevation::MergeMethod;
using elevation::Patch;
using elevation::PatchFill;
using elevation::Ring;

constexpr int kWidth = 150;  // wider than two diff tiles on purpose
constexpr int kHeight = 100;
constexpr float kNodata = -9999.0F;

std::size_t cell_at(int col, int row) {
    return static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth) +
           static_cast<std::size_t>(col);
}

double plane_z(double x, double y) { return 0.5 * x + 0.25 * y + 10.0; }

/// A plane DEM: origin (100, 200), 1 unit cells, z = 0.5 x + 0.25 y + 10.
Elevation make_plane_dem() {
    Elevation dem;
    dem.raster.channels = 1;
    dem.raster.grid.width = kWidth;
    dem.raster.grid.height = kHeight;
    dem.raster.grid.origin_x = 100.0;
    dem.raster.grid.origin_y = 200.0;
    dem.raster.grid.pixel_size_x = 1.0;
    dem.raster.grid.pixel_size_y = 1.0;
    dem.nodata = kNodata;
    dem.source = "point_cloud";
    dem.raster.data.resize(static_cast<std::size_t>(kWidth) * static_cast<std::size_t>(kHeight));
    for (int row = 0; row < kHeight; ++row) {
        for (int col = 0; col < kWidth; ++col) {
            const Eigen::Vector2d p = dem.raster.grid.pixel_center(col, row);
            dem.raster.at(col, row) = static_cast<float>(plane_z(p.x(), p.y()));
        }
    }
    return dem;
}

/// The square covering cell columns [c0, c1] and rows [r0, r1] (cell centres).
Ring cell_square(const RasterGrid& grid, int c0, int c1, int r0, int r1) {
    const double x0 = grid.origin_x + c0 * grid.pixel_size_x;
    const double x1 = grid.origin_x + (c1 + 1) * grid.pixel_size_x;
    const double y0 = grid.origin_y - (r1 + 1) * grid.pixel_size_y;
    const double y1 = grid.origin_y - r0 * grid.pixel_size_y;
    return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
}

bool same_raster(const Elevation& a, const Elevation& b) {
    return a.raster.data.size() == b.raster.data.size() &&
           std::memcmp(a.raster.data.data(), b.raster.data.data(),
                       a.raster.data.size() * sizeof(float)) == 0;
}

struct Scene {
    Document document;
    std::int32_t chunk_id = -1;
    std::int32_t asset_id = -1;

    explicit Scene(Elevation dem = make_plane_dem()) {
        Chunk& chunk = document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk.id());
        chunk_id = chunk.id();
        ElevationAsset& asset = chunk.add_elevation("DEM");
        *asset.data = std::move(dem);
        asset_id = asset.id;
    }
    Chunk& chunk() { return *document.active_chunk(); }
    Elevation& dem() { return *find_asset(chunk().elevations(), asset_id)->data; }
};

Patch constant_patch(const Ring& ring, double value) {
    Patch patch;
    patch.polygon = ring;
    patch.fill = PatchFill::Constant;
    patch.value = value;
    return patch;
}

TEST(DemEdit, ConstantFill) {
    Elevation dem = make_plane_dem();
    const Elevation original = dem;
    DemEditRecorder recorder(dem);
    const Ring square = cell_square(dem.raster.grid, 10, 14, 8, 12);
    EXPECT_EQ(elevation::fill_patch(recorder, constant_patch(square, 7.5)), 25U);
    const DemDiff diff = recorder.finish();
    EXPECT_EQ(diff.tiles.size(), 1U);

    for (int row = 0; row < kHeight; ++row) {
        for (int col = 0; col < kWidth; ++col) {
            const bool inside = col >= 10 && col <= 14 && row >= 8 && row <= 12;
            if (inside) {
                EXPECT_FLOAT_EQ(dem.raster.at(col, row), 7.5F);
                EXPECT_EQ(dem.edited[cell_at(col, row)], 1);
            } else {
                EXPECT_EQ(dem.raster.at(col, row), original.raster.at(col, row));
                EXPECT_EQ(dem.edited[cell_at(col, row)], 0);
            }
        }
    }
}

TEST(DemEdit, PlaneFillMatchesLeastSquares) {
    // A bumpy ring around the patch: the fitted plane must equal the normal
    // equations solved independently over the same ring cells.
    Elevation dem = make_plane_dem();
    for (int row = 0; row < kHeight; ++row) {
        for (int col = 0; col < kWidth; ++col) {
            dem.raster.at(col, row) += static_cast<float>(0.3 * std::sin(1.7 * col + 0.9 * row));
        }
    }
    const int c0 = 20;
    const int c1 = 29;
    const int r0 = 30;
    const int r1 = 39;
    Eigen::Matrix3d normal = Eigen::Matrix3d::Zero();
    Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
    for (int row = r0 - 1; row <= r1 + 1; ++row) {
        for (int col = c0 - 1; col <= c1 + 1; ++col) {
            if (col >= c0 && col <= c1 && row >= r0 && row <= r1) {
                continue;
            }
            const Eigen::Vector2d p = dem.raster.grid.pixel_center(col, row);
            const Eigen::Vector3d basis(p.x(), p.y(), 1.0);
            normal += basis * basis.transpose();
            rhs += basis * static_cast<double>(dem.raster.at(col, row));
        }
    }
    const Eigen::Vector3d expected = normal.ldlt().solve(rhs);

    Patch patch;
    patch.polygon = cell_square(dem.raster.grid, c0, c1, r0, r1);
    patch.fill = PatchFill::Plane;
    patch.fit_plane = true;
    DemEditRecorder recorder(dem);
    elevation::fill_patch(recorder, patch);
    for (int row = r0; row <= r1; ++row) {
        for (int col = c0; col <= c1; ++col) {
            const Eigen::Vector2d p = dem.raster.grid.pixel_center(col, row);
            const double want = expected.x() * p.x() + expected.y() * p.y() + expected.z();
            EXPECT_NEAR(static_cast<double>(dem.raster.at(col, row)), want, 2e-3);
        }
    }

    // The fit routine alone reports the same plane and the ring size.
    Elevation fresh = make_plane_dem();
    std::vector<std::uint8_t> mask(fresh.raster.data.size(), 0);
    for (int row = r0; row <= r1; ++row) {
        for (int col = c0; col <= c1; ++col) {
            mask[cell_at(col, row)] = 1;
        }
    }
    const elevation::PlaneFit fit = elevation::fit_boundary_plane(fresh, mask);
    EXPECT_EQ(fit.samples, 44U);  // the 12 x 12 ring minus the 10 x 10 patch
    EXPECT_NEAR(fit.a, 0.5, 1e-4);
    EXPECT_NEAR(fit.b, 0.25, 1e-4);
}

TEST(DemEdit, ExplicitPlaneFill) {
    Elevation dem = make_plane_dem();
    Patch patch;
    patch.polygon = cell_square(dem.raster.grid, 5, 9, 5, 9);
    patch.fill = PatchFill::Plane;
    patch.fit_plane = false;
    patch.plane_a = 1.0;
    patch.plane_b = -2.0;
    patch.plane_c = 3.0;
    DemEditRecorder recorder(dem);
    elevation::fill_patch(recorder, patch);
    const Eigen::Vector2d p = dem.raster.grid.pixel_center(7, 7);
    EXPECT_NEAR(static_cast<double>(dem.raster.at(7, 7)), p.x() - 2.0 * p.y() + 3.0, 1e-3);
}

TEST(DemEdit, InterpolateFillSibson) {
    Elevation dem = make_plane_dem();
    const Elevation original = dem;
    Patch patch;
    patch.polygon = cell_square(dem.raster.grid, 40, 49, 40, 49);
    patch.fill = PatchFill::Interpolate;
    // Poison the patch so the result cannot be a leftover.
    for (int row = 40; row <= 49; ++row) {
        for (int col = 40; col <= 49; ++col) {
            dem.raster.at(col, row) = 1000.0F;
        }
    }
    DemEditRecorder recorder(dem);
    EXPECT_EQ(elevation::fill_patch(recorder, patch), 100U);
    for (int row = 40; row <= 49; ++row) {
        for (int col = 40; col <= 49; ++col) {
            // Sibson interpolation reproduces a plane.
            EXPECT_NEAR(static_cast<double>(dem.raster.at(col, row)),
                        static_cast<double>(original.raster.at(col, row)), 0.05);
        }
    }
    EXPECT_EQ(dem.raster.at(39, 40), original.raster.at(39, 40));
}

TEST(DemEdit, InterpolateWithoutDataThrows) {
    Elevation dem = make_plane_dem();
    std::fill(dem.raster.data.begin(), dem.raster.data.end(), kNodata);
    Patch patch;
    patch.polygon = cell_square(dem.raster.grid, 3, 6, 3, 6);
    patch.fill = PatchFill::Interpolate;
    DemEditRecorder recorder(dem);
    EXPECT_THROW(elevation::fill_patch(recorder, patch), ValueError);
}

TEST(DemEdit, EraseAndClip) {
    Elevation dem = make_plane_dem();
    const Elevation original = dem;
    {
        DemEditRecorder recorder(dem);
        EXPECT_EQ(elevation::erase_polygon(recorder, cell_square(dem.raster.grid, 2, 3, 2, 3)),
                  4U);
        recorder.finish();
    }
    EXPECT_EQ(dem.raster.at(2, 2), kNodata);
    EXPECT_EQ(dem.raster.at(3, 3), kNodata);
    EXPECT_EQ(dem.raster.at(4, 4), original.raster.at(4, 4));

    {
        DemEditRecorder recorder(dem);
        const std::size_t cut =
            elevation::clip_to_rings(recorder, {cell_square(dem.raster.grid, 10, 19, 10, 19)});
        EXPECT_EQ(cut, static_cast<std::size_t>(kWidth) * static_cast<std::size_t>(kHeight) - 100U);
        recorder.finish();
    }
    EXPECT_EQ(dem.raster.at(10, 10), original.raster.at(10, 10));
    EXPECT_EQ(dem.raster.at(19, 19), original.raster.at(19, 19));
    EXPECT_EQ(dem.raster.at(20, 20), kNodata);
    EXPECT_EQ(dem.raster.at(9, 10), kNodata);
    // A clip that keeps nothing is refused.
    DemEditRecorder recorder(dem);
    EXPECT_THROW(elevation::clip_to_rings(recorder, {{{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}}}),
                 ValueError);
}

TEST(DemEdit, UndoRestoresBytes) {
    Scene scene;
    const Elevation before = scene.dem();
    ASSERT_TRUE(before.edited.empty());
    UndoStack stack(&scene.document);

    // A patch straddling the tile boundary at column 64.
    std::vector<Patch> patches{constant_patch(cell_square(before.raster.grid, 60, 70, 20, 30), 3.25)};
    stack.execute(elevation::make_dem_fill_command(scene.chunk_id, scene.asset_id, patches));
    const Elevation after = scene.dem();
    EXPECT_FALSE(same_raster(before, after));
    EXPECT_EQ(after.edited.size(), after.raster.data.size());

    stack.undo();
    EXPECT_TRUE(same_raster(before, scene.dem()));
    EXPECT_TRUE(scene.dem().edited.empty());  // the mask the edit created is gone again
    EXPECT_TRUE(scene.dem() == before);

    stack.redo();
    EXPECT_TRUE(same_raster(after, scene.dem()));
    EXPECT_EQ(scene.dem().edited, after.edited);

    // Erase on top, then two undos return to the original bytes.
    stack.execute(elevation::make_dem_erase_command(
        scene.chunk_id, scene.asset_id, {cell_square(before.raster.grid, 100, 110, 50, 60)}));
    EXPECT_EQ(scene.dem().raster.at(105, 55), kNodata);
    stack.undo();
    stack.undo();
    EXPECT_TRUE(scene.dem() == before);
}

TEST(DemEdit, DiffKeepsOnlyTouchedTiles) {
    Scene scene;
    const std::size_t raster_bytes = scene.dem().raster.data.size() * sizeof(float);
    auto command = elevation::make_dem_fill_command(
        scene.chunk_id, scene.asset_id,
        {constant_patch(cell_square(scene.dem().raster.grid, 5, 9, 5, 9), 1.0)});
    command->apply(scene.document);
    // One 64 x 64 tile (before and after), not a copy of the raster.
    EXPECT_LT(command->retained_bytes(), raster_bytes);
    EXPECT_GT(command->retained_bytes(), 0U);
}

TEST(DemEdit, PatchOutsideGridThrows) {
    Scene scene;
    const Elevation before = scene.dem();
    const Ring far_away{{5000.0, 5000.0}, {5010.0, 5000.0}, {5010.0, 5010.0}, {5000.0, 5010.0}};
    UndoStack stack(&scene.document);
    EXPECT_THROW(stack.execute(elevation::make_dem_fill_command(
                     scene.chunk_id, scene.asset_id, {constant_patch(far_away, 1.0)})),
                 ValueError);
    EXPECT_TRUE(scene.dem() == before);
    EXPECT_FALSE(stack.can_undo());

    Elevation dem = make_plane_dem();
    DemEditRecorder recorder(dem);
    EXPECT_THROW(elevation::erase_polygon(recorder, far_away), ValueError);
    EXPECT_THROW(elevation::fill_patch(recorder, constant_patch({{0.0, 0.0}, {1.0, 1.0}}, 1.0)),
                 ValueError);
}

TEST(DemEdit, FailureHalfWayRollsBack) {
    // The second patch is outside the grid: the first patch must not stay.
    Scene scene;
    const Elevation before = scene.dem();
    const Ring far_away{{5000.0, 5000.0}, {5010.0, 5000.0}, {5010.0, 5010.0}};
    UndoStack stack(&scene.document);
    EXPECT_THROW(stack.execute(elevation::make_dem_fill_command(
                     scene.chunk_id, scene.asset_id,
                     {constant_patch(cell_square(before.raster.grid, 3, 6, 3, 6), 0.0),
                      constant_patch(far_away, 1.0)})),
                 ValueError);
    EXPECT_TRUE(scene.dem() == before);
}

TEST(DemUpdate, PreservesPatches) {
    Scene scene;
    UndoStack stack(&scene.document);
    const Ring square = cell_square(scene.dem().raster.grid, 20, 29, 20, 29);
    stack.execute(elevation::make_dem_fill_command(scene.chunk_id, scene.asset_id,
                                                   {constant_patch(square, 99.0)}));

    Elevation fresh = make_plane_dem();
    std::fill(fresh.raster.data.begin(), fresh.raster.data.end(), 500.0F);
    stack.execute(elevation::make_dem_update_command(scene.chunk_id, scene.asset_id, fresh, false));
    EXPECT_FLOAT_EQ(scene.dem().raster.at(25, 25), 99.0F);
    EXPECT_FLOAT_EQ(scene.dem().raster.at(20, 29), 99.0F);
    EXPECT_FLOAT_EQ(scene.dem().raster.at(19, 25), 500.0F);
    EXPECT_FLOAT_EQ(scene.dem().raster.at(100, 90), 500.0F);

    // Asked to overwrite patches, the update takes them over and unflags them.
    stack.execute(elevation::make_dem_update_command(scene.chunk_id, scene.asset_id, fresh, true));
    EXPECT_FLOAT_EQ(scene.dem().raster.at(25, 25), 500.0F);
    EXPECT_EQ(scene.dem().edited[cell_at(25, 25)], 0);

    stack.undo();
    EXPECT_FLOAT_EQ(scene.dem().raster.at(25, 25), 99.0F);
    EXPECT_EQ(scene.dem().edited[cell_at(25, 25)], 1);
}

TEST(DemUpdate, OnlyFillsGaps) {
    // The DEM has data in the left half only; the source has data in a window
    // that overlaps both halves and nothing elsewhere.
    Elevation dem = make_plane_dem();
    for (int row = 0; row < kHeight; ++row) {
        for (int col = kWidth / 2; col < kWidth; ++col) {
            dem.raster.at(col, row) = kNodata;
        }
    }
    const Elevation original = dem;
    Elevation fresh = make_plane_dem();
    std::fill(fresh.raster.data.begin(), fresh.raster.data.end(), kNodata);
    for (int row = 10; row < 30; ++row) {
        for (int col = 60; col < 90; ++col) {
            fresh.raster.at(col, row) = 42.0F;
        }
    }
    DemEditRecorder recorder(dem);
    const elevation::UpdateReport report = elevation::update_from_source(recorder, fresh, false);
    recorder.finish();
    EXPECT_EQ(report.replaced, 20U * 30U);
    EXPECT_EQ(report.kept_patch_cells, 0U);
    for (int row = 0; row < kHeight; ++row) {
        for (int col = 0; col < kWidth; ++col) {
            const bool in_window = row >= 10 && row < 30 && col >= 60 && col < 90;
            if (in_window) {
                EXPECT_FLOAT_EQ(dem.raster.at(col, row), 42.0F);
            } else {
                EXPECT_EQ(dem.raster.at(col, row), original.raster.at(col, row));
            }
        }
    }
    EXPECT_TRUE(dem.edited.empty());  // an update is not a patch
}

TEST(DemUpdate, SamplesAShiftedSource) {
    // A source whose cells sit half a cell off: every target cell still takes
    // the value of the source cell under its centre.
    Elevation dem = make_plane_dem();
    Elevation fresh = make_plane_dem();
    fresh.raster.grid.origin_x += 0.5;
    for (int row = 0; row < kHeight; ++row) {
        for (int col = 0; col < kWidth; ++col) {
            fresh.raster.at(col, row) = static_cast<float>(col);
        }
    }
    DemEditRecorder recorder(dem);
    elevation::update_from_source(recorder, fresh, false);
    recorder.finish();
    // Target centre x = 100.5 + c lies at source pixel c (source origin 100.5).
    EXPECT_FLOAT_EQ(dem.raster.at(10, 5), 10.0F);
    EXPECT_FLOAT_EQ(dem.raster.at(0, 5), 0.0F);
}

/// A 10 x 10 DEM at (x0, y0 top-left) holding `value` everywhere.
Elevation flat_dem(double x0, double y0, float value) {
    Elevation dem;
    dem.raster.channels = 1;
    dem.raster.grid.width = 10;
    dem.raster.grid.height = 10;
    dem.raster.grid.origin_x = x0;
    dem.raster.grid.origin_y = y0;
    dem.raster.grid.pixel_size_x = 1.0;
    dem.raster.grid.pixel_size_y = 1.0;
    dem.nodata = kNodata;
    dem.raster.data.assign(100, value);
    return dem;
}

TEST(DemMerge, Methods) {
    // a covers x 0..10, y 0..10; b is shifted 5 right and 5 up: the union is
    // 15 x 15 with a 5 x 5 overlap and two uncovered corners.
    const Elevation a = flat_dem(0.0, 10.0, 10.0F);
    const Elevation b = flat_dem(5.0, 15.0, 20.0F);

    struct Expected {
        MergeMethod method;
        float overlap;
    };
    const Expected cases[] = {{MergeMethod::Highest, 20.0F},
                              {MergeMethod::Lowest, 10.0F},
                              {MergeMethod::Average, 15.0F},
                              {MergeMethod::PreferNew, 20.0F}};
    for (const Expected& item : cases) {
        const Elevation merged = elevation::merge_dems(a, b, item.method);
        EXPECT_EQ(merged.raster.grid.width, 15);
        EXPECT_EQ(merged.raster.grid.height, 15);
        EXPECT_DOUBLE_EQ(merged.raster.grid.origin_x, 0.0);
        EXPECT_DOUBLE_EQ(merged.raster.grid.origin_y, 15.0);
        EXPECT_FLOAT_EQ(merged.raster.at(7, 7), item.overlap);   // both
        EXPECT_FLOAT_EQ(merged.raster.at(2, 12), 10.0F);          // a only
        EXPECT_FLOAT_EQ(merged.raster.at(12, 2), 20.0F);          // b only
        EXPECT_EQ(merged.raster.at(2, 2), kNodata);               // neither
        EXPECT_EQ(merged.raster.at(12, 12), kNodata);
    }
    // Prefer-new is not symmetric.
    EXPECT_FLOAT_EQ(elevation::merge_dems(b, a, MergeMethod::PreferNew).raster.at(7, 7), 10.0F);
}

TEST(DemMerge, RefusesMisfits) {
    const Elevation a = flat_dem(0.0, 10.0, 10.0F);
    EXPECT_THROW(elevation::merge_dems(a, flat_dem(0.5, 10.0, 1.0F), MergeMethod::Highest),
                 ValueError);  // half a cell off
    Elevation coarse = flat_dem(0.0, 10.0, 1.0F);
    coarse.raster.grid.pixel_size_x = 2.0;
    EXPECT_THROW(elevation::merge_dems(a, coarse, MergeMethod::Highest), ValueError);
    Elevation other_crs = flat_dem(0.0, 10.0, 1.0F);
    other_crs.set_epsg(32632);
    EXPECT_THROW(elevation::merge_dems(a, other_crs, MergeMethod::Highest), ValueError);
    EXPECT_THROW(elevation::parse_merge_method("median"), ValueError);
    EXPECT_THROW(elevation::parse_patch_fill("sand"), ValueError);
}

TEST(DemMerge, UnitesEditedMasks) {
    Elevation a = flat_dem(0.0, 10.0, 10.0F);
    a.edited.assign(100, 0);
    a.edited[0] = 1;
    const Elevation b = flat_dem(5.0, 15.0, 20.0F);
    const Elevation merged = elevation::merge_dems(a, b, MergeMethod::Highest);
    ASSERT_EQ(merged.edited.size(), merged.raster.data.size());
    EXPECT_EQ(merged.edited[std::size_t{75}], 1);  // a's cell (0, 0)
    EXPECT_EQ(std::count(merged.edited.begin(), merged.edited.end(), std::uint8_t{1}), 1);
}

TEST(DemEditTasks, ParsePolygons) {
    const std::vector<Ring> rings = parse_polygons("0,0;4,0;4,4 | 10,10; 12,10; 12,12; 10,12");
    ASSERT_EQ(rings.size(), 2U);
    EXPECT_EQ(rings[0].size(), 3U);
    EXPECT_EQ(rings[1].size(), 4U);
    EXPECT_DOUBLE_EQ(rings[1][2].x(), 12.0);
    EXPECT_TRUE(parse_polygons("  ").empty());
    EXPECT_THROW(parse_polygons("0,0;1,1"), ValueError);
    EXPECT_THROW(parse_polygons("0,0;1,1;x,2"), ValueError);
    EXPECT_THROW(parse_polygons("0,0;1;2,2"), ValueError);
}

TEST(DemEditTasks, FillEraseClipAndMergeRun) {
    Scene scene;
    const Elevation before = scene.dem();
    TaskRegistry& registry = builtin_registry();

    // Defaults: no polygon, nothing happens.
    for (const char* name : {"DemFill", "DemErase", "DemClipToPolygon", "DemMerge"}) {
        Params params = make_params(registry.require(name));
        run_task(registry, scene.document, name, params);
        EXPECT_TRUE(scene.dem() == before) << name;
    }

    // Cells x 110..119, y 190..199 -> columns 10..19, rows 1..10.
    Params fill = make_params(registry.require("DemFill"));
    fill.set("polygon", ParamValue{std::string("110,190;120,190;120,200;110,200")});
    fill.set("fill", ParamValue{std::string("constant")});
    fill.set("value", ParamValue{12.5});
    run_task(registry, scene.document, "DemFill", fill);
    EXPECT_FLOAT_EQ(scene.dem().raster.at(15, 5), 12.5F);
    EXPECT_FALSE(scene.dem().edited.empty());

    Params erase = make_params(registry.require("DemErase"));
    erase.set("polygon", ParamValue{std::string("130,190;140,190;140,200;130,200")});
    run_task(registry, scene.document, "DemErase", erase);
    EXPECT_EQ(scene.dem().raster.at(35, 5), kNodata);

    // Merge with a second DEM: a new asset appears and becomes active.
    ElevationAsset& second = scene.chunk().add_elevation("Second");
    *second.data = make_plane_dem();
    const std::int32_t second_id = second.id;
    const std::shared_ptr<Elevation> second_data = second.data;  // `second` dangles once an asset is added
    Params merge = make_params(registry.require("DemMerge"));
    merge.set("asset_id", ParamValue{static_cast<std::int64_t>(second_id)});
    merge.set("base_asset_id", ParamValue{static_cast<std::int64_t>(scene.asset_id)});
    merge.set("method", ParamValue{std::string("prefer_new")});
    run_task(registry, scene.document, "DemMerge", merge);
    ASSERT_EQ(scene.chunk().elevations().size(), 3U);
    const Elevation& merged = *scene.chunk().elevations().back().data;
    EXPECT_EQ(scene.chunk().active_elevation_id(), scene.chunk().elevations().back().id);
    EXPECT_FLOAT_EQ(merged.raster.at(15, 5), second_data->raster.at(15, 5));
    EXPECT_FALSE(merged.edited.empty());  // base's patch flags survive

    Params clip = make_params(registry.require("DemClipToPolygon"));
    clip.set("asset_id", ParamValue{static_cast<std::int64_t>(scene.asset_id)});
    clip.set("polygon", ParamValue{std::string("100,150;130,150;130,200;100,200")});
    run_task(registry, scene.document, "DemClipToPolygon", clip);
    EXPECT_EQ(scene.dem().raster.at(100, 50), kNodata);
    EXPECT_NE(scene.dem().raster.at(5, 5), kNodata);
}

TEST(DemEditTasks, UpdateRebuildsFromTheSource) {
    Scene scene(make_plane_dem());
    // Replace the scene's DEM by one built from a lattice cloud.
    PointCloud& cloud = scene.chunk().point_cloud();
    for (double x = 0.0; x <= 12.0 + 1e-9; x += 0.25) {
        for (double y = 0.0; y <= 12.0 + 1e-9; y += 0.25) {
            cloud.points.emplace_back(x, y, 3.0 + 0.1 * x + 0.05 * y);
        }
    }
    elevation::DemOptions options;
    options.source = "point_cloud";
    options.interpolation = "disabled";
    options.resolution = 1.0;
    options.tgv = false;
    scene.dem() = elevation::build_dem(scene.chunk(), options);
    const Elevation built = scene.dem();
    const RasterGrid grid = built.raster.grid;
    ASSERT_GT(grid.width, 4);
    ASSERT_GT(grid.height, 4);

    UndoStack stack(&scene.document);
    stack.execute(elevation::make_dem_fill_command(scene.chunk_id, scene.asset_id,
                                                   {constant_patch(cell_square(grid, 2, 3, 2, 3), -1.0)}));
    for (Eigen::Vector3d& point : cloud.points) {
        point.z() += 5.0;
    }
    Params params = make_params(builtin_registry().require("DemUpdate"));
    params.set("source_data", ParamValue{std::string("point_cloud")});
    params.set("smoothing", ParamValue{std::string("none")});
    run_task(builtin_registry(), scene.document, "DemUpdate", params);

    EXPECT_FLOAT_EQ(scene.dem().raster.at(2, 2), -1.0F);  // patch kept
    EXPECT_NEAR(static_cast<double>(scene.dem().raster.at(8, 8)),
                static_cast<double>(built.raster.at(8, 8)) + 5.0, 1e-3);
}

class DemEditProject : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = (std::filesystem::temp_directory_path() /
                ("alphashape_demedit_" + std::to_string(platform::process_id())))
                   .string();
        std::filesystem::remove_all(dir_);
        std::filesystem::create_directories(dir_);
    }
    void TearDown() override {
        std::error_code ec;
        std::filesystem::remove_all(dir_, ec);
    }
    std::string dir_;
};

TEST_F(DemEditProject, EditedDemSurvivesSaveAndReload) {
    Scene scene;
    UndoStack stack(&scene.document);
    stack.execute(elevation::make_dem_fill_command(
        scene.chunk_id, scene.asset_id,
        {constant_patch(cell_square(scene.dem().raster.grid, 60, 70, 20, 30), 3.25)}));
    stack.execute(elevation::make_dem_erase_command(
        scene.chunk_id, scene.asset_id, {cell_square(scene.dem().raster.grid, 5, 8, 5, 8)}));

    const std::string path = (std::filesystem::path(dir_) / "edited.psx").string();
    ProjectIO::save(scene.document, path);
    const std::shared_ptr<Document> loaded = ProjectIO::load(path);
    const Chunk& chunk = *loaded->workspace().chunks().front();
    ASSERT_EQ(chunk.elevations().size(), 1U);
    const Elevation& dem = *chunk.elevations().front().data;
    EXPECT_TRUE(same_raster(dem, scene.dem()));
    EXPECT_EQ(dem.edited, scene.dem().edited);
    EXPECT_FLOAT_EQ(dem.raster.at(65, 25), 3.25F);
    EXPECT_EQ(dem.raster.at(6, 6), kNodata);
    EXPECT_TRUE(chunk == scene.chunk());

    // The reloaded patch is still protected from an update.
    Document& reloaded = *loaded;
    const std::int32_t id = chunk.elevations().front().id;
    Elevation fresh = make_plane_dem();
    std::fill(fresh.raster.data.begin(), fresh.raster.data.end(), 77.0F);
    UndoStack reloaded_stack(&reloaded);
    reloaded_stack.execute(elevation::make_dem_update_command(chunk.id(), id, fresh, false));
    const Elevation& updated = *reloaded.workspace().chunks().front()->elevations().front().data;
    EXPECT_FLOAT_EQ(updated.raster.at(65, 25), 3.25F);
    EXPECT_FLOAT_EQ(updated.raster.at(6, 6), kNodata);
    EXPECT_FLOAT_EQ(updated.raster.at(100, 90), 77.0F);
}

TEST_F(DemEditProject, UneditedDemWritesNoEditedEntry) {
    Scene scene;
    const std::string path = (std::filesystem::path(dir_) / "plain.psx").string();
    ProjectIO::save(scene.document, path);
    const std::shared_ptr<Document> loaded = ProjectIO::load(path);
    EXPECT_TRUE(loaded->workspace().chunks().front()->elevations().front().data->edited.empty());
}

}  // namespace
}  // namespace alphashape
