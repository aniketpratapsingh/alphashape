// test_dem_sources.cpp -- BuildDem source selection: class filter, region and
// boundary clipping, the point-cloud surface, and the unchanged defaults.
//
// Everything runs on small synthetic clouds in an unreferenced (local-frame)
// chunk, where the plane frame is the chunk frame.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/algorithm/elevation/build_dem_task.hpp"
#include "common/algorithm/elevation/dem_builder.hpp"
#include "common/algorithm/elevation/dem_sources.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"

namespace alphashape {
namespace {

using elevation::DemOptions;
using elevation::Ring;

/// A gentle analytic surface used as the truth.
double surface_height(double x, double y) { return 3.0 + 0.05 * x + 0.02 * y + 0.4 * std::sin(0.2 * x); }

/// One unreferenced chunk (local frame) in a document.
struct Scene {
    Document document;

    Scene() {
        Chunk& made = document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(made.id());
    }
    Chunk& chunk() { return *document.active_chunk(); }
};

/// Lattice over [x0, x1] x [y0, y1] of the analytic surface, all of `cls`.
void add_lattice(Chunk& chunk, double x0, double x1, double y0, double y1, double spacing,
                 PointClass cls, double dz = 0.0) {
    PointCloud& cloud = chunk.point_cloud();
    const bool has_classes = cloud.classes.size() == cloud.points.size();
    if (!has_classes) {
        cloud.classes.assign(cloud.points.size(), class_index(PointClass::Unclassified));
    }
    for (double x = x0; x <= x1 + 1e-9; x += spacing) {
        for (double y = y0; y <= y1 + 1e-9; y += spacing) {
            cloud.points.emplace_back(x, y, surface_height(x, y) + dz);
            cloud.classes.push_back(class_index(cls));
        }
    }
}

DemOptions base_options(double resolution) {
    DemOptions options;
    options.source = "point_cloud";
    options.interpolation = "disabled";
    options.resolution = resolution;
    options.tgv = false;
    return options;
}

bool is_nodata(const Elevation& dem, int col, int row) {
    return dem.raster.at(col, row) == dem.nodata;
}

Shape polygon(const std::vector<Eigen::Vector2d>& vertices, const std::string& layer,
              std::int32_t id) {
    Shape shape;
    shape.id = id;
    shape.type = ShapeType::Polygon;
    shape.layer = layer;
    for (const Eigen::Vector2d& v : vertices) {
        shape.vertices.emplace_back(v.x(), v.y(), 0.0);
    }
    return shape;
}

TEST(DemSources, ClassesFilter) {
    Scene scene;
    add_lattice(scene.chunk(), 0.0, 10.0, 0.0, 10.0, 0.25, PointClass::Ground);
    // Canopy points over the same footprint, 8 m higher.
    add_lattice(scene.chunk(), 0.0, 10.0, 0.0, 10.0, 0.25, PointClass::HighVegetation, 8.0);

    DemOptions ground = base_options(1.0);
    ground.classes = {PointClass::Ground};
    const Elevation dem_ground = elevation::build_dem(scene.chunk(), ground);
    DemOptions canopy = base_options(1.0);
    canopy.classes = {PointClass::HighVegetation};
    const Elevation dem_canopy = elevation::build_dem(scene.chunk(), canopy);

    ASSERT_EQ(dem_ground.raster.grid, dem_canopy.raster.grid);
    int checked = 0;
    for (int row = 0; row < dem_ground.raster.grid.height; ++row) {
        for (int col = 0; col < dem_ground.raster.grid.width; ++col) {
            ASSERT_FALSE(is_nodata(dem_ground, col, row));
            const Eigen::Vector2d c = dem_ground.raster.grid.pixel_center(col, row);
            const double truth = surface_height(c.x(), c.y());
            EXPECT_NEAR(static_cast<double>(dem_ground.raster.at(col, row)), truth, 0.2);
            EXPECT_NEAR(static_cast<double>(dem_canopy.raster.at(col, row)) -
                            static_cast<double>(dem_ground.raster.at(col, row)),
                        8.0, 1e-3);
            ++checked;
        }
    }
    EXPECT_GE(checked, 100);

    // Names resolve case-insensitively and by index; duplicates collapse.
    const std::vector<PointClass> parsed =
        elevation::parse_class_names({"ground", "Ground", "2", "high vegetation"});
    ASSERT_EQ(parsed.size(), 2U);
    EXPECT_EQ(parsed[0], PointClass::Ground);
    EXPECT_EQ(parsed[1], PointClass::HighVegetation);
}

TEST(DemSources, RegionAndBoundaryClip) {
    Scene scene;
    add_lattice(scene.chunk(), 0.0, 20.0, 0.0, 20.0, 0.25, PointClass::Ground);

    // Region: an 8 x 8 window centred at (10, 10).
    DemOptions region = base_options(1.0);
    region.region = elevation::region_rect(10.0, 10.0, 8.0, 8.0);
    const Elevation dem_region = elevation::build_dem(scene.chunk(), region);
    EXPECT_EQ(dem_region.raster.grid.width, 8);
    EXPECT_EQ(dem_region.raster.grid.height, 8);
    EXPECT_NEAR(dem_region.raster.grid.origin_x, 6.0, 1e-9);
    EXPECT_NEAR(dem_region.raster.grid.origin_y, 14.0, 1e-9);
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 8; ++col) {
            EXPECT_FALSE(is_nodata(dem_region, col, row));
        }
    }

    // A region that is not cell aligned keeps only cells whose centre is inside.
    DemOptions offset = base_options(1.0);
    offset.region = elevation::region_rect(10.0, 10.0, 7.0, 7.0);
    const Elevation dem_offset = elevation::build_dem(scene.chunk(), offset);
    for (int row = 0; row < dem_offset.raster.grid.height; ++row) {
        for (int col = 0; col < dem_offset.raster.grid.width; ++col) {
            const Eigen::Vector2d c = dem_offset.raster.grid.pixel_center(col, row);
            const bool inside = c.x() >= 6.5 && c.x() <= 13.5 && c.y() >= 6.5 && c.y() <= 13.5;
            EXPECT_EQ(!is_nodata(dem_offset, col, row), inside)
                << "col " << col << " row " << row;
        }
    }

    // Boundary: a triangle (0,0)-(20,0)-(0,20) on layer "boundary"; another layer's
    // polygon is ignored.
    scene.chunk().shapes().features.push_back(
        polygon({{0.0, 0.0}, {20.0, 0.0}, {0.0, 20.0}}, "boundary", 1));
    scene.chunk().shapes().features.push_back(
        polygon({{5.0, 5.0}, {6.0, 5.0}, {6.0, 6.0}}, "other", 2));
    DemOptions boundary = base_options(1.0);
    boundary.clip_to_boundary = true;
    const Elevation dem_boundary = elevation::build_dem(scene.chunk(), boundary);
    int inside_cells = 0;
    for (int row = 0; row < dem_boundary.raster.grid.height; ++row) {
        for (int col = 0; col < dem_boundary.raster.grid.width; ++col) {
            const Eigen::Vector2d c = dem_boundary.raster.grid.pixel_center(col, row);
            const bool inside = c.x() + c.y() < 20.0;
            if (std::abs(c.x() + c.y() - 20.0) < 1e-9) {
                continue;  // exactly on the hypotenuse: either rule is legitimate
            }
            EXPECT_EQ(!is_nodata(dem_boundary, col, row), inside)
                << "col " << col << " row " << row;
            inside_cells += inside ? 1 : 0;
        }
    }
    EXPECT_EQ(inside_cells, 190);

    // A boundary layer with no polygon is an error, not a silent no-op.
    DemOptions missing = base_options(1.0);
    missing.clip_to_boundary = true;
    missing.boundary_layer = "nothing";
    EXPECT_THROW(elevation::build_dem(scene.chunk(), missing), ValueError);

    // Region and boundary combine (intersection): x in [0, 10], y in [0, 20].
    DemOptions both = base_options(1.0);
    both.clip_to_boundary = true;
    both.region = elevation::region_rect(5.0, 10.0, 10.0, 20.0);
    const Elevation dem_both = elevation::build_dem(scene.chunk(), both);
    EXPECT_EQ(dem_both.raster.grid.width, 10);
    EXPECT_EQ(dem_both.raster.grid.height, 20);
    EXPECT_FALSE(is_nodata(dem_both, 9, 19));  // cell centre (9.5, 0.5): inside both
    EXPECT_FALSE(is_nodata(dem_both, 0, 1));   // (0.5, 18.5): 19 < 20
    EXPECT_TRUE(is_nodata(dem_both, 9, 0));    // (9.5, 19.5): outside the triangle
}

TEST(DemSources, EvenOddRasterisationHonoursHoles) {
    RasterGrid grid;
    grid.width = 10;
    grid.height = 10;
    grid.origin_x = 0.0;
    grid.origin_y = 10.0;
    grid.pixel_size_x = 1.0;
    grid.pixel_size_y = 1.0;
    const Ring outer = {{0.0, 0.0}, {10.0, 0.0}, {10.0, 10.0}, {0.0, 10.0}};
    const Ring hole = {{3.0, 3.0}, {7.0, 3.0}, {7.0, 7.0}, {3.0, 7.0}};
    const std::vector<std::uint8_t> mask = elevation::rasterise_rings_even_odd(grid, {outer, hole});
    int inside = 0;
    for (int row = 0; row < 10; ++row) {
        for (int col = 0; col < 10; ++col) {
            const Eigen::Vector2d c = grid.pixel_center(col, row);
            const bool in_hole = c.x() > 3.0 && c.x() < 7.0 && c.y() > 3.0 && c.y() < 7.0;
            EXPECT_EQ(mask[static_cast<std::size_t>(row) * 10U + static_cast<std::size_t>(col)] != 0U,
                      !in_hole);
            inside += in_hole ? 0 : 1;
        }
    }
    EXPECT_EQ(inside, 100 - 16);
}

TEST(DemSources, PointCloudSurface) {
    Scene scene;
    add_lattice(scene.chunk(), 0.0, 30.0, 0.0, 30.0, 0.1, PointClass::Unclassified);

    DemOptions options = base_options(0.5);
    options.interpolation = "enabled";
    const Elevation dem = elevation::build_dem(scene.chunk(), options);
    EXPECT_EQ(dem.source, "point_cloud");
    int checked = 0;
    for (int row = 0; row < dem.raster.grid.height; ++row) {
        for (int col = 0; col < dem.raster.grid.width; ++col) {
            const Eigen::Vector2d c = dem.raster.grid.pixel_center(col, row);
            if (is_nodata(dem, col, row) || c.x() < 0.25 || c.x() > 29.75 || c.y() < 0.25 ||
                c.y() > 29.75) {
                continue;  // edge cells hold a sliver of the lattice
            }
            EXPECT_NEAR(static_cast<double>(dem.raster.at(col, row)),
                        surface_height(c.x(), c.y()), 0.05)
                << "col " << col << " row " << row;
            ++checked;
        }
    }
    EXPECT_GT(checked, 3000);
}

TEST(DemSources, EmptyClassSelectionThrows) {
    Scene scene;
    add_lattice(scene.chunk(), 0.0, 5.0, 0.0, 5.0, 0.25, PointClass::Ground);

    DemOptions water = base_options(1.0);
    water.classes = {PointClass::Water};
    EXPECT_THROW(elevation::build_dem(scene.chunk(), water), ValueError);

    // An unknown name lists the valid ones.
    try {
        elevation::parse_class_names({"Pavement"});
        FAIL() << "expected ValueError";
    } catch (const ValueError& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("Pavement"), std::string::npos);
        EXPECT_NE(message.find("Ground"), std::string::npos);
        EXPECT_NE(message.find("Manmade"), std::string::npos);
    }

    // A cloud without class data counts as Created: selecting Ground is empty.
    scene.chunk().point_cloud().classes.clear();
    DemOptions ground = base_options(1.0);
    ground.classes = {PointClass::Ground};
    EXPECT_THROW(elevation::build_dem(scene.chunk(), ground), ValueError);
    DemOptions created = base_options(1.0);
    created.classes = {PointClass::Created};
    EXPECT_NO_THROW(elevation::build_dem(scene.chunk(), created));

    // The class filter only exists for the point-cloud source (task level).
    Params params = make_params(builtin_registry().require("BuildDem"));
    params.set("source_data", ParamValue{std::string("model")});
    params.set("classes", ParamValue{std::vector<std::string>{"Ground"}});
    EXPECT_THROW(run_task(builtin_registry(), scene.document, "BuildDem", params), ValueError);
}

TEST(DemSources, DefaultsLeaveBuildDemUnchanged) {
    // The new options default to "no selection".
    const DemOptions defaults;
    EXPECT_TRUE(defaults.classes.empty());
    EXPECT_FALSE(defaults.region.has_value());
    EXPECT_FALSE(defaults.clip_to_boundary);

    Params params = make_params(builtin_registry().require("BuildDem"));
    EXPECT_TRUE(params.get_string_list("classes").empty());
    EXPECT_EQ(params.get_string("region"), "");
    EXPECT_FALSE(params.get_bool("clip_to_boundary"));
    EXPECT_EQ(params.get_string("boundary_layer"), "boundary");

    // A boundary-layer polygon exists but is not used unless asked: the output
    // matches a build without it, bit for bit, and covers the whole cloud.
    Scene scene;
    add_lattice(scene.chunk(), 0.0, 12.0, 0.0, 12.0, 0.2, PointClass::Ground);
    DemOptions plain = base_options(0.5);
    plain.interpolation = "enabled";
    const Elevation before = elevation::build_dem(scene.chunk(), plain);
    scene.chunk().shapes().features.push_back(
        polygon({{0.0, 0.0}, {3.0, 0.0}, {0.0, 3.0}}, "boundary", 1));
    const Elevation after = elevation::build_dem(scene.chunk(), plain);
    EXPECT_EQ(before.raster, after.raster);
    EXPECT_EQ(before.support, after.support);
    EXPECT_EQ(before.nodata, after.nodata);
    for (std::size_t i = 0; i < before.raster.data.size(); ++i) {
        ASSERT_NE(before.raster.data[i], before.nodata);
    }
}

}  // namespace
}  // namespace alphashape
