#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "model/geo/geodesy.hpp"

using namespace alphashape;

// A georeferenced chunk (non-identity local -> ECEF transform) with an orthomosaic in
// UTM 32N. The colour is a linear function of the plane position, so a point only gets
// the right colour when it is first carried from the chunk frame into the ortho's CRS.
TEST(ColorizePointCloud, OrthoSourceInGeoreferencedChunk) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    const geo::Geodetic origin{9.2, 48.7, 300.0};
    chunk.transform() = geo::enu_to_ecef(origin);
    chunk.crs().epsg = 4326;

    const elevation::SurfaceFrame frame = elevation::SurfaceFrame::for_chunk(chunk, 25832);
    ASSERT_FALSE(frame.is_local());
    const Eigen::Vector3d centre = frame.to_plane(Eigen::Vector3d::Zero());

    Orthomosaic& ortho = chunk.orthomosaic();
    ortho.set_epsg(25832);
    GeoRaster<std::uint8_t>& raster = ortho.raster;
    raster.grid.width = 60;
    raster.grid.height = 60;
    raster.grid.pixel_size_x = 5.0;
    raster.grid.pixel_size_y = 5.0;
    raster.grid.origin_x = centre.x() - 150.0;
    raster.grid.origin_y = centre.y() + 150.0;
    raster.channels = 4;
    raster.data.assign(60U * 60U * 4U, 255);
    const auto red_at = [&](double e) { return 128.0 + 0.5 * (e - centre.x()); };
    const auto green_at = [&](double n) { return 128.0 + 0.5 * (n - centre.y()); };
    for (int row = 0; row < 60; ++row) {
        for (int col = 0; col < 60; ++col) {
            const Eigen::Vector2d p = raster.grid.pixel_center(col, row);
            raster.at(col, row, 0) = static_cast<std::uint8_t>(std::lround(red_at(p.x())));
            raster.at(col, row, 1) = static_cast<std::uint8_t>(std::lround(green_at(p.y())));
            raster.at(col, row, 2) = 40;
        }
    }

    PointCloud cloud;
    for (int y = -60; y <= 60; y += 20) {
        for (int x = -60; x <= 60; x += 20) {
            cloud.points.emplace_back(x, y, 5.0);
        }
    }
    chunk.point_cloud() = cloud;

    Params params = make_params(builtin_registry().require("ColorizePointCloud"));
    params.set("source_data", std::string("orthomosaic"));
    run_task(builtin_registry(), document, "ColorizePointCloud", params);

    const PointCloud& out = chunk.point_cloud();
    ASSERT_EQ(out.colours.size(), cloud.points.size() * 3);
    for (std::size_t i = 0; i < cloud.points.size(); ++i) {
        const Eigen::Vector3d plane = frame.to_plane(cloud.points[i]);
        EXPECT_NEAR(static_cast<double>(out.colours[i * 3]), red_at(plane.x()), 1.5) << i;
        EXPECT_NEAR(static_cast<double>(out.colours[i * 3 + 1]), green_at(plane.y()), 1.5) << i;
        EXPECT_EQ(out.colours[i * 3 + 2], 40) << i;
    }
}
