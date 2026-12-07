// SelectPointsByShapes on a georeferenced chunk: a polygon given in UTM must pick
// exactly the expected points of a chunk whose transform is not the identity.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/algorithm/point_cloud/select_task.hpp"
#include "common/core/chunk.hpp"
#include "common/core/shapes.hpp"
#include "model/geo/geodesy.hpp"

namespace alphashape {
namespace {

std::size_t count(const std::vector<std::uint8_t>& flags) {
    std::size_t n = 0;
    for (const std::uint8_t f : flags) {
        n += f != 0 ? 1U : 0U;
    }
    return n;
}

}  // namespace

TEST(PointSelectGeoref, UtmPolygonSelectsTheExpectedPoints) {
    Chunk chunk("geo");
    chunk.transform() = geo::enu_to_ecef(geo::Geodetic{9.2, 48.7, 300.0});

    // A 10 x 10 grid at 10 m spacing, offsets -45, -35, ..., 45 m, at local height 0.
    PointCloud& cloud = chunk.point_cloud();
    for (int iy = 0; iy < 10; ++iy) {
        for (int ix = 0; ix < 10; ++ix) {
            cloud.points.emplace_back(-45.0 + 10.0 * ix, -45.0 + 10.0 * iy, 0.0);
        }
    }

    const elevation::SurfaceFrame frame = elevation::SurfaceFrame::for_chunk(chunk, 32632);
    const Eigen::Vector3d origin = frame.to_plane(Eigen::Vector3d::Zero());

    // A 40 m square in UTM around the local origin: it holds the offsets -15, -5, 5, 15
    // on each axis (the nearest grid line is 5 m from the edge, far above the few
    // centimetres by which grid convergence turns local axes against UTM's).
    Shape square;
    square.id = 1;
    square.type = ShapeType::Polygon;
    square.layer = "utm";
    square.vertices = {Eigen::Vector3d(origin.x() - 20.0, origin.y() - 20.0, 0.0),
                       Eigen::Vector3d(origin.x() + 20.0, origin.y() - 20.0, 0.0),
                       Eigen::Vector3d(origin.x() + 20.0, origin.y() + 20.0, 0.0),
                       Eigen::Vector3d(origin.x() - 20.0, origin.y() + 20.0, 0.0)};
    square.attributes["EPSG"] = "32632";
    chunk.shapes().features.push_back(square);

    const std::vector<std::uint8_t> inside = select_points_by_shapes(chunk, "utm", true);
    ASSERT_EQ(inside.size(), cloud.points.size());
    EXPECT_EQ(count(inside), 16U);
    for (std::size_t i = 0; i < cloud.points.size(); ++i) {
        const Eigen::Vector3d& p = cloud.points[i];
        EXPECT_EQ(inside[i] != 0, std::abs(p.x()) < 20.0 && std::abs(p.y()) < 20.0) << i;
    }
    EXPECT_EQ(count(select_points_by_shapes(chunk, "utm", false)), 84U);

    // Altitude limits are in the shape CRS's vertical units: the ellipsoidal height of
    // the points is 300 m, not their local Z of 0.
    chunk.shapes().features[0].attributes["min_altitude"] = "299.5";
    chunk.shapes().features[0].attributes["max_altitude"] = "300.5";
    EXPECT_EQ(count(select_points_by_shapes(chunk, "utm", true)), 16U);
    chunk.shapes().features[0].attributes["min_altitude"] = "-1.0";
    chunk.shapes().features[0].attributes["max_altitude"] = "1.0";
    EXPECT_EQ(count(select_points_by_shapes(chunk, "utm", true)), 0U);

    // A shape without an EPSG stays in the chunk frame: a square of local offsets
    // selects the same 16 points.
    Shape local = square;
    local.id = 2;
    local.layer = "local";
    local.attributes.clear();
    local.vertices = {Eigen::Vector3d(-20.0, -20.0, 0.0), Eigen::Vector3d(20.0, -20.0, 0.0),
                      Eigen::Vector3d(20.0, 20.0, 0.0), Eigen::Vector3d(-20.0, 20.0, 0.0)};
    chunk.shapes().features.push_back(local);
    EXPECT_EQ(count(select_points_by_shapes(chunk, "local", true)), 16U);
}

TEST(PointSelectGeoref, EpsgOnAnUnreferencedChunkIsAnError) {
    Chunk chunk("local");
    chunk.point_cloud().points.emplace_back(0.0, 0.0, 0.0);
    Shape square;
    square.id = 1;
    square.type = ShapeType::Polygon;
    square.layer = "utm";
    square.vertices = {Eigen::Vector3d(-1.0, -1.0, 0.0), Eigen::Vector3d(1.0, -1.0, 0.0),
                       Eigen::Vector3d(1.0, 1.0, 0.0), Eigen::Vector3d(-1.0, 1.0, 0.0)};
    square.attributes["EPSG"] = "32632";
    chunk.shapes().features.push_back(square);
    EXPECT_THROW(select_points_by_shapes(chunk, "utm", true), ValueError);
}

}  // namespace alphashape
