// ColorizeModel from an orthomosaic that lives in a projected CRS: the vertices
// must go through the chunk transform into that CRS, not be looked up with their
// chunk-local coordinates.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/algorithm/mesh/colorize.hpp"
#include "common/algorithm/mesh/colorize_task.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "model/geo/geodesy.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape {
namespace {

constexpr int kEpsg = 32632;
constexpr double kCell = 0.1;
constexpr int kCells = 400;

/// A 20 m x 20 m grid of vertices in local ENU metres, 1 m above the origin,
/// facing the sky.
Mesh sky_facing_plane() {
    Mesh mesh;
    const int n = 20;
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            mesh.vertices.emplace_back(-10.0 + i, -10.0 + j, 1.0);
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const int v00 = j * (n + 1) + i;
            const int v10 = v00 + 1;
            const int v01 = v00 + n + 1;
            const int v11 = v01 + 1;
            mesh.faces.emplace_back(v00, v10, v01);
            mesh.faces.emplace_back(v10, v11, v01);
        }
    }
    return mesh;
}

/// RGB orthomosaic in UTM 32N centred on the plane position of the local origin:
/// red follows the easting offset, green the northing offset (5 levels / metre).
Orthomosaic utm_orthomosaic(const Eigen::Vector3d& origin_plane) {
    Orthomosaic ortho;
    ortho.crs.epsg = kEpsg;
    ortho.raster.channels = 4;
    ortho.raster.grid.width = kCells;
    ortho.raster.grid.height = kCells;
    ortho.raster.grid.origin_x = origin_plane.x() - 0.5 * kCells * kCell;
    ortho.raster.grid.origin_y = origin_plane.y() + 0.5 * kCells * kCell;
    ortho.raster.grid.pixel_size_x = kCell;
    ortho.raster.grid.pixel_size_y = kCell;
    ortho.raster.data.assign(static_cast<std::size_t>(kCells) * kCells * 4U, 0);
    for (int row = 0; row < kCells; ++row) {
        for (int col = 0; col < kCells; ++col) {
            const Eigen::Vector2d centre = ortho.raster.grid.pixel_center(col, row);
            ortho.raster.at(col, row, 0) = static_cast<std::uint8_t>(
                std::lround(127.5 + 5.0 * (centre.x() - origin_plane.x())));
            ortho.raster.at(col, row, 1) = static_cast<std::uint8_t>(
                std::lround(127.5 + 5.0 * (centre.y() - origin_plane.y())));
            ortho.raster.at(col, row, 2) = 44;
            ortho.raster.at(col, row, 3) = 255;
        }
    }
    return ortho;
}

Chunk georeferenced_chunk() {
    Chunk chunk("geo");
    chunk.transform() = geo::enu_to_ecef(geo::Geodetic{9.2, 48.7, 300.0});
    return chunk;
}

}  // namespace

TEST(ColorizeModel, OrthomosaicUsesItsCrs) {
    const Chunk chunk = georeferenced_chunk();
    const elevation::SurfaceFrame frame = elevation::SurfaceFrame::for_chunk(chunk, kEpsg);
    ASSERT_FALSE(frame.is_local());
    const Eigen::Vector3d origin_plane = frame.to_plane(Eigen::Vector3d::Zero());
    // The plane coordinates are nowhere near the local ones.
    ASSERT_GT(std::abs(origin_plane.x()), 1.0e5);

    const Orthomosaic ortho = utm_orthomosaic(origin_plane);
    const Mesh mesh = sky_facing_plane();
    const elevation::SurfaceFrame ortho_frame = elevation::for_options(chunk, ortho.crs);
    const colorize::VertexColours result =
        colorize::colorize_from_orthomosaic(mesh, ortho, ortho_frame);

    ASSERT_EQ(result.reached_count, mesh.vertices.size());
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        const Eigen::Vector3d plane = ortho_frame.to_plane(mesh.vertices[i]);
        EXPECT_NEAR(result.colours[i * 3], 127.5 + 5.0 * (plane.x() - origin_plane.x()), 1.5);
        EXPECT_NEAR(result.colours[i * 3 + 1], 127.5 + 5.0 * (plane.y() - origin_plane.y()), 1.5);
        EXPECT_EQ(result.colours[i * 3 + 2], 44);
    }
}

TEST(ColorizeModelTask, OrthomosaicSourceConvertsThroughTheChunkTransform) {
    Document document;
    Chunk* chunk = &document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk->id());
    chunk->transform() = geo::enu_to_ecef(geo::Geodetic{9.2, 48.7, 300.0});
    chunk->model() = sky_facing_plane();

    const elevation::SurfaceFrame frame = elevation::SurfaceFrame::for_chunk(*chunk, kEpsg);
    const Eigen::Vector3d origin_plane = frame.to_plane(Eigen::Vector3d::Zero());
    chunk->orthomosaic() = utm_orthomosaic(origin_plane);

    Params params = make_params(builtin_registry().require("ColorizeModel"));
    params.set("source_data", ParamValue{std::string("orthomosaic")});
    run_task(builtin_registry(), document, "ColorizeModel", params);

    const Mesh& mesh = chunk->model();
    ASSERT_EQ(mesh.colours.size(), mesh.vertices.size() * 3);
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        const Eigen::Vector3d plane = frame.to_plane(mesh.vertices[i]);
        EXPECT_NEAR(mesh.colours[i * 3], 127.5 + 5.0 * (plane.x() - origin_plane.x()), 1.5);
        EXPECT_NEAR(mesh.colours[i * 3 + 1], 127.5 + 5.0 * (plane.y() - origin_plane.y()), 1.5);
        EXPECT_EQ(mesh.colours[i * 3 + 2], 44);
    }
}

}  // namespace alphashape
