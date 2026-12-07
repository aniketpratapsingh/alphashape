// test_build_model_heightfield.cpp -- BuildModel with surface_type "height_field"
// and source_data "tie_points".
//
// Everything runs on synthetic geometry written straight into an unreferenced
// chunk (its local frame is the DEM plane frame), so the tests need no images.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

Document make_document() {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    return document;
}

double terrain(double x, double y) { return 2.0 + 0.5 * std::sin(0.3 * x) * std::cos(0.3 * y); }

/// Terrain sampled on a regular lattice; `step_at` (when finite) adds an 8 m
/// step for x >= step_at.
void fill_terrain(Chunk& chunk, double half, double spacing, double step_at = 1e30) {
    PointCloud& cloud = chunk.point_cloud();
    cloud.points.clear();
    for (double x = -half; x <= half + 1e-9; x += spacing) {
        for (double y = -half; y <= half + 1e-9; y += spacing) {
            const double z = terrain(x, y) + (x >= step_at ? 8.0 : 0.0);
            cloud.points.emplace_back(x, y, z);
        }
    }
}

Params model_params(const std::string& source, const std::string& surface, double resolution,
                    double spread) {
    Params params = make_params(builtin_registry().require("BuildModel"));
    params.set("source_data", ParamValue{source});
    params.set("surface_type", ParamValue{surface});
    params.set("height_field_resolution", ParamValue{resolution});
    params.set("max_height_spread", ParamValue{spread});
    return params;
}

void run_model(Document& document, Params& params) {
    run_task(builtin_registry(), document, "BuildModel", params);
}

}  // namespace

TEST(BuildModelHeightField, MatchesAerialDem) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    fill_terrain(chunk, 10.0, 0.1);

    Params dem = make_params(builtin_registry().require("BuildDem"));
    dem.set("source_data", ParamValue{std::string("point_cloud")});
    dem.set("interpolation", ParamValue{std::string("disabled")});
    dem.set("smoothing", ParamValue{std::string("none")});
    dem.set("resolution", ParamValue{0.5});
    run_task(builtin_registry(), document, "BuildDem", dem);
    const Elevation& elevation = chunk.elevation();
    ASSERT_FALSE(elevation.empty());

    Params params = model_params("point_cloud", "height_field", 0.5, 5.0);
    run_model(document, params);
    const Mesh& mesh = chunk.model();
    ASSERT_FALSE(mesh.faces.empty());

    std::size_t valid = 0;
    for (const float value : elevation.raster.data) {
        if (value != elevation.nodata) {
            ++valid;
        }
    }
    EXPECT_EQ(mesh.vertices.size(), valid);

    const RasterGrid& grid = elevation.raster.grid;
    double worst_truth = 0.0;
    for (const Eigen::Vector3d& v : mesh.vertices) {
        const Eigen::Vector2d pixel = grid.to_pixel(v.x(), v.y());
        const int col = static_cast<int>(std::floor(pixel.x()));
        const int row = static_cast<int>(std::floor(pixel.y()));
        ASSERT_TRUE(grid.contains_pixel(col, row));
        const float dem_height =
            elevation.raster.data[static_cast<std::size_t>(row) *
                                      static_cast<std::size_t>(grid.width) +
                                  static_cast<std::size_t>(col)];
        ASSERT_NE(dem_height, elevation.nodata);
        EXPECT_NEAR(v.z(), static_cast<double>(dem_height), 1e-5);
        worst_truth = std::max(worst_truth, std::abs(v.z() - terrain(v.x(), v.y())));
    }
    EXPECT_LT(worst_truth, 0.1);
}

TEST(BuildModelHeightField, SingleValued) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    // The 8 m step at x = 0.2 falls inside a 0.5 m cell, which must take the top.
    fill_terrain(chunk, 6.0, 0.1, 0.2);

    Params params = model_params("point_cloud", "height_field", 0.5, 0.5);
    run_model(document, params);
    const Mesh& mesh = chunk.model();
    ASSERT_FALSE(mesh.faces.empty());

    std::set<std::pair<long long, long long>> columns;
    for (const Eigen::Vector3d& v : mesh.vertices) {
        const auto key = std::make_pair(std::llround(v.x() * 1e6), std::llround(v.y() * 1e6));
        EXPECT_TRUE(columns.insert(key).second) << "two vertices over one XY position";
    }
    double projected_area = 0.0;
    for (const Eigen::Vector3i& f : mesh.faces) {
        const Eigen::Vector2d a = mesh.vertices[static_cast<std::size_t>(f[0])].head<2>();
        const Eigen::Vector2d b = mesh.vertices[static_cast<std::size_t>(f[1])].head<2>();
        const Eigen::Vector2d c = mesh.vertices[static_cast<std::size_t>(f[2])].head<2>();
        const Eigen::Vector2d ab = b - a;
        const Eigen::Vector2d ac = c - a;
        const double signed_area = 0.5 * (ab.x() * ac.y() - ab.y() * ac.x());
        EXPECT_GT(signed_area, 0.0) << "face not counter-clockwise seen from above";
        projected_area += signed_area;
    }
    // Non-overlapping footprints: the projected areas sum to at most the span of
    // the grid (a hole-free square of 12 m + one cell).
    EXPECT_LT(projected_area, 12.5 * 12.5);

    // The cell holding the step took its maximum, not the median.
    double top = -1e30;
    for (const Eigen::Vector3d& v : mesh.vertices) {
        if (std::abs(v.x() - 0.25) < 1e-6 && std::abs(v.y() - 0.25) < 1e-6) {
            top = v.z();
        }
    }
    EXPECT_GT(top, 9.0);
}

TEST(BuildModelTiePoints, MinimalCloud) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    // A sphere of radius 5 sampled by a Fibonacci spiral.
    const int count = 3000;
    const double golden = 3.14159265358979323846 * (3.0 - std::sqrt(5.0));
    for (int i = 0; i < count; ++i) {
        const double z = 1.0 - 2.0 * (static_cast<double>(i) + 0.5) / static_cast<double>(count);
        const double r = std::sqrt(1.0 - z * z);
        const double phi = golden * static_cast<double>(i);
        Track track;
        track.observations = {Observation{0, static_cast<std::uint32_t>(i)},
                              Observation{1, static_cast<std::uint32_t>(i)}};
        track.point = Eigen::Vector3d(5.0 * r * std::cos(phi), 5.0 * r * std::sin(phi), 5.0 * z);
        chunk.tie_points().tracks.push_back(std::move(track));
    }

    Params params = make_params(builtin_registry().require("BuildModel"));
    params.set("source_data", ParamValue{std::string("tie_points")});
    params.set("volume_resolution", ParamValue{std::int64_t{48}});
    params.set("face_count", ParamValue{std::string("custom")});
    params.set("face_count_custom", ParamValue{std::int64_t{1000000}});
    run_model(document, params);
    EXPECT_GT(chunk.model().faces.size(), 100U);
    EXPECT_GT(chunk.model().vertices.size(), 50U);
}

TEST(BuildModelTiePoints, HeightFieldFromTiePoints) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    for (int i = 0; i < 30; ++i) {
        for (int j = 0; j < 30; ++j) {
            Track track;
            track.observations = {Observation{0, 0}, Observation{1, 0}};
            const double x = static_cast<double>(i);
            const double y = static_cast<double>(j);
            track.point = Eigen::Vector3d(x + 0.5, y + 0.5, 1.0 + 0.1 * x);
            chunk.tie_points().tracks.push_back(std::move(track));
        }
    }
    Params params = model_params("tie_points", "height_field", 1.0, 0.5);
    run_model(document, params);
    EXPECT_EQ(chunk.model().faces.size(), 2U * 29U * 29U);
}

TEST(BuildModelHeightField, RejectsArbitraryOnlySources) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    // A vertical wall in the plane y = 0: it has no top surface to rasterise.
    PointCloud& cloud = chunk.point_cloud();
    for (double x = 0.0; x <= 10.0; x += 0.1) {
        for (double z = 0.0; z <= 10.0; z += 0.1) {
            cloud.points.emplace_back(x, 0.0, z);
        }
    }
    Params params = model_params("point_cloud", "height_field", 0.5, 0.5);
    EXPECT_THROW(run_model(document, params), ValueError);
    EXPECT_TRUE(chunk.model().empty());
}

TEST(BuildModelHeightField, RejectsEmptySourcesAndUnknownValues) {
    Document document = make_document();
    {
        Params params = model_params("point_cloud", "height_field", 0.0, 0.5);
        EXPECT_THROW(run_model(document, params), ValueError);
    }
    {
        Params params = model_params("tie_points", "height_field", 0.0, 0.5);
        EXPECT_THROW(run_model(document, params), ValueError);
    }
    {
        Params params = model_params("bogus", "height_field", 0.0, 0.5);
        EXPECT_THROW(run_model(document, params), ValueError);
    }
    {
        Params params = model_params("point_cloud", "bogus", 0.0, 0.5);
        EXPECT_THROW(run_model(document, params), ValueError);
    }
}

TEST(BuildModelHeightField, PerfLargeGrid) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    PointCloud& cloud = chunk.point_cloud();
    for (int i = 0; i < 480; ++i) {
        for (int j = 0; j < 360; ++j) {
            const double x = static_cast<double>(i) + 0.5;
            const double y = static_cast<double>(j) + 0.5;
            cloud.points.emplace_back(x, y, 3.0 + 0.2 * std::sin(0.05 * x) * std::cos(0.05 * y));
        }
    }
    Params params = model_params("point_cloud", "height_field", 1.0, 5.0);
    const auto start = std::chrono::steady_clock::now();
    run_model(document, params);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "height field 480x360: " << chunk.model().faces.size() << " faces in " << seconds
              << " s\n";
    EXPECT_EQ(chunk.model().faces.size(), 2U * 479U * 359U);
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(seconds, 2.0);
    }
}

}  // namespace alphashape
