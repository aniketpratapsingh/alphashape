// test_build_model_bounds.cpp -- the reconstruction volume BuildModel meshes in.
//
// The volume is the chunk region when one is set, otherwise a robust extent of
// the source points. Everything runs on synthetic geometry written straight
// into a chunk, so the tests need no images.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "common/algorithm/mesh/build_model_task.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"

namespace alphashape {
namespace {

Document make_document() {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    return document;
}

double terrain(double x, double y) { return -75.0 + 1.0 * std::sin(0.2 * x) * std::cos(0.2 * y); }

/// Gently rolling terrain on a lattice over [-half, half]^2.
std::vector<Eigen::Vector3d> terrain_points(double half, double spacing) {
    std::vector<Eigen::Vector3d> points;
    for (double x = -half; x <= half + 1e-9; x += spacing) {
        for (double y = -half; y <= half + 1e-9; y += spacing) {
            points.emplace_back(x, y, terrain(x, y));
        }
    }
    return points;
}

/// A handful of points far above and below the terrain.
std::vector<Eigen::Vector3d> outlier_points() {
    return {{5.0, 5.0, -1960.0}, {-20.0, 3.0, -1900.0}, {30.0, -30.0, -40.0},
            {0.0, 0.0, 900.0},   {-45.0, 40.0, -1500.0}, {800.0, 700.0, -75.0}};
}

void set_tracks(Chunk& chunk, const std::vector<Eigen::Vector3d>& points) {
    chunk.tie_points().tracks.clear();
    for (const Eigen::Vector3d& p : points) {
        Track track;
        track.point = p;
        chunk.tie_points().tracks.push_back(track);
    }
}

void set_cloud(Chunk& chunk, const std::vector<Eigen::Vector3d>& points) {
    PointCloud& cloud = chunk.point_cloud();
    cloud.points = points;
    cloud.normals.assign(points.size(), Eigen::Vector3f(0.0F, 0.0F, 1.0F));
}

std::vector<Eigen::Vector3d> concat(std::vector<Eigen::Vector3d> a,
                                    const std::vector<Eigen::Vector3d>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

Mesh run_model(Document& document, const std::string& source) {
    Params params = make_params(builtin_registry().require("BuildModel"));
    params.set("source_data", ParamValue{source});
    params.set("volume_resolution", ParamValue{std::int64_t{64}});
    params.set("vertex_colors", ParamValue{false});
    params.set("vertex_confidence", ParamValue{false});
    run_task(builtin_registry(), document, "BuildModel", params);
    return document.active_chunk()->model();
}

}  // namespace

TEST(BuildModelBounds, OutlierTracksDoNotInflateTheVolume) {
    Document clean = make_document();
    Document dirty = make_document();
    const std::vector<Eigen::Vector3d> base = terrain_points(60.0, 1.0);
    set_tracks(*clean.active_chunk(), base);
    set_tracks(*dirty.active_chunk(), concat(base, outlier_points()));

    for (const char* source : {"depth_maps", "tie_points"}) {
        const auto a = build_model_bbox(*clean.active_chunk(), source);
        const auto b = build_model_bbox(*dirty.active_chunk(), source);
        const Eigen::Vector3d extent = a.second - a.first;
        EXPECT_LT((a.first - b.first).cwiseAbs().maxCoeff(), 0.03 * extent.maxCoeff()) << source;
        EXPECT_LT((a.second - b.second).cwiseAbs().maxCoeff(), 0.03 * extent.maxCoeff()) << source;
        // The terrain relief is ~2 m: the volume must not be thousands of metres tall.
        EXPECT_LT(b.second.z() - b.first.z(), 10.0) << source;
    }
}

TEST(BuildModelBounds, RegionIsTheVolume) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    set_tracks(chunk, concat(terrain_points(60.0, 1.0), outlier_points()));

    Region region;
    region.centre = Eigen::Vector3d(-3.4, 5.5, -77.3);
    region.size = Eigen::Vector3d(40.0, 20.0, 12.0);
    chunk.region() = region;
    for (const char* source : {"depth_maps", "tie_points", "point_cloud"}) {
        const auto box = build_model_bbox(chunk, source);
        EXPECT_NEAR((box.first - (region.centre - 0.5 * region.size)).norm(), 0.0, 1e-9) << source;
        EXPECT_NEAR((box.second - (region.centre + 0.5 * region.size)).norm(), 0.0, 1e-9)
            << source;
    }

    // An oriented region contributes the axis-aligned box around its corners.
    region.rotation = Eigen::AngleAxisd(M_PI / 4.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    chunk.region() = region;
    const auto rotated = build_model_bbox(chunk, "depth_maps");
    const double half_diag = 0.5 * (40.0 + 20.0) / std::sqrt(2.0);
    EXPECT_NEAR(rotated.second.x() - region.centre.x(), half_diag, 1e-9);
    EXPECT_NEAR(region.centre.y() - rotated.first.y(), half_diag, 1e-9);
    EXPECT_NEAR(rotated.second.z() - rotated.first.z(), 12.0, 1e-9);
}

TEST(BuildModelBounds, DegenerateRegionFallsBackToTheData) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    set_tracks(chunk, terrain_points(60.0, 1.0));
    const auto expected = build_model_bbox(chunk, "depth_maps");

    Region flat;
    flat.centre = Eigen::Vector3d(0.0, 0.0, -75.0);
    flat.size = Eigen::Vector3d(40.0, 0.0, 12.0);
    chunk.region() = flat;
    const auto box = build_model_bbox(chunk, "depth_maps");
    EXPECT_EQ(box.first, expected.first);
    EXPECT_EQ(box.second, expected.second);
}

TEST(BuildModelBounds, OutlierPointsDoNotChangeTheMesh) {
    Document clean = make_document();
    Document dirty = make_document();
    const std::vector<Eigen::Vector3d> base = terrain_points(60.0, 1.0);
    set_cloud(*clean.active_chunk(), base);
    set_cloud(*dirty.active_chunk(), concat(base, outlier_points()));

    const Mesh a = run_model(clean, "point_cloud");
    const Mesh b = run_model(dirty, "point_cloud");
    ASSERT_FALSE(a.faces.empty());
    ASSERT_FALSE(b.faces.empty());
    const double ratio = static_cast<double>(b.faces.size()) / static_cast<double>(a.faces.size());
    EXPECT_GT(ratio, 0.9);
    EXPECT_LT(ratio, 1.1);

    auto z_extent = [](const Mesh& mesh) {
        double lo = 1e300;
        double hi = -1e300;
        for (const Eigen::Vector3d& v : mesh.vertices) {
            lo = std::min(lo, v.z());
            hi = std::max(hi, v.z());
        }
        return std::make_pair(lo, hi);
    };
    const auto za = z_extent(a);
    const auto zb = z_extent(b);
    EXPECT_NEAR(za.first, zb.first, 3.0);
    EXPECT_NEAR(za.second, zb.second, 3.0);
}

TEST(BuildModelBounds, MeshIsCroppedToTheRegion) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    set_cloud(chunk, terrain_points(60.0, 1.0));

    Region region;
    region.centre = Eigen::Vector3d(0.0, 0.0, -75.0);
    region.size = Eigen::Vector3d(40.0, 40.0, 12.0);
    chunk.region() = region;

    const Mesh mesh = run_model(document, "point_cloud");
    ASSERT_FALSE(mesh.faces.empty());
    const Eigen::Vector3d lo = region.centre - 0.5 * region.size;
    const Eigen::Vector3d hi = region.centre + 0.5 * region.size;
    const double eps = 1e-6;
    for (const Eigen::Vector3d& v : mesh.vertices) {
        EXPECT_GE(v.x(), lo.x() - eps);
        EXPECT_LE(v.x(), hi.x() + eps);
        EXPECT_GE(v.y(), lo.y() - eps);
        EXPECT_LE(v.y(), hi.y() + eps);
        EXPECT_GE(v.z(), lo.z() - eps);
        EXPECT_LE(v.z(), hi.z() + eps);
    }
}

}  // namespace alphashape
