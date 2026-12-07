// test_adaptive_cubes.cpp -- block-streamed marching cubes (BuildModel's
// ooc_tgv_mesh extraction mode).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <sys/resource.h>
#endif

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/algorithm/voxel_grid.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/mesh/adaptive_cubes.hpp"
#include "model/mesh/marching_tetrahedra.hpp"
#include "model/mesh/mesh.hpp"
#include "perf_gate.hpp"

namespace alphashape::meshing {
namespace {

GridSpec cube_grid(int n) {
    GridSpec spec;
    spec.voxel = 1.0;
    spec.nx = n;
    spec.ny = n;
    spec.nz = n;
    return spec;
}

/// Signed distance to a sphere: negative inside, positive outside.
FieldSampler sphere_sampler(const GridSpec& spec, const Eigen::Vector3d& centre, double radius) {
    return [spec, centre, radius](int x, int y, int z) {
        return static_cast<float>((spec.centre(x, y, z) - centre).norm() - radius);
    };
}

double total_area(const Mesh& mesh) {
    double area = 0.0;
    for (const Eigen::Vector3i& f : mesh.faces) {
        const Eigen::Vector3d& a = mesh.vertices[static_cast<std::size_t>(f[0])];
        const Eigen::Vector3d& b = mesh.vertices[static_cast<std::size_t>(f[1])];
        const Eigen::Vector3d& c = mesh.vertices[static_cast<std::size_t>(f[2])];
        area += 0.5 * (b - a).cross(c - a).norm();
    }
    return area;
}

/// True when every directed edge occurs once and its reverse occurs once.
bool is_watertight(const Mesh& mesh) {
    std::map<std::pair<int, int>, int> directed;
    for (const Eigen::Vector3i& f : mesh.faces) {
        for (int k = 0; k < 3; ++k) {
            ++directed[{f[k], f[(k + 1) % 3]}];
        }
    }
    for (const auto& [edge, count] : directed) {
        if (count != 1) {
            return false;
        }
        const auto reverse = directed.find({edge.second, edge.first});
        if (reverse == directed.end() || reverse->second != 1) {
            return false;
        }
    }
    return !directed.empty();
}

TEST(AdaptiveCubes, SphereAnalytic) {
    const GridSpec spec = cube_grid(48);
    const Eigen::Vector3d centre(24.0, 24.0, 24.0);
    const double radius = 15.3;
    AdaptiveCubesOptions options;
    options.block_cubes = 16;
    const Mesh mesh = adaptive_cubes_extract(spec, sphere_sampler(spec, centre, radius), {}, options);
    ASSERT_FALSE(mesh.faces.empty());
    double worst = 0.0;
    for (const Eigen::Vector3d& v : mesh.vertices) {
        worst = std::max(worst, std::abs((v - centre).norm() - radius));
    }
    EXPECT_LE(worst, 1.0);
    std::size_t inward = 0;
    for (const Eigen::Vector3i& f : mesh.faces) {
        const Eigen::Vector3d& a = mesh.vertices[static_cast<std::size_t>(f[0])];
        const Eigen::Vector3d& b = mesh.vertices[static_cast<std::size_t>(f[1])];
        const Eigen::Vector3d& c = mesh.vertices[static_cast<std::size_t>(f[2])];
        const Eigen::Vector3d normal = (b - a).cross(c - a);
        if (normal.dot((a + b + c) / 3.0 - centre) < 0.0) {
            ++inward;
        }
    }
    EXPECT_EQ(inward, 0U);
    const double expected = 4.0 * 3.14159265358979323846 * radius * radius;
    EXPECT_NEAR(total_area(mesh) / expected, 1.0, 0.05);
}

TEST(AdaptiveCubes, Watertight) {
    const GridSpec spec = cube_grid(40);
    const Eigen::Vector3d centre(20.1, 19.7, 20.3);
    AdaptiveCubesOptions options;
    options.block_cubes = 8;
    for (const double radius : {9.2, 13.7}) {
        const Mesh mesh =
            adaptive_cubes_extract(spec, sphere_sampler(spec, centre, radius), {}, options);
        EXPECT_TRUE(is_watertight(mesh)) << "radius " << radius;
    }
    // A coarser level stays watertight too.
    options.level = 1;
    const Mesh coarse = adaptive_cubes_extract(spec, sphere_sampler(spec, centre, 13.7), {}, options);
    EXPECT_TRUE(is_watertight(coarse));
    // Two separate blobs and a saddle-rich field stay closed.
    const FieldSampler blobs = [spec](int x, int y, int z) {
        const Eigen::Vector3d p = spec.centre(x, y, z);
        const double a = (p - Eigen::Vector3d(12.0, 20.0, 20.0)).norm() - 6.0;
        const double b = (p - Eigen::Vector3d(28.0, 20.0, 20.0)).norm() - 6.0;
        return static_cast<float>(std::min(a, b) + 0.3 * std::sin(0.9 * p.x()) * std::sin(0.8 * p.y()));
    };
    options.level = 0;
    EXPECT_TRUE(is_watertight(adaptive_cubes_extract(spec, blobs, {}, options)));
}

TEST(AdaptiveCubes, MatchesUniformOnPlane) {
    const GridSpec spec = cube_grid(64);
    VoxelGrid<float> grid(spec);
    const auto plane = [](const Eigen::Vector3d& p) {
        return p.z() - 31.3 + 0.25 * (p.x() - 32.0) / 64.0 - 0.125 * (p.y() - 32.0) / 64.0;
    };
    for (int z = 0; z < spec.nz; ++z) {
        for (int y = 0; y < spec.ny; ++y) {
            for (int x = 0; x < spec.nx; ++x) {
                grid.at(x, y, z) = static_cast<float>(plane(spec.centre(x, y, z)));
            }
        }
    }
    AdaptiveCubesOptions options;
    options.block_cubes = 16;
    const Mesh adaptive = adaptive_cubes_extract(grid, nullptr, options);
    const Mesh uniform = extract_isosurface(grid, 0.0F);
    ASSERT_FALSE(adaptive.faces.empty());
    for (const Eigen::Vector3d& v : adaptive.vertices) {
        EXPECT_NEAR(plane(v), 0.0, 1e-5);
    }
    const double area_uniform = total_area(uniform);
    EXPECT_NEAR(total_area(adaptive) / area_uniform, 1.0, 1e-5);
}

TEST(AdaptiveCubes, BlockSizeDoesNotChangeTheMesh) {
    const GridSpec spec = cube_grid(40);
    const FieldSampler field = sphere_sampler(spec, Eigen::Vector3d(19.0, 21.0, 20.0), 12.4);
    AdaptiveCubesOptions small;
    small.block_cubes = 7;
    AdaptiveCubesOptions large;
    large.block_cubes = 64;
    const Mesh a = adaptive_cubes_extract(spec, field, {}, small);
    const Mesh b = adaptive_cubes_extract(spec, field, {}, large);
    // The same surface, whatever the block order: same counts and same area.
    EXPECT_EQ(a.vertices.size(), b.vertices.size());
    EXPECT_EQ(a.faces.size(), b.faces.size());
    EXPECT_NEAR(total_area(a), total_area(b), 1e-6);
}

TEST(AdaptiveCubes, EmptyBlocksAreSkipped) {
    const GridSpec spec = cube_grid(64);
    AdaptiveCubesOptions options;
    options.block_cubes = 8;
    AdaptiveCubesStats stats;
    const Mesh mesh = adaptive_cubes_extract(
        spec, sphere_sampler(spec, Eigen::Vector3d(32.0, 32.0, 32.0), 6.0), {}, options, &stats);
    EXPECT_FALSE(mesh.faces.empty());
    EXPECT_GT(stats.blocks_total, stats.blocks_visited);
    EXPECT_GT(stats.blocks_visited, 0U);
    EXPECT_LE(stats.peak_block_bytes, std::size_t{9 * 9 * 9} * 5U);
}

TEST(AdaptiveCubes, MaskDropsUnsupportedCubes) {
    const GridSpec spec = cube_grid(32);
    const FieldSampler field = sphere_sampler(spec, Eigen::Vector3d(16.0, 16.0, 16.0), 9.0);
    AdaptiveCubesOptions options;
    options.block_cubes = 8;
    const Mesh full = adaptive_cubes_extract(spec, field, {}, options);
    const MaskSampler half = [](int x, int, int) { return x < 16; };
    const Mesh trimmed = adaptive_cubes_extract(spec, field, half, options);
    ASSERT_FALSE(trimmed.faces.empty());
    EXPECT_LT(trimmed.faces.size(), full.faces.size());
    for (const Eigen::Vector3d& v : trimmed.vertices) {
        EXPECT_LE(v.x(), 16.0);
    }
}

TEST(AdaptiveCubes, LevelCoarsensTheMesh) {
    const GridSpec spec = cube_grid(64);
    const FieldSampler field = sphere_sampler(spec, Eigen::Vector3d(32.0, 32.0, 32.0), 20.0);
    AdaptiveCubesOptions options;
    const Mesh fine = adaptive_cubes_extract(spec, field, {}, options);
    options.level = 2;
    const Mesh coarse = adaptive_cubes_extract(spec, field, {}, options);
    EXPECT_LT(coarse.faces.size() * 4U, fine.faces.size());
    for (const Eigen::Vector3d& v : coarse.vertices) {
        EXPECT_LE(std::abs((v - Eigen::Vector3d(32.0, 32.0, 32.0)).norm() - 20.0), 4.0);
    }
}

TEST(AdaptiveCubes, RejectsBadOptions) {
    const GridSpec spec = cube_grid(16);
    const FieldSampler field = sphere_sampler(spec, Eigen::Vector3d(8.0, 8.0, 8.0), 4.0);
    AdaptiveCubesOptions options;
    options.level = -1;
    EXPECT_THROW(adaptive_cubes_extract(spec, field, {}, options), ValueError);
    options.level = 0;
    options.block_cubes = 0;
    EXPECT_THROW(adaptive_cubes_extract(spec, field, {}, options), ValueError);
    options.block_cubes = 8;
    options.level = 6;  // 64-voxel cubes in a 16-voxel grid
    EXPECT_THROW(adaptive_cubes_extract(spec, field, {}, options), ValueError);
}

TEST(AdaptiveCubes, Sphere512MemoryAndAccuracy) {
    const GridSpec spec = cube_grid(512);
    const Eigen::Vector3d centre(256.0, 256.0, 256.0);
    const double radius = 200.0;
    AdaptiveCubesOptions options;
    options.block_cubes = 64;
    AdaptiveCubesStats stats;
    const auto start = std::chrono::steady_clock::now();
    const Mesh mesh =
        adaptive_cubes_extract(spec, sphere_sampler(spec, centre, radius), {}, options, &stats);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    ASSERT_FALSE(mesh.faces.empty());
    double worst = 0.0;
    for (const Eigen::Vector3d& v : mesh.vertices) {
        worst = std::max(worst, std::abs((v - centre).norm() - radius));
    }
    EXPECT_LE(worst, 1.0);
    const double expected = 4.0 * 3.14159265358979323846 * radius * radius;
    EXPECT_NEAR(total_area(mesh) / expected, 1.0, 0.02);
    // The block working set is a tiny fraction of the 512^3 float volume.
    EXPECT_LE(stats.peak_block_bytes, std::size_t{65 * 65 * 65} * 5U);
#ifndef _WIN32
    rusage usage{};
    ASSERT_EQ(getrusage(RUSAGE_SELF, &usage), 0);
#ifdef __APPLE__
    const double peak_mb = static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0);
#else
    const double peak_mb = static_cast<double>(usage.ru_maxrss) / 1024.0;
#endif
    std::cout << "[adaptive cubes 512] " << mesh.faces.size() << " faces, " << seconds
              << " s, peak RSS " << peak_mb << " MB\n";
    // A dense float volume alone would be 512 MB.
    EXPECT_LT(peak_mb, 1536.0);
#endif
    if (test::perf_asserts_enabled()) {
        EXPECT_LE(seconds, 90.0);
    }
}

}  // namespace
}  // namespace alphashape::meshing
