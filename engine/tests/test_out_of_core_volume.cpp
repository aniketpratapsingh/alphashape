// The brick-based out-of-core fusion volume: activity, block transfer, the
// histogram accumulation against the in-memory TV-L1 setup, stats, reopening and
// the memory bound of a 512^3 build.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/algorithm/voxel_grid.hpp"
#include "base/io/scratch_dir.hpp"
#include "base/platform/memory.hpp"
#include "base/utils/error.hpp"
#include "base/utils/rss_sampler.hpp"
#include "common/algorithm/mesh/brick_histogram.hpp"
#include "common/algorithm/mesh/out_of_core_volume.hpp"
#include "common/algorithm/mesh/tv_fusion.hpp"
#include "common/algorithm/stereo/depth_map_reader.hpp"
#include "common/core/chunk.hpp"
#include "common/core/depth_map_store.hpp"
#include "common/core/memory_budget.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::meshing {
namespace {

namespace fs = std::filesystem;

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr std::size_t kBins = static_cast<std::size_t>(kHistogramBins);

std::size_t u(int v) { return static_cast<std::size_t>(v); }

struct Pose {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    Eigen::Vector3d eye = Eigen::Vector3d::Zero();
};

Pose look_at(const Eigen::Vector3d& eye, const Eigen::Vector3d& target) {
    Eigen::Vector3d forward = (target - eye).normalized();
    Eigen::Vector3d up(0.0, 1.0, 0.0);
    if (std::abs(forward.dot(up)) > 0.99) {
        up = Eigen::Vector3d(0.0, 0.0, 1.0);
    }
    const Eigen::Vector3d right = forward.cross(up).normalized();
    const Eigen::Vector3d down = forward.cross(right);
    Pose pose;
    pose.R.row(0) = right;
    pose.R.row(1) = down;
    pose.R.row(2) = forward;
    pose.eye = eye;
    pose.t = -pose.R * eye;
    return pose;
}

/// A synthetic camera with its depth map.
struct SceneView {
    BrickCamera camera;
    DepthMap map;
};

enum class Shape { Sphere, Plane };

SceneView make_view(std::int32_t id, int size, double focal, const Pose& pose, Shape shape,
                    double radius, const Eigen::Vector3d& centre = Eigen::Vector3d::Zero()) {
    SceneView view;
    view.camera.camera_id = id;
    view.camera.calibration = Calibration::initial(CameraType::Frame, size, size, focal);
    view.camera.R = pose.R;
    view.camera.t = pose.t;
    view.map.camera_id = id;
    view.map.width = size;
    view.map.height = size;
    view.map.depths.assign(static_cast<std::size_t>(size) * static_cast<std::size_t>(size), -1.0F);
    const Eigen::Matrix3d world_from_camera = pose.R.transpose();
    for (int j = 0; j < size; ++j) {
        for (int i = 0; i < size; ++i) {
            const Eigen::Vector2d pixel(i + 0.5, j + 0.5);
            const Eigen::Vector3d direction =
                world_from_camera * view.camera.calibration.unproject(pixel);
            double hit = -1.0;
            if (shape == Shape::Sphere) {
                const Eigen::Vector3d offset = pose.eye - centre;
                const double b = offset.dot(direction);
                const double disc = b * b - (offset.squaredNorm() - radius * radius);
                if (disc >= 0.0) {
                    hit = -b - std::sqrt(disc);
                }
            } else if (direction.z() < -1e-9) {
                hit = pose.eye.z() / -direction.z();
            }
            if (hit > 1e-9) {
                view.map.depths[static_cast<std::size_t>(j) * static_cast<std::size_t>(size) +
                                static_cast<std::size_t>(i)] = static_cast<float>(hit);
            }
        }
    }
    return view;
}

std::vector<SceneView> ring_of_spheres(int count, int size, double focal, double radius) {
    std::vector<SceneView> views;
    for (int c = 0; c < count; ++c) {
        const double angle = 6.283185307179586 * c / count;
        const double lift = (c % 3 - 1) * 0.8;
        const Eigen::Vector3d eye(3.0 * std::cos(angle), lift, 3.0 * std::sin(angle));
        views.push_back(make_view(c, size, focal, look_at(eye, Eigen::Vector3d::Zero()),
                                  Shape::Sphere, radius));
    }
    return views;
}

std::vector<DepthMap> maps_of(const std::vector<SceneView>& views) {
    std::vector<DepthMap> maps;
    for (const SceneView& v : views) {
        maps.push_back(v.map);
    }
    return maps;
}

std::vector<BrickCamera> cameras_of(const std::vector<SceneView>& views) {
    std::vector<BrickCamera> cameras;
    for (const SceneView& v : views) {
        cameras.push_back(v.camera);
    }
    return cameras;
}

VolumeSpec cube_spec(int resolution, int brick, BrickLayout layout) {
    VolumeSpec spec;
    spec.bbox_min = Eigen::Vector3d(-1.0, -1.0, -1.0);
    spec.bbox_max = Eigen::Vector3d(1.0, 1.0, 1.0);
    spec.level_resolution = resolution;
    spec.brick = brick;
    spec.layout = layout;
    return spec;
}

TEST(OocVolume, ActivityMatchesSamples) {
    ScratchDir scratch({}, "ooc-activity");
    core::MemoryBudget budget(256 * kMiB, "ooc-test");
    OutOfCoreVolume volume =
        OutOfCoreVolume::create(cube_spec(128, 16, BrickLayout::Histogram), scratch, budget);
    ASSERT_EQ(volume.brick_edge(), 16);
    ASSERT_EQ(volume.brick_count(0).x, 8);

    // A camera straight above the plane z = 0 that sees the whole box.
    const SceneView view =
        make_view(0, 128, 64.0, look_at(Eigen::Vector3d(0, 0, 3), Eigen::Vector3d::Zero()),
                  Shape::Plane, 0.0);
    const std::vector<DepthMap> maps{view.map};
    const std::unique_ptr<DepthMapReader> reader = DepthMapReader::for_maps(maps);
    const BrickHistogramResult result = accumulate_brick_histograms(
        volume, *reader, {view.camera}, BrickHistogramOptions{});

    // The plane sits at voxel z = 64; its samples span z in [-3, +9] voxels
    // about it, i.e. bricks 3 and 4. One brick of dilation adds 2 and 5.
    EXPECT_EQ(result.occupied_bricks, 8U * 8U * 2U);
    EXPECT_EQ(result.active_bricks, 8U * 8U * 4U);
    for (int bz = 0; bz < 8; ++bz) {
        for (int by = 0; by < 8; ++by) {
            for (int bx = 0; bx < 8; ++bx) {
                const bool expected = bz >= 2 && bz <= 5;
                EXPECT_EQ(volume.brick_active(0, bx, by, bz), expected)
                    << bx << "," << by << "," << bz;
            }
        }
    }
}

TEST(OocVolume, BlockRoundTrip) {
    ScratchDir scratch({}, "ooc-blocks");
    // 64 KiB budget: only two 16 KiB bricks stay resident, so reads and writes
    // exercise eviction and reload constantly.
    core::MemoryBudget budget(64 * 1024, "ooc-tiny");
    VolumeSpec spec;
    spec.bbox_min = Eigen::Vector3d(0.0, 0.0, 0.0);
    spec.bbox_max = Eigen::Vector3d(1.0, 0.5, 0.7);
    spec.level_resolution = 100;
    spec.brick = 16;
    spec.levels = 2;
    OutOfCoreVolume volume = OutOfCoreVolume::create(spec, scratch, budget);
    const GridSpec grid = volume.grid(0);
    ASSERT_EQ(grid.nx, 100);
    ASSERT_EQ(grid.ny, 50);
    ASSERT_EQ(grid.nz, 70);
    EXPECT_EQ(volume.grid(1).nx, 50);
    EXPECT_NEAR(volume.grid(1).voxel, 2.0 * grid.voxel, 1e-12);

    std::vector<float> reference(grid.size(), 0.0F);
    std::mt19937 gen(12345);
    const auto draw = [&](int n) { return static_cast<int>(gen() % static_cast<unsigned>(n)); };
    const auto apply = [&](int x0, int y0, int z0, int nx, int ny, int nz) {
        std::vector<float> block(u(nx) * u(ny) * u(nz));
        for (float& v : block) {
            v = static_cast<float>(gen() % 4096U) / 8.0F;
        }
        volume.write_block(0, x0, y0, z0, nx, ny, nz, block);
        for (int z = 0; z < nz; ++z) {
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    reference[grid.index(x0 + x, y0 + y, z0 + z)] =
                        block[(u(z) * u(ny) + u(y)) * u(nx) + u(x)];
                }
            }
        }
    };
    // Lattice-end partial blocks: the last brick is 4 x 2 x 6 voxels.
    apply(96, 48, 64, 4, 2, 6);
    apply(0, 0, 0, 16, 16, 16);
    for (int i = 0; i < 40; ++i) {
        const int x0 = draw(90);
        const int y0 = draw(45);
        const int z0 = draw(60);
        const int nx = 1 + draw(std::min(40, 100 - x0));
        const int ny = 1 + draw(std::min(20, 50 - y0));
        const int nz = 1 + draw(std::min(30, 70 - z0));
        apply(x0, y0, z0, nx, ny, nz);
    }
    for (int i = 0; i < 40; ++i) {
        const int x0 = draw(95);
        const int y0 = draw(48);
        const int z0 = draw(66);
        const int nx = 1 + draw(100 - x0);
        const int ny = 1 + draw(50 - y0);
        const int nz = 1 + draw(70 - z0);
        const std::vector<float> got = volume.read_block(0, x0, y0, z0, nx, ny, nz);
        for (int z = 0; z < nz; ++z) {
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    ASSERT_EQ(got[(u(z) * u(ny) + u(y)) * u(nx) + u(x)],
                              reference[grid.index(x0 + x, y0 + y, z0 + z)]);
                }
            }
        }
    }
    EXPECT_EQ(volume.read_block(0, 0, 0, 0, 100, 50, 70), reference);

    // Level 1 is independent of level 0.
    const std::vector<float> level1(5U * 4U * 3U, 2.5F);
    volume.write_block(1, 45, 20, 30, 5, 4, 3, level1);
    EXPECT_EQ(volume.read_block(1, 45, 20, 30, 5, 4, 3), level1);
    EXPECT_EQ(volume.read_block(0, 45, 20, 30, 1, 1, 1).size(), 1U);

    EXPECT_THROW(volume.read_block(0, 90, 0, 0, 20, 1, 1), ValueError);
    EXPECT_THROW(volume.read_counts(0, 0, 0, 0, 1, 1, 1), ValueError);
    EXPECT_GT(volume.disk_bytes(), 0U);
}

/// Accumulate `views` through `reader` into a 128^3 brick volume and compare
/// EVERY voxel of the lattice with the in-memory TV-L1 histogram: inactive
/// bricks read as zero and must equal the in-memory zeros. Returns the result.
BrickHistogramResult expect_matches_in_memory(const std::vector<SceneView>& views,
                                              const std::vector<DepthMap>& maps,
                                              const DepthMapReader& reader, ScratchDir& scratch,
                                              core::MemoryBudget& budget,
                                              std::size_t* measured_out,
                                              const std::function<void(const OutOfCoreVolume&)>& inspect = {}) {
    std::vector<FusionView> fusion_views;
    for (std::size_t i = 0; i < views.size(); ++i) {
        FusionView fv;
        fv.map = &maps[i];
        fv.calibration = views[i].camera.calibration;
        fv.R = views[i].camera.R;
        fv.t = views[i].camera.t;
        fusion_views.push_back(fv);
    }
    TvFusionOptions options;
    options.max_resolution = 128;
    const Eigen::Vector3d lo(-1.0, -1.0, -1.0);
    const Eigen::Vector3d hi(1.0, 1.0, 1.0);
    const detail::TvFusionSetup reference = detail::tv_l1_fusion_setup(fusion_views, lo, hi, options);
    EXPECT_EQ(reference.bins, kHistogramBins);

    OutOfCoreVolume volume =
        OutOfCoreVolume::create(cube_spec(128, 32, BrickLayout::Histogram), scratch, budget);
    const BrickHistogramResult result =
        accumulate_brick_histograms(volume, reader, cameras_of(views), BrickHistogramOptions{});
    EXPECT_GE(result.active_bricks, result.occupied_bricks);
    const GridSpec grid = volume.grid(0);
    EXPECT_EQ(grid.nx, reference.grid.nx);
    EXPECT_EQ(grid.ny, reference.grid.ny);
    EXPECT_EQ(grid.nz, reference.grid.nz);
    const std::vector<std::uint32_t> counts =
        volume.read_counts(0, 0, 0, 0, grid.nx, grid.ny, grid.nz);
    std::size_t measured = 0;
    std::uint64_t in_front = 0;
    std::size_t mismatches = 0;
    for (std::size_t v = 0; v < grid.size(); ++v) {
        const std::uint32_t* c = &counts[v * kHistogramChannels];
        std::uint64_t total = 0;
        for (std::size_t k = 0; k < kBins; ++k) {
            total += c[k];
        }
        in_front += c[kBins];
        if (total == 0U) {
            for (std::size_t k = 0; k < kBins; ++k) {
                mismatches += reference.weights[v * kBins + k] != 0.0 ? 1U : 0U;
            }
            continue;
        }
        ++measured;
        const double inverse = 1.0 / static_cast<double>(total);
        for (std::size_t k = 0; k < kBins; ++k) {
            const double expected = reference.weights[v * kBins + k];
            mismatches += expected != static_cast<double>(c[k]) * inverse ? 1U : 0U;
        }
    }
    EXPECT_EQ(mismatches, 0U);
    EXPECT_GT(in_front, 0U) << "the free-space band must be counted";
    *measured_out = measured;
    if (inspect) {
        inspect(volume);
    }
    return result;
}

TEST(OocVolume, HistogramMatchesInMemory) {
    ScratchDir scratch({}, "ooc-hist");
    core::MemoryBudget budget(512 * kMiB, "ooc-test");
    const std::vector<SceneView> views = ring_of_spheres(6, 96, 200.0, 0.5);
    const std::vector<DepthMap> maps = maps_of(views);
    std::size_t measured = 0;
    const BrickHistogramResult result = expect_matches_in_memory(
        views, maps, *DepthMapReader::for_maps(maps), scratch, budget, &measured);
    EXPECT_GT(result.active_bricks, result.occupied_bricks);
    EXPECT_GT(measured, 1000U);

    // The same maps through a tiled store on disk.
    std::vector<DepthMapInfo> infos = DepthMapReader::for_maps(maps)->maps();
    for (DepthMapInfo& info : infos) {
        info.tile_size = 64;
        info.revision = 1;
    }
    const fs::path store_root = scratch.file("store/depth_maps.json").parent_path();
    DepthMapStore store = DepthMapStore::create(store_root, infos);
    for (const DepthMap& map : maps) {
        const DepthMapInfo* info = store.info(map.camera_id);
        ASSERT_NE(info, nullptr);
        for (int ty = 0; ty < info->tile_rows; ++ty) {
            for (int tx = 0; tx < info->tile_cols; ++tx) {
                DepthTile tile;
                const int x0 = tx * info->tile_size;
                const int y0 = ty * info->tile_size;
                tile.width = std::min(info->tile_size, map.width - x0);
                tile.height = std::min(info->tile_size, map.height - y0);
                for (int ly = 0; ly < tile.height; ++ly) {
                    for (int lx = 0; lx < tile.width; ++lx) {
                        tile.depth.push_back(
                            map.depths[u(y0 + ly) * u(map.width) + u(x0 + lx)]);
                    }
                }
                store.write_tile(map.camera_id, tx, ty, tile);
            }
        }
    }
    expect_matches_in_memory(views, maps, *DepthMapReader::for_store(store), scratch, budget,
                             &measured);
}

TEST(OocVolume, IsolatedBrickIsActiveAndMatches) {
    ScratchDir scratch({}, "ooc-isolated");
    core::MemoryBudget budget(256 * kMiB, "ooc-test");
    // One tiny sphere in a corner of the box and nothing else: its samples
    // occupy a brick far from any other sampled brick.
    const Eigen::Vector3d target(0.8, 0.8, 0.8);
    const Eigen::Vector3d dirs[3] = {Eigen::Vector3d(1, 0, 0), Eigen::Vector3d(0, 1, 0),
                                     Eigen::Vector3d(0, 0, 1)};
    std::vector<SceneView> views;
    for (int c = 0; c < 3; ++c) {
        const Pose pose = look_at(target - 2.5 * dirs[c], target);
        views.push_back(make_view(c, 64, 400.0, pose, Shape::Sphere, 0.06, target));
    }
    const std::vector<DepthMap> maps = maps_of(views);
    std::size_t measured = 0;
    // Voxel 115 of 128 lies in brick 3 on every axis.
    bool corner_active = false;
    const BrickHistogramResult result = expect_matches_in_memory(
        views, maps, *DepthMapReader::for_maps(maps), scratch, budget, &measured,
        [&](const OutOfCoreVolume& volume) { corner_active = volume.brick_active(0, 3, 3, 3); });
    EXPECT_GT(measured, 0U);
    EXPECT_TRUE(corner_active);
    EXPECT_EQ(result.occupied_bricks, 1U) << "a single sampled brick";
    EXPECT_EQ(result.active_bricks, 8U) << "that brick dilated by one in each direction";
}

TEST(OocVolume, StatsMatchField) {
    ScratchDir scratch({}, "ooc-stats");
    core::MemoryBudget budget(64 * 1024, "ooc-tiny");
    VolumeSpec spec = cube_spec(40, 16, BrickLayout::Field);
    OutOfCoreVolume volume = OutOfCoreVolume::create(spec, scratch, budget);
    const GridSpec grid = volume.grid(0);
    std::mt19937 gen(7);
    std::vector<float> field(grid.size());
    for (float& v : field) {
        v = static_cast<float>(static_cast<int>(gen() % 2001U) - 1000) / 16.0F;
    }
    volume.write_block(0, 0, 0, 0, grid.nx, grid.ny, grid.nz, field);
    volume.compute_brick_stats(0);
    const int e = volume.brick_edge();
    std::size_t visited = 0;
    volume.foreach_brick(0, [&](const BlockInfo& info) {
        float lo = std::numeric_limits<float>::infinity();
        float hi = -std::numeric_limits<float>::infinity();
        for (int z = info.z0; z < info.z0 + info.nz; ++z) {
            for (int y = info.y0; y < info.y0 + info.ny; ++y) {
                for (int x = info.x0; x < info.x0 + info.nx; ++x) {
                    lo = std::min(lo, field[grid.index(x, y, z)]);
                    hi = std::max(hi, field[grid.index(x, y, z)]);
                }
            }
        }
        const BrickStats stats = volume.brick_stats(0, info.bx, info.by, info.bz);
        EXPECT_TRUE(stats.valid);
        EXPECT_EQ(stats.min, lo);
        EXPECT_EQ(stats.max, hi);
        EXPECT_LE(info.nx, e);
        ++visited;
    });
    EXPECT_EQ(visited, volume.brick_count(0).total());

    // Writing a brick invalidates its stats.
    volume.write_block(0, 0, 0, 0, 1, 1, 1, std::vector<float>{3.0F});
    EXPECT_FALSE(volume.brick_stats(0, 0, 0, 0).valid);
}

TEST(OocVolume, ReopenAfterWrite) {
    ScratchDir scratch({}, "ooc-reopen");
    core::MemoryBudget budget(128 * kMiB, "ooc-test");
    VolumeSpec spec = cube_spec(50, 16, BrickLayout::Field);
    spec.iso = 0.25F;
    spec.levels = 2;
    fs::path root;
    std::vector<float> written;
    {
        OutOfCoreVolume volume = OutOfCoreVolume::create(spec, scratch, budget);
        root = volume.root();
        std::mt19937 gen(99);
        written.resize(20U * 30U * 25U);
        for (float& v : written) {
            v = static_cast<float>(gen() % 1000U) / 7.0F;
        }
        volume.write_block(0, 10, 5, 20, 20, 30, 25, written);
        volume.compute_brick_stats(0);
        volume.set_brick_active(1, 0, 0, 0, true);
        volume.set_brick_active(0, 3, 3, 3, true);
        volume.set_brick_active(0, 3, 3, 3, false);
    }
    // The file layout.
    EXPECT_TRUE(fs::exists(root / "brick_index.json"));
    EXPECT_TRUE(fs::exists(root / "occupancy_L0.bin"));
    std::ifstream brick(root / "L0" / "b_0_0_1.brk", std::ios::binary);
    char magic[4] = {};
    brick.read(magic, 4);
    EXPECT_EQ(std::string(magic, 4), "BRK1");

    OutOfCoreVolume reopened = OutOfCoreVolume::open(root, budget);
    EXPECT_EQ(reopened.spec().level_resolution, 50);
    EXPECT_EQ(reopened.spec().iso, 0.25F);
    EXPECT_EQ(reopened.spec().levels, 2);
    EXPECT_EQ(reopened.read_block(0, 10, 5, 20, 20, 30, 25), written);
    EXPECT_FALSE(reopened.brick_active(0, 3, 3, 3));
    EXPECT_TRUE(reopened.brick_active(1, 0, 0, 0));
    const BrickStats stats = reopened.brick_stats(0, 1, 0, 1);
    EXPECT_TRUE(stats.valid);
    EXPECT_LE(stats.min, stats.max);
    // Bricks the write did not touch are inactive and read as zeros.
    EXPECT_FALSE(reopened.brick_active(0, 3, 0, 0));
    EXPECT_EQ(reopened.read_block(0, 48, 0, 0, 2, 1, 1), (std::vector<float>{0.0F, 0.0F}));
    EXPECT_THROW(OutOfCoreVolume::open(root / "missing", budget), ProjectIOError);
}

TEST(OocVolume, CreationBounded) {
    ScratchDir scratch({}, "ooc-bounded");
    constexpr std::uint64_t kBudget = 600 * kMiB;
    core::MemoryBudget budget(kBudget, "ooc-600");
    const std::vector<SceneView> views = ring_of_spheres(12, 320, 450.0, 0.4);
    const std::vector<DepthMap> maps = maps_of(views);
    const std::unique_ptr<DepthMapReader> reader = DepthMapReader::for_maps(maps);

    const std::uint64_t baseline = platform::current_resident_set_bytes();
    base::RssSampler sampler(std::chrono::milliseconds(10), 65536);
    const auto started = std::chrono::steady_clock::now();
    OutOfCoreVolume volume =
        OutOfCoreVolume::create(cube_spec(512, 32, BrickLayout::Histogram), scratch, budget);
    const BrickHistogramResult result = accumulate_brick_histograms(
        volume, *reader, cameras_of(views), BrickHistogramOptions{});
    const std::uint64_t disk = volume.disk_bytes();
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    sampler.stop();
    const std::uint64_t growth = sampler.peak() > baseline ? sampler.peak() - baseline : 0;
    std::cout << "[ooc-volume] seconds=" << seconds << " rss_growth_mib=" << growth / kMiB
              << " active_bricks=" << result.active_bricks << " of "
              << volume.brick_count(0).total() << " disk_mib=" << disk / kMiB << std::endl;
    EXPECT_LE(growth, 600 * kMiB);
    EXPECT_GT(result.active_bricks, 0U);
    EXPECT_GT(disk, 0U);
    EXPECT_LE(budget.in_use(), kBudget);
}

}  // namespace
}  // namespace alphashape::meshing
