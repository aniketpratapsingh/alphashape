// Streaming primal-dual sweeps over the out-of-core fusion volume: the TV sweep
// against the in-memory TV-L1 solver, determinism, slab-height invariance, the
// second-order behaviour of TGV on a ramp, and the memory bound of a 256^3 run.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/algorithm/voxel_grid.hpp"
#include "base/io/scratch_dir.hpp"
#include "base/platform/memory.hpp"
#include "base/utils/rss_sampler.hpp"
#include "common/algorithm/mesh/brick_histogram.hpp"
#include "common/algorithm/mesh/histogram_ray.hpp"
#include "common/algorithm/mesh/out_of_core_volume.hpp"
#include "common/algorithm/mesh/tv_fusion.hpp"
#include "common/algorithm/mesh/volume_sweep.hpp"
#include "common/algorithm/stereo/depth_map_reader.hpp"
#include "common/core/chunk.hpp"
#include "common/core/memory_budget.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::meshing {
namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;

std::size_t sz(int v) { return static_cast<std::size_t>(v); }

struct Pose {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    Eigen::Vector3d eye = Eigen::Vector3d::Zero();
};

Pose look_at(const Eigen::Vector3d& eye, const Eigen::Vector3d& target) {
    const Eigen::Vector3d forward = (target - eye).normalized();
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

struct SceneView {
    BrickCamera camera;
    DepthMap map;
};

SceneView sphere_view(std::int32_t id, int size, double focal, const Pose& pose, double radius) {
    SceneView view;
    view.camera.camera_id = id;
    view.camera.calibration = Calibration::initial(CameraType::Frame, size, size, focal);
    view.camera.R = pose.R;
    view.camera.t = pose.t;
    view.map.camera_id = id;
    view.map.width = size;
    view.map.height = size;
    view.map.depths.assign(sz(size) * sz(size), -1.0F);
    const Eigen::Matrix3d world_from_camera = pose.R.transpose();
    for (int j = 0; j < size; ++j) {
        for (int i = 0; i < size; ++i) {
            const Eigen::Vector2d pixel(i + 0.5, j + 0.5);
            const Eigen::Vector3d direction =
                world_from_camera * view.camera.calibration.unproject(pixel);
            const double b = pose.eye.dot(direction);
            const double disc = b * b - (pose.eye.squaredNorm() - radius * radius);
            if (disc >= 0.0) {
                const double hit = -b - std::sqrt(disc);
                if (hit > 1e-9) {
                    view.map.depths[sz(j) * sz(size) + sz(i)] = static_cast<float>(hit);
                }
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
        views.push_back(
            sphere_view(c, size, focal, look_at(eye, Eigen::Vector3d::Zero()), radius));
    }
    return views;
}

VolumeSpec cube_spec(int resolution, int brick) {
    VolumeSpec spec;
    spec.bbox_min = Eigen::Vector3d(-1.0, -1.0, -1.0);
    spec.bbox_max = Eigen::Vector3d(1.0, 1.0, 1.0);
    spec.level_resolution = resolution;
    spec.brick = brick;
    spec.layout = BrickLayout::Histogram;
    return spec;
}

/// Accumulate a ring of sphere depth maps into a Histogram volume.
OutOfCoreVolume sphere_histogram(int resolution, int brick, int cameras, int image, double focal,
                                 ScratchDir& scratch, core::MemoryBudget& budget) {
    const std::vector<SceneView> views = ring_of_spheres(cameras, image, focal, 0.4);
    std::vector<DepthMap> maps;
    std::vector<BrickCamera> brick_cameras;
    for (const SceneView& v : views) {
        maps.push_back(v.map);
        brick_cameras.push_back(v.camera);
    }
    const std::unique_ptr<DepthMapReader> reader = DepthMapReader::for_maps(maps);
    OutOfCoreVolume volume =
        OutOfCoreVolume::create(cube_spec(resolution, brick), scratch, budget);
    accumulate_brick_histograms(volume, *reader, brick_cameras, BrickHistogramOptions{});
    return volume;
}

void activate_every_brick(OutOfCoreVolume& volume) {
    const VolumeDims bc = volume.brick_count(0);
    for (int bz = 0; bz < bc.z; ++bz) {
        for (int by = 0; by < bc.y; ++by) {
            for (int bx = 0; bx < bc.x; ++bx) {
                volume.set_brick_active(0, bx, by, bz, true);
            }
        }
    }
}

/// The dense TV-L1 setup the in-memory solver would build from the histograms
/// held by `volume`, with the initial field of make_sweep_volume (weighted
/// median where measured, `unmeasured` elsewhere), so the two solvers start
/// from the same state.
detail::TvFusionSetup dense_setup(const OutOfCoreVolume& volume, float unmeasured) {
    detail::TvFusionSetup setup;
    setup.grid = volume.grid(0);
    setup.bins = kHistogramBins;
    for (int k = 0; k < kHistogramBins; ++k) {
        setup.centres.push_back(detail::histogram_bin_centre(k, kHistogramBins));
    }
    const std::size_t voxels = setup.grid.size();
    setup.weights.assign(voxels * sz(kHistogramBins), 0.0);
    setup.observed.assign(voxels, 0U);
    setup.initial_field.assign(voxels, unmeasured);
    volume.foreach_brick(0, [&](const BlockInfo& b) {
        const std::vector<std::uint32_t> counts =
            volume.read_words(0, b.x0, b.y0, b.z0, b.nx, b.ny, b.nz, 0, kHistogramChannels);
        for (int z = 0; z < b.nz; ++z) {
            for (int y = 0; y < b.ny; ++y) {
                for (int x = 0; x < b.nx; ++x) {
                    const std::uint32_t* c =
                        &counts[((sz(z) * sz(b.ny) + sz(y)) * sz(b.nx) + sz(x)) *
                                sz(kHistogramChannels)];
                    std::uint64_t total = 0;
                    for (int k = 0; k < kHistogramBins; ++k) {
                        total += c[k];
                    }
                    if (total == 0U) {
                        continue;
                    }
                    const std::size_t at = setup.grid.index(b.x0 + x, b.y0 + y, b.z0 + z);
                    const double inverse = 1.0 / static_cast<double>(total);
                    std::uint64_t cumulative = 0;
                    bool found = false;
                    for (int k = 0; k < kHistogramBins; ++k) {
                        cumulative += c[k];
                        setup.weights[at * sz(kHistogramBins) + sz(k)] =
                            static_cast<double>(c[k]) * inverse;
                        if (!found && cumulative * 2U >= total) {
                            setup.initial_field[at] = static_cast<float>(setup.centres[sz(k)]);
                            found = true;
                        }
                    }
                }
            }
        }
    });
    return setup;
}

/// Total variation plus data energy of a dense field (every voxel active), with
/// the histograms read brick by brick from `volume`.
double dense_tv_energy(const OutOfCoreVolume& volume, const std::vector<float>& u,
                       double lambda) {
    const GridSpec g = volume.grid(0);
    double variation = 0.0;
    for (int z = 0; z < g.nz; ++z) {
        for (int y = 0; y < g.ny; ++y) {
            for (int x = 0; x < g.nx; ++x) {
                const std::size_t i = g.index(x, y, z);
                const double here = static_cast<double>(u[i]);
                const double dx = x + 1 < g.nx ? static_cast<double>(u[i + 1U]) - here : 0.0;
                const double dy = y + 1 < g.ny ? static_cast<double>(u[i + sz(g.nx)]) - here : 0.0;
                const double dz =
                    z + 1 < g.nz ? static_cast<double>(u[i + sz(g.nx) * sz(g.ny)]) - here : 0.0;
                variation += std::sqrt(dx * dx + dy * dy + dz * dz);
            }
        }
    }
    double data = 0.0;
    volume.foreach_brick(0, [&](const BlockInfo& b) {
        const std::vector<std::uint32_t> counts =
            volume.read_words(0, b.x0, b.y0, b.z0, b.nx, b.ny, b.nz, 0, kHistogramChannels);
        for (int z = 0; z < b.nz; ++z) {
            for (int y = 0; y < b.ny; ++y) {
                for (int x = 0; x < b.nx; ++x) {
                    const std::uint32_t* c =
                        &counts[((sz(z) * sz(b.ny) + sz(y)) * sz(b.nx) + sz(x)) *
                                sz(kHistogramChannels)];
                    std::uint64_t total = 0;
                    for (int k = 0; k < kHistogramBins; ++k) {
                        total += c[k];
                    }
                    if (total == 0U) {
                        continue;
                    }
                    const double here = static_cast<double>(u[g.index(b.x0 + x, b.y0 + y, b.z0 + z)]);
                    const double inverse = 1.0 / static_cast<double>(total);
                    for (int k = 0; k < kHistogramBins; ++k) {
                        data += static_cast<double>(c[k]) * inverse *
                                std::abs(here - detail::histogram_bin_centre(k, kHistogramBins));
                    }
                }
            }
        }
    });
    return variation + lambda * data;
}

TEST(OocSweep, TvMatchesInMemory) {
    ScratchDir hist_scratch({}, "sweep-hist");
    ScratchDir sweep_scratch({}, "sweep-state");
    core::MemoryBudget budget(512 * kMiB, "sweep-test");
    OutOfCoreVolume histogram = sphere_histogram(128, 32, 8, 160, 200.0, hist_scratch, budget);
    const std::size_t measured_bricks = histogram.active_brick_count(0);
    const VolumeDims bc = histogram.brick_count(0);
    std::vector<std::uint8_t> was_active(bc.total(), 0U);
    for (int bz = 0; bz < bc.z; ++bz) {
        for (int by = 0; by < bc.y; ++by) {
            for (int bx = 0; bx < bc.x; ++bx) {
                was_active[histogram.brick_linear(0, bx, by, bz)] =
                    histogram.brick_active(0, bx, by, bz) ? 1U : 0U;
            }
        }
    }
    ASSERT_GT(measured_bricks, 0U);
    // The in-memory solver iterates the whole lattice, so activate every brick:
    // the streaming solver then sees the same grid boundary, and an inactive
    // neighbour (which it treats as outside the lattice) cannot differ from it.
    activate_every_brick(histogram);

    constexpr double kLambda = 1.0;
    constexpr int kIterations = 50;
    OutOfCoreVolume state =
        make_sweep_volume(histogram, 0, SweepFunctional::TV, sweep_scratch, budget);
    run_sweeps(state, 0, SweepFunctional::TV, kIterations, kLambda);
    const std::vector<float> streamed = read_sweep_field(state, 0);

    TvFusionOptions options;
    options.iterations = kIterations;
    options.lambda = kLambda;
    detail::TvFusionSetup setup = dense_setup(state, 1.0F);
    const VolumeResult dense = detail::tv_l1_fusion_solve(std::move(setup), options);
    ASSERT_EQ(dense.field.data.size(), streamed.size());

    float lo = std::numeric_limits<float>::max();
    float hi = std::numeric_limits<float>::lowest();
    double worst = 0.0;
    for (std::size_t i = 0; i < streamed.size(); ++i) {
        lo = std::min(lo, dense.field.data[i]);
        hi = std::max(hi, dense.field.data[i]);
        worst = std::max(worst, std::abs(static_cast<double>(streamed[i]) -
                                         static_cast<double>(dense.field.data[i])));
    }
    const double range = static_cast<double>(hi) - static_cast<double>(lo);
    std::cout << "[ooc-sweep-match] max_abs_diff=" << worst << " u_range=" << range
              << " relative=" << worst / range << std::endl;
    ASSERT_GT(range, 1.0);
    EXPECT_LE(worst, 1e-5 * range);

    // The iso-surface sits inside the bricks the histogram accumulation marked.
    const GridSpec grid = state.grid(0);
    std::size_t crossings = 0;
    std::size_t outside = 0;
    for (int z = 0; z + 1 < grid.nz; ++z) {
        for (int y = 0; y + 1 < grid.ny; ++y) {
            for (int x = 0; x + 1 < grid.nx; ++x) {
                const float here = streamed[grid.index(x, y, z)];
                const bool crosses = (here < 0.0F) != (streamed[grid.index(x + 1, y, z)] < 0.0F) ||
                                     (here < 0.0F) != (streamed[grid.index(x, y + 1, z)] < 0.0F) ||
                                     (here < 0.0F) != (streamed[grid.index(x, y, z + 1)] < 0.0F);
                if (!crosses) {
                    continue;
                }
                ++crossings;
                if (was_active[histogram.brick_linear(0, x / 32, y / 32, z / 32)] == 0U) {
                    ++outside;
                }
            }
        }
    }
    EXPECT_GT(crossings, 0U);
    EXPECT_EQ(outside, 0U);
}

/// Activate every brick next to an active one (26-neighbourhood).
void dilate_active_bricks(OutOfCoreVolume& volume) {
    const VolumeDims bc = volume.brick_count(0);
    std::vector<std::uint8_t> before(bc.total(), 0U);
    for (int bz = 0; bz < bc.z; ++bz) {
        for (int by = 0; by < bc.y; ++by) {
            for (int bx = 0; bx < bc.x; ++bx) {
                before[volume.brick_linear(0, bx, by, bz)] =
                    volume.brick_active(0, bx, by, bz) ? 1U : 0U;
            }
        }
    }
    for (int bz = 0; bz < bc.z; ++bz) {
        for (int by = 0; by < bc.y; ++by) {
            for (int bx = 0; bx < bc.x; ++bx) {
                if (before[volume.brick_linear(0, bx, by, bz)] == 0U) {
                    continue;
                }
                for (int dz = -1; dz <= 1; ++dz) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int x = bx + dx;
                            const int y = by + dy;
                            const int z = bz + dz;
                            if (x >= 0 && y >= 0 && z >= 0 && x < bc.x && y < bc.y && z < bc.z) {
                                volume.set_brick_active(0, x, y, z, true);
                            }
                        }
                    }
                }
            }
        }
    }
}

struct SparseStats {
    std::size_t active_bricks = 0;
    std::size_t total_bricks = 0;
    std::size_t near_voxels = 0;
    std::size_t crossings_outside = 0;
    double range = 0.0;
    double max_active = 0.0;
    double max_near_iso = 0.0;
    double sign_match = 0.0;
};

/// The TV sweep on the real active set (the bricks the accumulation marked,
/// dilated by one brick, plus `extra_dilations` more rings) against the
/// in-memory solver on the whole grid, from the same initial field. Bricks are
/// 8 voxels wide so that the active set is sparse: the box corners and the
/// interior of the sphere stay inactive.
SparseStats sparse_case(int extra_dilations) {
    ScratchDir hist_scratch({}, "sweep-sparse-hist");
    ScratchDir sweep_scratch({}, "sweep-sparse-state");
    core::MemoryBudget budget(512 * kMiB, "sweep-sparse");
    OutOfCoreVolume histogram = sphere_histogram(128, 8, 8, 160, 200.0, hist_scratch, budget);
    for (int i = 0; i < extra_dilations; ++i) {
        dilate_active_bricks(histogram);
    }
    SparseStats stats;
    const VolumeDims bc = histogram.brick_count(0);
    stats.active_bricks = histogram.active_brick_count(0);
    stats.total_bricks = bc.total();
    const auto brick_is_active = [&](int x, int y, int z) {
        return histogram.brick_active(0, x / 8, y / 8, z / 8);
    };

    constexpr double kLambda = 1.0;
    constexpr int kIterations = 50;
    OutOfCoreVolume state =
        make_sweep_volume(histogram, 0, SweepFunctional::TV, sweep_scratch, budget);
    run_sweeps(state, 0, SweepFunctional::TV, kIterations, kLambda);
    const std::vector<float> streamed = read_sweep_field(state, 0);

    TvFusionOptions options;
    options.iterations = kIterations;
    options.lambda = kLambda;
    const VolumeResult dense =
        detail::tv_l1_fusion_solve(dense_setup(state, 1.0F), options);
    const std::vector<float>& reference = dense.field.data;
    const GridSpec g = state.grid(0);

    // Voxels that sit on a sign change of the in-memory field.
    std::vector<std::uint8_t> crossing(g.size(), 0U);
    for (int z = 0; z < g.nz; ++z) {
        for (int y = 0; y < g.ny; ++y) {
            for (int x = 0; x < g.nx; ++x) {
                const bool neg = reference[g.index(x, y, z)] < 0.0F;
                const bool hit = (x + 1 < g.nx && (reference[g.index(x + 1, y, z)] < 0.0F) != neg) ||
                                 (y + 1 < g.ny && (reference[g.index(x, y + 1, z)] < 0.0F) != neg) ||
                                 (z + 1 < g.nz && (reference[g.index(x, y, z + 1)] < 0.0F) != neg);
                if (hit) {
                    crossing[g.index(x, y, z)] = 1U;
                    if (!brick_is_active(x, y, z)) {
                        ++stats.crossings_outside;
                    }
                }
            }
        }
    }
    float lo = std::numeric_limits<float>::max();
    float hi = std::numeric_limits<float>::lowest();
    for (const float v : reference) {
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    stats.range = static_cast<double>(hi) - static_cast<double>(lo);
    std::size_t matching = 0;
    for (int z = 0; z < g.nz; ++z) {
        for (int y = 0; y < g.ny; ++y) {
            for (int x = 0; x < g.nx; ++x) {
                if (!brick_is_active(x, y, z)) {
                    continue;
                }
                const std::size_t i = g.index(x, y, z);
                const double diff = std::abs(static_cast<double>(streamed[i]) -
                                             static_cast<double>(reference[i]));
                stats.max_active = std::max(stats.max_active, diff);
                // Within one voxel of the iso-surface: a crossing in the 3x3x3 block.
                bool near = false;
                for (int dz = -1; dz <= 1 && !near; ++dz) {
                    for (int dy = -1; dy <= 1 && !near; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int nx = x + dx;
                            const int ny = y + dy;
                            const int nz = z + dz;
                            if (g.contains(nx, ny, nz) && crossing[g.index(nx, ny, nz)] != 0U) {
                                near = true;
                                break;
                            }
                        }
                    }
                }
                if (near) {
                    ++stats.near_voxels;
                    stats.max_near_iso = std::max(stats.max_near_iso, diff);
                    matching += ((streamed[i] < 0.0F) == (reference[i] < 0.0F)) ? 1U : 0U;
                }
            }
        }
    }
    stats.sign_match = stats.near_voxels > 0 ? static_cast<double>(matching) /
                                                   static_cast<double>(stats.near_voxels)
                                             : 0.0;
    std::cout << "[ooc-sweep-sparse] extra_dilations=" << extra_dilations
              << " active_bricks=" << stats.active_bricks << "/" << stats.total_bricks
              << " u_range=" << stats.range << " max_du_active=" << stats.max_active
              << " max_du_near_iso=" << stats.max_near_iso
              << " near_voxels=" << stats.near_voxels << " sign_match=" << stats.sign_match
              << " crossings_outside_active=" << stats.crossings_outside << std::endl;
    return stats;
}

TEST(OocSweep, TvMatchesInMemorySparse) {
    const SparseStats stats = sparse_case(0);
    ASSERT_GT(stats.range, 1.0);
    EXPECT_LT(stats.active_bricks, stats.total_bricks) << "the active set must be sparse";
    EXPECT_GT(stats.near_voxels, 0U);
    // Near the iso-surface the streamed sign field and values agree with the
    // in-memory solver. Away from it, next to inactive bricks, the streamed run
    // treats the inactive side as outside the lattice while the in-memory run
    // lets the field relax there, so max_du_active is reported, not bounded.
    EXPECT_GE(stats.sign_match, 0.999);
    EXPECT_EQ(stats.crossings_outside, 0U);
    EXPECT_LE(stats.max_near_iso, 1e-5 * stats.range);
    // The documented fallback, one more ring of bricks, is reported for comparison.
    const SparseStats wider = sparse_case(1);
    EXPECT_GE(wider.sign_match, 0.999);
    EXPECT_LE(wider.max_active, stats.max_active);
}

/// The streamed field after `sweeps` sweeps of a small sphere scene.
std::vector<float> small_run(SweepFunctional functional, int bands, int sweeps) {
    ScratchDir hist_scratch({}, "sweep-small-hist");
    ScratchDir sweep_scratch({}, "sweep-small-state");
    core::MemoryBudget budget(256 * kMiB, "sweep-small");
    OutOfCoreVolume histogram = sphere_histogram(64, 8, 4, 96, 120.0, hist_scratch, budget);
    OutOfCoreVolume state = make_sweep_volume(histogram, 0, functional, sweep_scratch, budget);
    SweepOptions options;
    options.bands = bands;
    run_sweeps(state, 0, functional, sweeps, 1.0, options);
    return read_sweep_field(state, 0);
}

TEST(OocSweep, Deterministic) {
    for (const SweepFunctional functional : {SweepFunctional::TV, SweepFunctional::TGV}) {
        const std::vector<float> first = small_run(functional, 2, 8);
        const std::vector<float> second = small_run(functional, 2, 8);
        ASSERT_EQ(first.size(), second.size());
        EXPECT_EQ(first, second);
        const auto moved = std::count_if(first.begin(), first.end(),
                                         [](float v) { return v != 0.0F && v != 1.0F; });
        EXPECT_GT(moved, 0) << "the sweeps must change the field";
    }
}

TEST(OocSweep, SlabBandsInvariant) {
    for (const SweepFunctional functional : {SweepFunctional::TV, SweepFunctional::TGV}) {
        // Eight brick layers: bands 3 leaves a short last slab.
        const std::vector<float> one = small_run(functional, 1, 6);
        for (const int bands : {2, 3, 4}) {
            EXPECT_EQ(small_run(functional, bands, 6), one) << "bands " << bands;
        }
    }
}

/// Mean |second difference| along x of the line through the middle of the
/// volume, per unit of total rise: zero for a straight ramp, large for a
/// staircase.
double staircase_measure(const std::vector<float>& u, const GridSpec& g) {
    const int y = g.ny / 2;
    const int z = g.nz / 2;
    double sum = 0.0;
    for (int x = 1; x + 1 < g.nx; ++x) {
        sum += std::abs(static_cast<double>(u[g.index(x + 1, y, z)]) -
                        2.0 * static_cast<double>(u[g.index(x, y, z)]) +
                        static_cast<double>(u[g.index(x - 1, y, z)]));
    }
    const double rise = std::abs(static_cast<double>(u[g.index(g.nx - 2, y, z)]) -
                                 static_cast<double>(u[g.index(1, y, z)]));
    return sum / rise;
}

TEST(OocSweep, TgvSecondOrder) {
    ScratchDir hist_scratch({}, "sweep-ramp-hist");
    core::MemoryBudget budget(256 * kMiB, "sweep-ramp");
    VolumeSpec spec;
    spec.bbox_min = Eigen::Vector3d(0.0, 0.0, 0.0);
    spec.bbox_max = Eigen::Vector3d(1.0, 0.5, 0.5);
    spec.level_resolution = 48;
    spec.brick = 16;
    spec.layout = BrickLayout::Histogram;
    OutOfCoreVolume histogram = OutOfCoreVolume::create(spec, hist_scratch, budget);
    const GridSpec grid = histogram.grid(0);
    // Every voxel measured once, at the ramp value quantised to its histogram bin.
    std::vector<std::uint32_t> words(grid.size() * sz(kHistogramChannels), 0U);
    for (int z = 0; z < grid.nz; ++z) {
        for (int y = 0; y < grid.ny; ++y) {
            for (int x = 0; x < grid.nx; ++x) {
                const double ramp = -0.85 + 1.7 * static_cast<double>(x) / (grid.nx - 1);
                const int bin = detail::histogram_bin_of(ramp, kHistogramBins);
                words[grid.index(x, y, z) * sz(kHistogramChannels) + sz(bin)] = 1U;
            }
        }
    }
    histogram.write_counts(0, 0, 0, 0, grid.nx, grid.ny, grid.nz, words);

    constexpr double kLambda = 0.4;
    constexpr int kIterations = 600;
    std::vector<float> reconstruction[2];
    int slot = 0;
    for (const SweepFunctional functional : {SweepFunctional::TV, SweepFunctional::TGV}) {
        ScratchDir state_scratch({}, "sweep-ramp-state");
        OutOfCoreVolume state = make_sweep_volume(histogram, 0, functional, state_scratch, budget);
        run_sweeps(state, 0, functional, kIterations, kLambda);
        reconstruction[slot++] = read_sweep_field(state, 0);
    }
    const double tv_stairs = staircase_measure(reconstruction[0], grid);
    const double tgv_stairs = staircase_measure(reconstruction[1], grid);
    // The data itself, quantised to eight levels, is the staircase reference.
    std::vector<float> data(grid.size(), 0.0F);
    for (std::size_t i = 0; i < data.size(); ++i) {
        for (int k = 0; k < kHistogramBins; ++k) {
            if (words[i * sz(kHistogramChannels) + sz(k)] != 0U) {
                data[i] = static_cast<float>(detail::histogram_bin_centre(k, kHistogramBins));
            }
        }
    }
    const double data_stairs = staircase_measure(data, grid);
    std::cout << "[ooc-sweep-ramp] staircase measure: data=" << data_stairs
              << " tv=" << tv_stairs << " tgv=" << tgv_stairs << std::endl;
    EXPECT_GT(tv_stairs, 0.0);
    // TV keeps the stairs of the data; TGV straightens them to a ramp.
    EXPECT_GE(tv_stairs, 3.0 * tgv_stairs);
    EXPECT_LE(tgv_stairs, 0.5 * data_stairs);
}

TEST(OocSweep, MemoryBounded) {
    ScratchDir hist_scratch({}, "sweep-big-hist");
    ScratchDir state_scratch({}, "sweep-big-state");
    constexpr std::uint64_t kBudget = 512 * kMiB;
    core::MemoryBudget budget(kBudget, "sweep-512");
    constexpr double kLambda = 1.0;
    constexpr int kIterations = 50;

    OutOfCoreVolume state = [&] {
        OutOfCoreVolume histogram =
            sphere_histogram(256, 32, 12, 320, 450.0, hist_scratch, budget);
        return make_sweep_volume(histogram, 0, SweepFunctional::TV, state_scratch, budget);
    }();
    state.flush();

    const std::uint64_t baseline = platform::current_resident_set_bytes();
    base::RssSampler sampler(std::chrono::milliseconds(10), 65536);
    const auto started = std::chrono::steady_clock::now();
    run_sweeps(state, 0, SweepFunctional::TV, kIterations, kLambda);
    const std::uint64_t disk = state.disk_bytes();
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    sampler.stop();
    const std::uint64_t growth = sampler.peak() > baseline ? sampler.peak() - baseline : 0;
    const double io_mb_s =
        2.0 * static_cast<double>(disk) * kIterations / (1024.0 * 1024.0) / seconds;
    std::cout << "[ooc-sweep] seconds=" << seconds << " scratch_io_mb_s=" << io_mb_s
              << " rss_growth_mib=" << growth / kMiB << " active_bricks="
              << state.active_brick_count(0) << " of " << state.brick_count(0).total()
              << " disk_mib=" << disk / kMiB << std::endl;
    EXPECT_LE(growth, 512 * kMiB);
    EXPECT_LE(budget.in_use(), kBudget);

    // The same problem solved in memory reaches the same energy.
    const double streamed_energy = sweep_tv_energy(state, 0, kLambda);
    TvFusionOptions options;
    options.iterations = kIterations;
    options.lambda = kLambda;
    detail::TvFusionSetup setup = dense_setup(state, 1.0F);
    const VolumeResult dense = detail::tv_l1_fusion_solve(std::move(setup), options);
    const double dense_energy = dense_tv_energy(state, dense.field.data, kLambda);
    const double relative = std::abs(streamed_energy - dense_energy) / dense_energy;
    std::cout << "[ooc-sweep] energy streamed=" << streamed_energy << " in_memory=" << dense_energy
              << " relative_diff=" << relative << std::endl;
    EXPECT_LE(relative, 1e-3);
}

}  // namespace
}  // namespace alphashape::meshing
