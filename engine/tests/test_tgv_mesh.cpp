// test_tgv_mesh.cpp -- the quadratic-data functional solver (Tikhonov / TV / TGV)
// behind BuildModel's ooc_functional parameter.
//
// Everything runs on synthetic fields with a hand-written deterministic RNG, so
// the numbers are reproducible across platforms.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "base/algorithm/voxel_grid.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/mesh/tgv_functional.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "perf_gate.hpp"

namespace alphashape::meshing {
namespace {

constexpr double kPi = 3.14159265358979323846;

double uniform01(std::uint32_t& state) {
    state = state * 1664525U + 1013904223U;
    return static_cast<double>(state >> 8U) / 16777216.0;
}

double gaussian(std::uint32_t& state) {
    const double u1 = std::max(1e-12, uniform01(state));
    const double u2 = uniform01(state);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
}

GridSpec make_spec(int nx, int ny, int nz) {
    GridSpec spec;
    spec.voxel = 1.0;
    spec.nx = nx;
    spec.ny = ny;
    spec.nz = nz;
    return spec;
}

FunctionalOptions tv_options() {
    FunctionalOptions options;
    options.kind = FunctionalKind::Tv;
    options.max_iterations = 1500;
    options.tolerance = 1e-7;
    return options;
}

FunctionalOptions tgv_options() {
    FunctionalOptions options;
    options.kind = FunctionalKind::Tgv;
    options.max_iterations = 1500;
    options.tolerance = 1e-7;
    return options;
}

/// Piecewise-affine ramp along x: rises with slope 0.04, then falls with slope -0.02.
double ramp(int x) {
    return x <= 24 ? -0.5 + 0.04 * static_cast<double>(x)
                   : 0.46 - 0.02 * static_cast<double>(x - 24);
}

double rms_against_ramp(const GridSpec& spec, const std::vector<float>& field) {
    double sum = 0.0;
    for (int z = 0; z < spec.nz; ++z) {
        for (int y = 0; y < spec.ny; ++y) {
            for (int x = 0; x < spec.nx; ++x) {
                const double d = static_cast<double>(field[spec.index(x, y, z)]) - ramp(x);
                sum += d * d;
            }
        }
    }
    return std::sqrt(sum / static_cast<double>(spec.size()));
}

std::vector<float> noisy_ramp(const GridSpec& spec, double noise, std::uint32_t seed) {
    std::vector<float> f(spec.size());
    std::uint32_t state = seed;
    for (int z = 0; z < spec.nz; ++z) {
        for (int y = 0; y < spec.ny; ++y) {
            for (int x = 0; x < spec.nx; ++x) {
                f[spec.index(x, y, z)] = static_cast<float>(ramp(x) + noise * gaussian(state));
            }
        }
    }
    return f;
}

// A piecewise-affine ramp comes back closer to the truth under TGV than under TV,
// which staircases it.
TEST(BuildModelTgv, RampStaircase) {
    const GridSpec spec = make_spec(48, 6, 6);
    const std::vector<float> f = noisy_ramp(spec, 0.08, 7U);
    const double noisy_rms = rms_against_ramp(spec, f);

    const FunctionalResult tv = solve_functional(spec, f, {}, tv_options());
    const FunctionalResult tgv = solve_functional(spec, f, {}, tgv_options());
    const double tv_rms = rms_against_ramp(spec, tv.field);
    const double tgv_rms = rms_against_ramp(spec, tgv.field);
    std::cout << "[Tgv] ramp rms: noisy " << noisy_rms << ", tv " << tv_rms << " (" << tv.iterations
              << " it), tgv " << tgv_rms << " (" << tgv.iterations << " it)\n";
    EXPECT_LT(tgv_rms, noisy_rms);
    EXPECT_LE(tgv_rms, tv_rms);
}

/// Height of the first sign change (inside below, outside above) in a column, in
/// voxels; the field is negative inside.
double column_height(const GridSpec& spec, const std::vector<float>& field, int x, int y) {
    for (int z = 0; z + 1 < spec.nz; ++z) {
        const double a = static_cast<double>(field[spec.index(x, y, z)]);
        const double b = static_cast<double>(field[spec.index(x, y, z + 1)]);
        if (a < 0.0 && b >= 0.0) {
            return static_cast<double>(z) + 0.5 + (-a / (b - a));
        }
    }
    return -1.0;
}

double step_truth(int x) { return x < 16 ? 10.0 : 14.0; }

// On a noisy step scene the TGV surface is no worse than TV's: its area (surface
// energy) is not larger and its worst deviation from the true surface not much
// larger.
TEST(BuildModelTgv, NotWorseThanTv) {
    const GridSpec spec = make_spec(32, 32, 24);
    std::vector<float> f(spec.size());
    std::uint32_t state = 11U;
    for (int z = 0; z < spec.nz; ++z) {
        for (int y = 0; y < spec.ny; ++y) {
            for (int x = 0; x < spec.nx; ++x) {
                const double signed_distance =
                    (static_cast<double>(z) + 0.5 - step_truth(x)) / 3.0;
                f[spec.index(x, y, z)] = static_cast<float>(
                    std::max(-1.0, std::min(1.0, signed_distance)) + 0.15 * gaussian(state));
            }
        }
    }
    FunctionalOptions tv = tv_options();
    tv.max_iterations = 400;
    tv.tolerance = 1e-5;
    FunctionalOptions tgv = tgv_options();
    tgv.max_iterations = 400;
    tgv.tolerance = 1e-5;
    const FunctionalResult solved_tv = solve_functional(spec, f, {}, tv);
    const FunctionalResult solved_tgv = solve_functional(spec, f, {}, tgv);

    const auto measure = [&](const std::vector<float>& field, double& area, double& worst) {
        std::vector<double> h(static_cast<std::size_t>(spec.nx) * static_cast<std::size_t>(spec.ny));
        for (int y = 0; y < spec.ny; ++y) {
            for (int x = 0; x < spec.nx; ++x) {
                h[static_cast<std::size_t>(y) * static_cast<std::size_t>(spec.nx) +
                  static_cast<std::size_t>(x)] = column_height(spec, field, x, y);
            }
        }
        area = 0.0;
        worst = 0.0;
        for (int y = 0; y + 1 < spec.ny; ++y) {
            for (int x = 0; x + 1 < spec.nx; ++x) {
                const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(spec.nx) +
                                      static_cast<std::size_t>(x);
                const double dx = h[i + 1] - h[i];
                const double dy = h[i + static_cast<std::size_t>(spec.nx)] - h[i];
                area += std::sqrt(1.0 + dx * dx + dy * dy);
                if (std::abs(static_cast<double>(x) - 15.5) > 1.5) {
                    worst = std::max(worst, std::abs(h[i] - step_truth(x)));
                }
            }
        }
    };
    double tv_area = 0.0;
    double tv_worst = 0.0;
    double tgv_area = 0.0;
    double tgv_worst = 0.0;
    measure(solved_tv.field, tv_area, tv_worst);
    measure(solved_tgv.field, tgv_area, tgv_worst);
    std::cout << "[Tgv] step scene: tv area " << tv_area << " worst " << tv_worst << ", tgv area "
              << tgv_area << " worst " << tgv_worst << "\n";
    EXPECT_LE(tgv_area, tv_area * 1.02);
    EXPECT_LE(tgv_worst, tv_worst + 0.5);
}

TEST(BuildModelTgv, UnknownFunctionalThrows) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Params params = make_params(builtin_registry().require("BuildModel"));
    EXPECT_EQ(params.get_string("ooc_functional"), "tv");
    params.set("ooc_functional", ParamValue{std::string("bogus")});
    EXPECT_THROW(run_task(builtin_registry(), document, "BuildModel", params), ValueError);

    const GridSpec spec = make_spec(4, 4, 4);
    const std::vector<float> f(spec.size(), 0.0F);
    FunctionalOptions options = tgv_options();
    options.lambda_tgv = 0.0;
    EXPECT_THROW(solve_functional(spec, f, {}, options), ValueError);
    EXPECT_THROW(solve_functional(spec, std::vector<float>(3, 0.0F), {}, tgv_options()),
                 ValueError);
}

TEST(BuildModelTgv, Deterministic) {
    const GridSpec spec = make_spec(20, 12, 10);
    const std::vector<float> f = noisy_ramp(spec, 0.1, 3U);
    for (const FunctionalKind kind :
         {FunctionalKind::Tikhonov, FunctionalKind::Tv, FunctionalKind::Tgv}) {
        FunctionalOptions options;
        options.kind = kind;
        options.max_iterations = 60;
        const FunctionalResult a = solve_functional(spec, f, {}, options);
        const FunctionalResult b = solve_functional(spec, f, {}, options);
        ASSERT_EQ(a.field.size(), b.field.size());
        EXPECT_EQ(std::memcmp(a.field.data(), b.field.data(), a.field.size() * sizeof(float)), 0);
        EXPECT_EQ(a.iterations, b.iterations);
        EXPECT_EQ(std::memcmp(&a.energy, &b.energy, sizeof(double)), 0);
    }
}

// A zero data weight at a voxel leaves it to the regulariser: a hole in the data
// is filled from its neighbours.
TEST(BuildModelTgv, ZeroWeightIsInpainted) {
    const GridSpec spec = make_spec(24, 6, 6);
    std::vector<float> f(spec.size());
    std::vector<float> weights(spec.size(), 1.0F);
    for (int z = 0; z < spec.nz; ++z) {
        for (int y = 0; y < spec.ny; ++y) {
            for (int x = 0; x < spec.nx; ++x) {
                const std::size_t i = spec.index(x, y, z);
                f[i] = static_cast<float>(0.02 * static_cast<double>(x));
                if (x >= 10 && x < 14) {
                    f[i] = 5.0F;
                    weights[i] = 0.0F;
                }
            }
        }
    }
    const FunctionalResult result = solve_functional(spec, f, weights, tgv_options());
    for (int x = 10; x < 14; ++x) {
        EXPECT_NEAR(static_cast<double>(result.field[spec.index(x, 3, 3)]), 0.02 * x, 0.1);
    }
}

// 128^3 volume: heavy lane; the CPU bound is the spec's.
TEST(BuildModelTgv, Perf128Cubed) {
    const GridSpec spec = make_spec(128, 128, 128);
    std::vector<float> f(spec.size());
    std::uint32_t state = 5U;
    for (std::size_t i = 0; i < f.size(); ++i) {
        f[i] = static_cast<float>(0.5 * std::sin(0.05 * static_cast<double>(i % 128)) +
                                  0.1 * gaussian(state));
    }
    FunctionalOptions options;
    options.kind = FunctionalKind::Tgv;
    const auto start = std::chrono::steady_clock::now();
    const FunctionalResult result = solve_functional(spec, f, {}, options);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "[Tgv] 128^3: " << result.iterations << " iterations in " << seconds << " s\n";
    EXPECT_GT(result.iterations, 0);
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(seconds, 30.0);
    }
}

}  // namespace
}  // namespace alphashape::meshing
