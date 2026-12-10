// GPU TGV^2 smoothing tests. Every device test skips with a reason when the GPU
// layer is unavailable. The kernels are plain float32 (no fp16, no subgroup
// ops), so the whole suite also runs on a software Vulkan device (lavapipe).
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"
#include "common/algorithm/elevation/dem_builder.hpp"
#include "common/algorithm/elevation/tgv_denoise.hpp"
#include "common/algorithm/elevation/tgv_gpu.hpp"
#include "gpu/gpu.hpp"

namespace {

using alphashape::elevation::TgvDataTerm;
using alphashape::elevation::TgvOptions;
using alphashape::elevation::TgvResult;
namespace g = alphashape::gpu;
namespace el = alphashape::elevation;

#define REQUIRE_GPU_TGV()                              \
    do {                                               \
        if (!g::available()) {                         \
            GTEST_SKIP() << g::unavailable_reason();   \
        }                                              \
        g::set_enabled(true);                          \
    } while (false)

struct Problem {
    int width = 0;
    int height = 0;
    std::vector<float> truth;
    std::vector<float> f;
    std::vector<float> confidence;
};

// Tilted plane (slope 0.3 in x, 0.15 in y) plus uniform noise of +-noise.
Problem plane_problem(int width, int height, double noise, double outlier_fraction,
                      std::uint32_t seed) {
    Problem p;
    p.width = width;
    p.height = height;
    const std::size_t n = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    p.truth.resize(n);
    p.f.resize(n);
    p.confidence.assign(n, 1.0F);
    std::mt19937 rng(seed);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                                  static_cast<std::size_t>(x);
            const double t = 0.3 * x + 0.15 * y;
            p.truth[i] = static_cast<float>(t);
            double v = t + alphashape::rng::uniform_real(rng, -noise, noise);
            if (outlier_fraction > 0.0 &&
                alphashape::rng::uniform_real(rng, 0.0, 1.0) < outlier_fraction) {
                v += (alphashape::rng::uniform_real(rng, 0.0, 1.0) < 0.5) ? 30.0 : -30.0;
            }
            p.f[i] = static_cast<float>(v);
        }
    }
    return p;
}

double range_of(const std::vector<float>& v) {
    const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
    return static_cast<double>(*hi) - static_cast<double>(*lo);
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        worst = std::max(worst, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return worst;
}

double rmse(const std::vector<float>& a, const std::vector<float>& b) {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += d * d;
    }
    return std::sqrt(sum / static_cast<double>(a.size()));
}

TgvOptions fixed_iterations(int iterations, TgvDataTerm term) {
    TgvOptions options;
    options.alpha1 = 1.0;
    options.alpha0 = 2.0;
    options.data_term = term;
    options.max_iterations = iterations;
    options.tolerance = 0.0;  // never stop early: both solvers run every iteration
    return options;
}

TEST(TgvGpu, MatchesCpuPlane) {
    REQUIRE_GPU_TGV();
    const Problem p = plane_problem(256, 256, 0.5, 0.0, 11);
    const TgvOptions options = fixed_iterations(200, TgvDataTerm::L1);
    std::vector<float> u_cpu;
    std::vector<float> u_gpu;
    el::tgv2_denoise(p.width, p.height, p.f, p.confidence, u_cpu, options);
    const std::uint64_t failures = g::failure_count();
    const TgvResult result =
        el::tgv2_denoise_device(p.width, p.height, p.f, p.confidence, u_gpu, options);
    ASSERT_EQ(g::failure_count(), failures) << "the device path must not fall back here";
    ASSERT_EQ(u_gpu.size(), u_cpu.size());
    EXPECT_EQ(result.iterations, 200);
    EXPECT_EQ(el::tgv_gpu_last_iterations(), 200);
    const double range = range_of(u_cpu);
    const double diff = max_abs_diff(u_gpu, u_cpu);
    std::printf("[TgvGpu] plane 256^2: max |gpu - cpu| = %.3e (range %.2f)\n", diff, range);
    EXPECT_LE(diff, 1e-3 * range);
    EXPECT_TRUE(std::isfinite(result.primal_energy));
}

TEST(TgvGpu, RemovesSaltPepper) {
    REQUIRE_GPU_TGV();
    const Problem p = plane_problem(128, 128, 0.1, 0.05, 23);
    const TgvOptions options = fixed_iterations(300, TgvDataTerm::L1);
    std::vector<float> u_cpu;
    std::vector<float> u_gpu;
    el::tgv2_denoise(p.width, p.height, p.f, p.confidence, u_cpu, options);
    el::tgv2_denoise_device(p.width, p.height, p.f, p.confidence, u_gpu, options);
    const double raw = rmse(p.f, p.truth);
    const double cpu = rmse(u_cpu, p.truth);
    const double gpu = rmse(u_gpu, p.truth);
    std::printf("[TgvGpu] salt-pepper rmse: input %.3f cpu %.4f gpu %.4f\n", raw, cpu, gpu);
    EXPECT_LT(gpu, 0.2 * raw);
    EXPECT_LE(std::abs(gpu - cpu), 0.05 * cpu);
}

TEST(TgvGpu, L2DataTerm) {
    REQUIRE_GPU_TGV();
    const Problem p = plane_problem(128, 128, 0.5, 0.0, 31);
    const TgvOptions options = fixed_iterations(200, TgvDataTerm::L2);
    std::vector<float> u_cpu;
    std::vector<float> u_gpu;
    el::tgv2_denoise(p.width, p.height, p.f, p.confidence, u_cpu, options);
    el::tgv2_denoise_device(p.width, p.height, p.f, p.confidence, u_gpu, options);
    EXPECT_LE(max_abs_diff(u_gpu, u_cpu), 1e-3 * range_of(u_cpu));
    EXPECT_LT(rmse(u_gpu, p.truth), rmse(p.f, p.truth));
}

TEST(TgvGpu, InpaintsZeroConfidenceCells) {
    REQUIRE_GPU_TGV();
    Problem p = plane_problem(96, 96, 0.05, 0.0, 41);
    // A 20 x 20 block with no data: the regulariser alone must fill it.
    for (int y = 40; y < 60; ++y) {
        for (int x = 40; x < 60; ++x) {
            const std::size_t i = static_cast<std::size_t>(y) * 96 + static_cast<std::size_t>(x);
            p.confidence[i] = 0.0F;
            p.f[i] = 0.0F;
        }
    }
    const TgvOptions options = fixed_iterations(400, TgvDataTerm::L1);
    std::vector<float> u_cpu;
    std::vector<float> u_gpu;
    el::tgv2_denoise(p.width, p.height, p.f, p.confidence, u_cpu, options);
    el::tgv2_denoise_device(p.width, p.height, p.f, p.confidence, u_gpu, options);
    EXPECT_LE(max_abs_diff(u_gpu, u_cpu), 2e-3 * range_of(u_cpu));
}

TEST(TgvGpu, DeterministicRunToRun) {
    REQUIRE_GPU_TGV();
    const Problem p = plane_problem(100, 70, 0.3, 0.02, 53);  // odd sizes: partial tiles
    const TgvOptions options = fixed_iterations(60, TgvDataTerm::L1);
    std::vector<float> first;
    std::vector<float> second;
    el::tgv2_denoise_device(p.width, p.height, p.f, p.confidence, first, options);
    el::tgv2_denoise_device(p.width, p.height, p.f, p.confidence, second, options);
    EXPECT_EQ(first, second);
}

TEST(TgvGpu, StopsOnToleranceLikeTheCpu) {
    REQUIRE_GPU_TGV();
    const Problem p = plane_problem(64, 64, 0.2, 0.0, 61);
    TgvOptions options;
    options.max_iterations = 2000;
    options.tolerance = 1e-4;
    std::vector<float> u_cpu;
    std::vector<float> u_gpu;
    const TgvResult cpu = el::tgv2_denoise(p.width, p.height, p.f, p.confidence, u_cpu, options);
    const TgvResult gpu =
        el::tgv2_denoise_device(p.width, p.height, p.f, p.confidence, u_gpu, options);
    EXPECT_TRUE(cpu.converged);
    EXPECT_TRUE(gpu.converged);
    EXPECT_EQ(gpu.iterations % 10, 0);
    EXPECT_LT(gpu.iterations, options.max_iterations);
    EXPECT_NEAR(static_cast<double>(gpu.iterations), static_cast<double>(cpu.iterations),
                0.5 * static_cast<double>(cpu.iterations) + 20.0);
}

TEST(TgvGpu, SupportedDeclinesOversizeGrids) {
    REQUIRE_GPU_TGV();
    EXPECT_TRUE(el::tgv_gpu_supported(64, 64));
    EXPECT_FALSE(el::tgv_gpu_supported(4097, 16));
    EXPECT_FALSE(el::tgv_gpu_supported(16, 4097));
    EXPECT_FALSE(el::tgv_gpu_supported(1, 64));
    EXPECT_FALSE(el::tgv_gpu_supported(64, 1));
    EXPECT_FALSE(el::tgv_gpu_supported(100000, 100000));
    EXPECT_EQ(el::tgv_gpu_required_bytes(64, 64), 64U * 64U * 15U * sizeof(float));
}

TEST(TgvGpu, ValidatesLikeTheCpu) {
    REQUIRE_GPU_TGV();
    const Problem p = plane_problem(16, 16, 0.1, 0.0, 71);
    std::vector<float> u;
    std::vector<float> short_conf(10, 1.0F);
    EXPECT_THROW(el::tgv2_denoise_device(16, 16, p.f, short_conf, u), alphashape::ValueError);
    EXPECT_THROW(el::tgv2_denoise_device(1, 16, p.f, p.confidence, u), alphashape::ValueError);
    const std::vector<float> zero(256, 0.0F);
    EXPECT_THROW(el::tgv2_denoise_device(16, 16, p.f, zero, u), alphashape::ValueError);
}

TEST(TgvGpu, DisabledFallsBack) {
    if (!g::available()) {
        GTEST_SKIP() << g::unavailable_reason();
    }
    const Problem p = plane_problem(64, 64, 0.3, 0.0, 83);
    const TgvOptions options = fixed_iterations(50, TgvDataTerm::L1);
    std::vector<float> u_cpu;
    std::vector<float> u_off;
    el::tgv2_denoise(p.width, p.height, p.f, p.confidence, u_cpu, options);
    g::set_enabled(false);
    const std::uint64_t failures = g::failure_count();
    EXPECT_FALSE(el::tgv_gpu_supported(p.width, p.height, options));
    el::tgv2_denoise_device(p.width, p.height, p.f, p.confidence, u_off, options);
    g::set_enabled(true);
    EXPECT_EQ(g::failure_count(), failures);
    EXPECT_EQ(el::tgv_gpu_last_iterations(), 0);
    EXPECT_EQ(u_off, u_cpu);  // the CPU path, bit for bit
}

TEST(TgvGpu, ForcedFailureFallsBackAndCounts) {
    REQUIRE_GPU_TGV();
    const Problem p = plane_problem(64, 64, 0.3, 0.0, 97);
    const TgvOptions options = fixed_iterations(50, TgvDataTerm::L1);
    std::vector<float> u_cpu;
    std::vector<float> u_forced;
    el::tgv2_denoise(p.width, p.height, p.f, p.confidence, u_cpu, options);
    const std::uint64_t failures = g::failure_count();
    el::tgv_gpu_force_failure(true);
    el::tgv2_denoise_device(p.width, p.height, p.f, p.confidence, u_forced, options);
    EXPECT_EQ(g::failure_count(), failures + 1);
    EXPECT_EQ(u_forced, u_cpu);
    // The hook is one-shot: the next call runs on the device again.
    std::vector<float> u_again;
    el::tgv2_denoise_device(p.width, p.height, p.f, p.confidence, u_again, options);
    EXPECT_EQ(g::failure_count(), failures + 1);
    EXPECT_EQ(el::tgv_gpu_last_iterations(), 50);
}

TEST(TgvGpu, CpuPathIsTheDefault) {
    // BuildDem keeps the CPU solver unless tgv_gpu is switched on.
    const el::DemOptions options;
    EXPECT_FALSE(options.tgv_gpu);
    const Problem p = plane_problem(48, 48, 0.2, 0.0, 101);
    const TgvOptions tgv = fixed_iterations(30, TgvDataTerm::L1);
    std::vector<float> a;
    std::vector<float> b;
    el::tgv2_denoise(p.width, p.height, p.f, p.confidence, a, tgv);
    el::tgv2_denoise(p.width, p.height, p.f, p.confidence, b, tgv);
    EXPECT_EQ(a, b);
}

TEST(TgvGpu, TimingAgainstCpu) {
    REQUIRE_GPU_TGV();
    const std::shared_ptr<g::Context> context = g::default_context();
    if (context != nullptr && g::is_software_device(context->info())) {
        GTEST_SKIP() << "timing needs a hardware GPU, found " << context->info().name;
    }
    const Problem p = plane_problem(1024, 1024, 0.3, 0.01, 113);
    const TgvOptions options = fixed_iterations(100, TgvDataTerm::L1);
    std::vector<float> u_cpu;
    std::vector<float> u_gpu;
    el::tgv2_denoise_device(64, 64, std::vector<float>(64 * 64, 1.0F),
                            std::vector<float>(64 * 64, 1.0F), u_gpu, options);  // warm-up
    u_gpu.clear();
    const auto t0 = std::chrono::steady_clock::now();
    el::tgv2_denoise(p.width, p.height, p.f, p.confidence, u_cpu, options);
    const auto t1 = std::chrono::steady_clock::now();
    el::tgv2_denoise_device(p.width, p.height, p.f, p.confidence, u_gpu, options);
    const auto t2 = std::chrono::steady_clock::now();
    const double cpu = std::chrono::duration<double>(t1 - t0).count();
    const double gpu = std::chrono::duration<double>(t2 - t1).count();
    std::printf("[TgvGpu] 1024^2 x100: cpu %.2f s, gpu %.2f s (%.1fx)\n", cpu, gpu, cpu / gpu);
    EXPECT_GE(cpu / gpu, 1.2);
}

}  // namespace
