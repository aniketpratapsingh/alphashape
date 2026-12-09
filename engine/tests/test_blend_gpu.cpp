// GPU mosaic blend tests. blend() with use_gpu runs the per-tile pyramids on the
// device; the host path is the reference. Device tests skip with a reason when
// the layer is unavailable, so the suite runs unchanged without a Vulkan device.
//
// The scene is synthetic and deterministic: 1025 x 779 cells (odd sizes, so the
// pyramid has uneven levels and a padded plane), 12 overlapping rectangular
// tiles with per-tile brightness offsets, texture and a few invalid holes.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "common/algorithm/ortho/blend.hpp"
#include "common/algorithm/ortho/blend_gpu.hpp"
#include "common/algorithm/ortho/orthorectify.hpp"
#include "gpu/gpu.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

using ortho::Blending;
using ortho::OrthoMosaic;
using ortho::OrthoTile;

constexpr int kWidth = 1025;
constexpr int kHeight = 779;
constexpr int kCols = 4;
constexpr int kRows = 3;

#define REQUIRE_GPU_BLEND()                            \
    do {                                               \
        if (!gpu::available()) {                       \
            GTEST_SKIP() << gpu::unavailable_reason(); \
        }                                              \
    } while (false)

std::uint32_t hash2(int x, int y, int salt) {
    std::uint32_t h = static_cast<std::uint32_t>(x) * 73856093U ^
                      static_cast<std::uint32_t>(y) * 19349663U ^
                      static_cast<std::uint32_t>(salt) * 83492791U;
    h ^= h >> 13;
    h *= 0x5bd1e995U;
    h ^= h >> 15;
    return h;
}

struct Scene {
    std::vector<OrthoTile> tiles;
    std::vector<std::int32_t> labels;
};

bool in_hole(int col, int row) {
    const auto inside = [&](int cx, int cy, int rx, int ry) {
        const double dx = static_cast<double>(col - cx) / rx;
        const double dy = static_cast<double>(row - cy) / ry;
        return dx * dx + dy * dy < 1.0;
    };
    return inside(300, 250, 40, 25) || inside(700, 500, 30, 50) || inside(900, 120, 20, 20);
}

Scene make_scene() {
    Scene scene;
    const int cell_w = kWidth / kCols + 1;
    const int cell_h = kHeight / kRows + 1;
    const int margin = 90;  // overlap with the neighbours
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            OrthoTile tile;
            tile.camera = r * kCols + c;
            tile.x0 = std::max(0, c * cell_w - margin);
            tile.y0 = std::max(0, r * cell_h - margin);
            const int x1 = std::min(kWidth, (c + 1) * cell_w + margin);
            const int y1 = std::min(kHeight, (r + 1) * cell_h + margin);
            tile.width = x1 - tile.x0;
            tile.height = y1 - tile.y0;
            const std::size_t n = static_cast<std::size_t>(tile.width) *
                                  static_cast<std::size_t>(tile.height);
            tile.rgb.assign(n * 3, 0);
            tile.valid.assign(n, 0);
            tile.score.assign(n, 0.0F);
            const int salt = tile.camera;
            const double gain = 0.85 + 0.03 * salt;
            for (int row = tile.y0; row < y1; ++row) {
                for (int col = tile.x0; col < x1; ++col) {
                    if (in_hole(col, row) && (salt % 3 == 0)) {
                        continue;  // some tiles miss the holes, some do not
                    }
                    const std::size_t i = tile.index(col, row);
                    const double base = 110.0 + 70.0 * std::sin(0.021 * col) * std::cos(0.017 * row);
                    const double noise = static_cast<double>(hash2(col, row, 7) & 0xFFU) / 255.0 * 24.0;
                    for (int ch = 0; ch < 3; ++ch) {
                        const double v = gain * (base + 12.0 * ch) + noise + 3.0 * salt;
                        tile.rgb[i * 3 + static_cast<std::size_t>(ch)] =
                            static_cast<std::uint8_t>(std::clamp(v, 0.0, 255.0));
                    }
                    tile.valid[i] = 1;
                    tile.score[i] = 0.5F;
                }
            }
            scene.tiles.push_back(std::move(tile));
        }
    }
    // Label: the valid tile whose cell-centre is nearest.
    scene.labels.assign(static_cast<std::size_t>(kWidth) * static_cast<std::size_t>(kHeight), -1);
    for (int row = 0; row < kHeight; ++row) {
        for (int col = 0; col < kWidth; ++col) {
            double best = 1e30;
            int label = -1;
            for (std::size_t t = 0; t < scene.tiles.size(); ++t) {
                const OrthoTile& tile = scene.tiles[t];
                if (!tile.contains(col, row) || tile.valid[tile.index(col, row)] == 0) {
                    continue;
                }
                const double cx = tile.x0 + 0.5 * tile.width;
                const double cy = tile.y0 + 0.5 * tile.height;
                const double d = (col - cx) * (col - cx) + (row - cy) * (row - cy);
                if (d < best) {
                    best = d;
                    label = static_cast<int>(t);
                }
            }
            scene.labels[static_cast<std::size_t>(row) * kWidth + static_cast<std::size_t>(col)] = label;
        }
    }
    return scene;
}

const Scene& scene() {
    static const Scene instance = make_scene();
    return instance;
}

OrthoMosaic run(Blending mode, bool use_gpu) {
    return ortho::blend(kWidth, kHeight, scene().tiles, scene().labels, mode, -1, nullptr,
                        use_gpu);
}

struct Difference {
    double mean_abs = 0.0;
    int max_abs = 0;
    std::size_t compared = 0;
};

Difference compare(const OrthoMosaic& a, const OrthoMosaic& b) {
    Difference d;
    double sum = 0.0;
    for (std::size_t cell = 0; cell < a.valid.size(); ++cell) {
        if (a.valid[cell] == 0) {
            continue;
        }
        for (std::size_t c = 0; c < 3; ++c) {
            const int diff = std::abs(static_cast<int>(a.rgb[cell * 3 + c]) -
                                      static_cast<int>(b.rgb[cell * 3 + c]));
            sum += diff;
            d.max_abs = std::max(d.max_abs, diff);
            ++d.compared;
        }
    }
    d.mean_abs = d.compared == 0 ? 0.0 : sum / static_cast<double>(d.compared);
    return d;
}

TEST(BlendGpu, SupportedOnlyForMosaic) {
    EXPECT_FALSE(ortho::blend_gpu_supported(kWidth, kHeight, Blending::Average));
    EXPECT_FALSE(ortho::blend_gpu_supported(kWidth, kHeight, Blending::Disabled));
    EXPECT_FALSE(ortho::blend_gpu_supported(0, kHeight, Blending::Mosaic));
    EXPECT_FALSE(ortho::blend_gpu_supported(kWidth, 9000, Blending::Mosaic));
}

TEST(BlendGpu, MatchesCpuMosaic) {
    REQUIRE_GPU_BLEND();
    const OrthoMosaic cpu = run(Blending::Mosaic, false);
    const OrthoMosaic device = run(Blending::Mosaic, true);
    const Difference d = compare(cpu, device);
    std::fprintf(stderr, "[ BLEND  ] gpu vs cpu mosaic: mean abs %.4f, max %d over %zu samples\n",
                 d.mean_abs, d.max_abs, d.compared);
    RecordProperty("mean_abs", std::to_string(d.mean_abs));
    RecordProperty("max_abs", std::to_string(d.max_abs));
    ASSERT_GT(d.compared, 100000U);
    EXPECT_LE(d.mean_abs, 1.0);
    EXPECT_LE(d.max_abs, 4);
    ADD_FAILURE() << "MEASURE device=" << (gpu::default_context() ? gpu::default_context()->info().name : "none")
                  << " mean_abs=" << d.mean_abs << " max_abs=" << d.max_abs << " n=" << d.compared;
}

TEST(BlendGpu, ValidMaskMatchesCpu) {
    REQUIRE_GPU_BLEND();
    const OrthoMosaic cpu = run(Blending::Mosaic, false);
    const OrthoMosaic device = run(Blending::Mosaic, true);
    EXPECT_EQ(cpu.valid, device.valid);
    EXPECT_EQ(cpu.labels, device.labels);
}

TEST(BlendGpu, DisabledAndAverageStayCpu) {
    // Needs no device: the opt-in is ignored for these modes, so nothing is
    // dispatched, nothing fails and the bytes are the CPU's.
    const std::uint64_t before = gpu::failure_count();
    for (const Blending mode : {Blending::Average, Blending::Disabled}) {
        const OrthoMosaic cpu = run(mode, false);
        const OrthoMosaic requested = run(mode, true);
        EXPECT_EQ(cpu.rgb, requested.rgb);
        EXPECT_EQ(cpu.valid, requested.valid);
    }
    EXPECT_EQ(gpu::failure_count(), before);
}

TEST(BlendGpu, ForcedFailureFallsBackAndCounts) {
    REQUIRE_GPU_BLEND();
    const OrthoMosaic cpu = run(Blending::Mosaic, false);
    const std::uint64_t before = gpu::failure_count();
    ortho::blend_gpu_force_failure(true);
    const OrthoMosaic fallback = run(Blending::Mosaic, true);
    ortho::blend_gpu_force_failure(false);
    EXPECT_EQ(gpu::failure_count(), before + 1);
    EXPECT_EQ(cpu.rgb, fallback.rgb);
    EXPECT_EQ(cpu.valid, fallback.valid);
    // The hook is consumed: the next request uses the device again and absorbs nothing.
    const OrthoMosaic again = run(Blending::Mosaic, true);
    EXPECT_EQ(gpu::failure_count(), before + 1);
    EXPECT_LE(compare(cpu, again).max_abs, 4);
}

TEST(BlendGpu, DeterministicRunToRun) {
    REQUIRE_GPU_BLEND();
    const OrthoMosaic first = run(Blending::Mosaic, true);
    const OrthoMosaic second = run(Blending::Mosaic, true);
    EXPECT_EQ(first.rgb, second.rgb);
    EXPECT_EQ(first.valid, second.valid);
}

TEST(BlendGpu, DefaultOutputIsTheHostPath) {
    // Omitting the flag and passing false are the same call, byte for byte.
    const OrthoMosaic omitted =
        ortho::blend(kWidth, kHeight, scene().tiles, scene().labels, Blending::Mosaic);
    const OrthoMosaic explicit_false = run(Blending::Mosaic, false);
    EXPECT_EQ(omitted.rgb, explicit_false.rgb);
    EXPECT_EQ(omitted.valid, explicit_false.valid);
}

TEST(BlendGpu, TimingAgainstCpu) {
    REQUIRE_GPU_BLEND();
    const std::shared_ptr<gpu::Context> context = gpu::default_context();
    const auto seconds = [](auto&& fn) {
        const auto start = std::chrono::steady_clock::now();
        fn();
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    (void)run(Blending::Mosaic, true);  // warm the pipelines and memory pools
    double device_best = 1e30;
    double cpu_best = 1e30;
    for (int rep = 0; rep < 2; ++rep) {
        device_best = std::min(device_best, seconds([] { (void)run(Blending::Mosaic, true); }));
        cpu_best = std::min(cpu_best, seconds([] { (void)run(Blending::Mosaic, false); }));
    }
    const double speedup = cpu_best / device_best;
    std::fprintf(stderr, "[ TIMING ] mosaic blend %dx%d: cpu %.3f s, device %.3f s, %.2fx\n",
                 kWidth, kHeight, cpu_best, device_best, speedup);
    RecordProperty("speedup", std::to_string(speedup));
    ADD_FAILURE() << "MEASURE timing device=" << context->info().name << " cpu=" << cpu_best << " gpu=" << device_best << " speedup=" << speedup;
    if (test::perf_asserts_enabled()) {
        EXPECT_GE(speedup, 1.2);
    }
}

}  // namespace
}  // namespace alphashape
