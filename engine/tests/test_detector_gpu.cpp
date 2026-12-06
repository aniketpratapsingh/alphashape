// GPU scale-space tests (M10). The device builds the Gaussian and DoG levels;
// the extremum search stays on the host, so these compare the host reference
// build (GPU switched off) with the device build on the same pictures.
//
// Every device test skips with a reason when the layer is unavailable, so the
// suite runs unchanged on a host without a Vulkan device. ParallelBlurMatchesSerial
// needs no device.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "common/algorithm/feature/dog_detector.hpp"
#include "common/algorithm/feature/dog_gpu.hpp"
#include "gpu/gpu.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "perf_gate.hpp"

#if defined(ALPHASHAPE_HAVE_OPENMP)
#include <omp.h>
#endif

namespace alphashape {
namespace {

namespace fs = std::filesystem;

#ifdef ALPHASHAPE_DATA_DIR
const fs::path kDataDir = ALPHASHAPE_DATA_DIR;
#else
const fs::path kDataDir = fs::path(__FILE__).parent_path().parent_path() / "data";
#endif

#define REQUIRE_GPU_DOG()                              \
    do {                                               \
        if (!gpu::available()) {                       \
            GTEST_SKIP() << gpu::unavailable_reason(); \
        }                                              \
    } while (false)

DogParams gpu_params() {
    DogParams params;
    params.use_gpu = true;
    return params;
}

FloatImage load_luminance(const std::string& name) {
    return read_image((kDataDir / name).string()).to_luminance();
}

const std::vector<std::string>& fixture_names() {
    static const std::vector<std::string> names = {"scene_0.jpg", "scene_1.jpg", "aerial_r0c0.jpg"};
    return names;
}

/// Runs a scope with the device layer switched off (the host reference build).
struct DeviceOff {
    bool previous = gpu::enabled();
    DeviceOff() { gpu::set_enabled(false); }
    ~DeviceOff() { gpu::set_enabled(previous); }
    DeviceOff(const DeviceOff&) = delete;
    DeviceOff& operator=(const DeviceOff&) = delete;
};

ScaleSpace build_on_host(const DogDetector& detector, const FloatImage& luminance) {
    const DeviceOff off;
    return detector.build_scale_space(luminance);
}

bool same_pixels(const FloatImage& a, const FloatImage& b) {
    return a.width() == b.width() && a.height() == b.height() && a.pixels() == b.pixels();
}

bool same_space(const ScaleSpace& a, const ScaleSpace& b) {
    if (a.octaves() != b.octaves()) return false;
    for (std::size_t o = 0; o < a.gaussians.size(); ++o) {
        if (a.gaussians[o].size() != b.gaussians[o].size() || a.dogs[o].size() != b.dogs[o].size()) {
            return false;
        }
        for (std::size_t i = 0; i < a.gaussians[o].size(); ++i) {
            if (!same_pixels(a.gaussians[o][i], b.gaussians[o][i])) return false;
        }
        for (std::size_t i = 0; i < a.dogs[o].size(); ++i) {
            if (!same_pixels(a.dogs[o][i], b.dogs[o][i])) return false;
        }
    }
    return true;
}

float max_abs_difference(const FloatImage& a, const FloatImage& b) {
    float worst = 0.0F;
    for (std::size_t i = 0; i < a.pixels().size(); ++i) {
        worst = std::max(worst, std::abs(a.pixels()[i] - b.pixels()[i]));
    }
    return worst;
}

/// A deterministic textured picture for the timing test: smooth waves plus a
/// hashed speckle, so every octave has plenty of blobs.
FloatImage synthetic_picture(int width, int height) {
    FloatImage image(width, height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float wave = 0.5F + 0.25F * std::sin(0.031F * static_cast<float>(x)) *
                                          std::cos(0.047F * static_cast<float>(y));
            std::uint32_t h = static_cast<std::uint32_t>(x) * 73856093U ^
                              static_cast<std::uint32_t>(y) * 19349663U;
            h ^= h >> 13;
            h *= 0x5bd1e995U;
            h ^= h >> 15;
            image.at(x, y) = wave + 0.2F * (static_cast<float>(h & 0xFFFFU) / 65535.0F - 0.5F);
        }
    }
    return image;
}

TEST(DetectorGpu, ParallelBlurMatchesSerial) {
    const FloatImage image = load_luminance("scene_0.jpg");
    ASSERT_FALSE(image.empty());
#if defined(ALPHASHAPE_HAVE_OPENMP)
    const int saved_threads = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
    const FloatImage serial_small = gaussian_blur(image, 1.2F);
    const FloatImage serial_large = gaussian_blur(image, 3.1F);
#if defined(ALPHASHAPE_HAVE_OPENMP)
    omp_set_num_threads(4);
#endif
    const FloatImage parallel_small = gaussian_blur(image, 1.2F);
    const FloatImage parallel_large = gaussian_blur(image, 3.1F);
#if defined(ALPHASHAPE_HAVE_OPENMP)
    omp_set_num_threads(saved_threads);
#endif
    EXPECT_TRUE(same_pixels(serial_small, parallel_small));
    EXPECT_TRUE(same_pixels(serial_large, parallel_large));

    // The whole host scale space and its detections are thread-count independent.
    const DogDetector detector(gpu_params());
#if defined(ALPHASHAPE_HAVE_OPENMP)
    omp_set_num_threads(1);
#endif
    const ScaleSpace serial_space = build_on_host(detector, image);
#if defined(ALPHASHAPE_HAVE_OPENMP)
    omp_set_num_threads(4);
#endif
    const ScaleSpace parallel_space = build_on_host(detector, image);
#if defined(ALPHASHAPE_HAVE_OPENMP)
    omp_set_num_threads(saved_threads);
#endif
    EXPECT_TRUE(same_space(serial_space, parallel_space));
}

TEST(DetectorGpu, SupportLimits) {
    const DogParams params = gpu_params();
    if (!gpu::available()) {
        EXPECT_FALSE(dog_gpu_supported(480, 360, params));
        return;
    }
    EXPECT_TRUE(dog_gpu_supported(480, 360, params));
    EXPECT_FALSE(dog_gpu_supported(0, 360, params));
    EXPECT_FALSE(dog_gpu_supported(8000, 6000, params));   // 48 Mpx
    EXPECT_FALSE(dog_gpu_supported(20000, 100, params));   // side over 16384
    DogParams many_levels = params;
    many_levels.scales_per_octave = 4;                      // 7 Gaussian levels
    EXPECT_FALSE(dog_gpu_supported(480, 360, many_levels));
    DogParams wide = params;
    wide.base_sigma = 20.0F;                                 // kernel past the shader bound
    EXPECT_FALSE(dog_gpu_supported(480, 360, wide));
}

TEST(DetectorGpu, MatchesCpuPyramid) {
    REQUIRE_GPU_DOG();
    const DogDetector detector(gpu_params());
    for (const std::string& name : fixture_names()) {
        const FloatImage luminance = load_luminance(name);
        const ScaleSpace cpu = build_on_host(detector, luminance);
        const ScaleSpace device = detector.build_scale_space(luminance);
        ASSERT_EQ(device.octaves(), cpu.octaves()) << name;
        for (int o = 0; o < cpu.octaves(); ++o) {
            const auto idx = static_cast<std::size_t>(o);
            ASSERT_EQ(device.gaussians[idx].size(), cpu.gaussians[idx].size());
            ASSERT_EQ(device.dogs[idx].size(), cpu.dogs[idx].size());
            for (std::size_t i = 0; i < cpu.gaussians[idx].size(); ++i) {
                ASSERT_EQ(device.gaussians[idx][i].width(), cpu.gaussians[idx][i].width());
                ASSERT_EQ(device.gaussians[idx][i].height(), cpu.gaussians[idx][i].height());
                EXPECT_LT(max_abs_difference(device.gaussians[idx][i], cpu.gaussians[idx][i]), 1e-4F)
                    << name << " octave " << o << " level " << i;
            }
            for (std::size_t i = 0; i < cpu.dogs[idx].size(); ++i) {
                EXPECT_LT(max_abs_difference(device.dogs[idx][i], cpu.dogs[idx][i]), 1e-4F)
                    << name << " octave " << o << " dog " << i;
            }
        }
    }
}

TEST(DetectorGpu, MatchesCpuKeypointCount) {
    REQUIRE_GPU_DOG();
    const DogDetector detector(gpu_params());
    for (const std::string& name : fixture_names()) {
        const FloatImage luminance = load_luminance(name);
        const std::vector<Detection> cpu = detector.detect(build_on_host(detector, luminance));
        const std::vector<Detection> device = detector.detect(detector.build_scale_space(luminance));
        ASSERT_GT(cpu.size(), 20U) << name << ": fixture should give the detector something to do";
        const double allowed = std::max(1.0, 0.005 * static_cast<double>(cpu.size()));
        EXPECT_LE(std::abs(static_cast<double>(device.size()) - static_cast<double>(cpu.size())),
                  allowed)
            << name << ": cpu " << cpu.size() << " device " << device.size();
    }
}

TEST(DetectorGpu, MatchesCpuPositions) {
    REQUIRE_GPU_DOG();
    const DogDetector detector(gpu_params());
    std::size_t shared = 0;
    std::size_t close = 0;
    for (const std::string& name : fixture_names()) {
        const FloatImage luminance = load_luminance(name);
        const std::vector<Detection> cpu = detector.detect(build_on_host(detector, luminance));
        const std::vector<Detection> device = detector.detect(detector.build_scale_space(luminance));
        // Pair each device detection with the nearest host detection of the same
        // octave and layer; one inside a pixel is the same keypoint.
        for (const Detection& d : device) {
            float best = 1e30F;
            for (const Detection& c : cpu) {
                if (c.octave != d.octave || c.layer != d.layer) continue;
                const float dx = c.keypoint.x - d.keypoint.x;
                const float dy = c.keypoint.y - d.keypoint.y;
                best = std::min(best, std::sqrt(dx * dx + dy * dy));
            }
            if (best > 1.0F) continue;
            ++shared;
            if (best <= 0.01F) ++close;
        }
    }
    ASSERT_GT(shared, 50U);
    EXPECT_GE(static_cast<double>(close), 0.99 * static_cast<double>(shared))
        << close << " of " << shared << " shared keypoints within 0.01 px";
}

TEST(DetectorGpu, DeterministicRunToRun) {
    REQUIRE_GPU_DOG();
    const DogDetector detector(gpu_params());
    const FloatImage luminance = load_luminance("scene_1.jpg");
    const ScaleSpace first = detector.build_scale_space(luminance);
    const ScaleSpace second = detector.build_scale_space(luminance);
    EXPECT_TRUE(same_space(first, second));
    const std::vector<Detection> a = detector.detect(first);
    const std::vector<Detection> b = detector.detect(second);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_TRUE(a[i].keypoint == b[i].keypoint) << "detection " << i;
    }
}

TEST(DetectorGpu, ForcedFailureFallsBackAndCounts) {
    REQUIRE_GPU_DOG();
    const DogDetector detector(gpu_params());
    const FloatImage luminance = load_luminance("scene_2.jpg");
    ASSERT_TRUE(dog_gpu_supported(luminance.width(), luminance.height(), detector.params()));

    const std::uint64_t before = gpu::failure_count();
    dog_gpu_force_failure(true);
    const ScaleSpace fallback = detector.build_scale_space(luminance);
    dog_gpu_force_failure(false);
    EXPECT_EQ(gpu::failure_count(), before + 1);
    // The fallback is the host build, bit for bit.
    EXPECT_TRUE(same_space(fallback, build_on_host(detector, luminance)));

    // The hook is one-shot: the next build runs on the device again.
    const std::uint64_t after = gpu::failure_count();
    const ScaleSpace again = detector.build_scale_space(luminance);
    EXPECT_EQ(gpu::failure_count(), after);
    EXPECT_EQ(again.octaves(), fallback.octaves());
}

TEST(DetectorGpu, TimingAgainstCpu) {
    REQUIRE_GPU_DOG();
    const std::shared_ptr<gpu::Context> context = gpu::default_context();
    if (context != nullptr && gpu::is_software_device(context->info())) {
        GTEST_SKIP() << "needs a hardware GPU, found " << context->info().name;
    }
    const DogDetector detector(gpu_params());
    const FloatImage picture = synthetic_picture(4096, 3072);  // 12.6 Mpx
    const auto seconds = [](auto&& fn) {
        const auto start = std::chrono::steady_clock::now();
        fn();
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    // One untimed device build warms the pipelines and the memory pools.
    (void)detector.build_scale_space(picture);
    double device_best = 1e30;
    double cpu_best = 1e30;
    for (int run = 0; run < 2; ++run) {
        device_best = std::min(device_best, seconds([&] { (void)detector.build_scale_space(picture); }));
        cpu_best = std::min(cpu_best, seconds([&] { (void)build_on_host(detector, picture); }));
    }
    const double speedup = cpu_best / device_best;
    std::fprintf(stderr, "[ TIMING ] scale space 12.6 Mpx: cpu %.3f s, device %.3f s, %.2fx\n",
                 cpu_best, device_best, speedup);
    RecordProperty("cpu_seconds", std::to_string(cpu_best));
    RecordProperty("device_seconds", std::to_string(device_best));
    RecordProperty("speedup", std::to_string(speedup));
    if (test::perf_asserts_enabled()) {
        EXPECT_GE(speedup, 1.2);
    }
}

}  // namespace
}  // namespace alphashape
