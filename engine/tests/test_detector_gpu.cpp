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
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "common/algorithm/feature/dog_detector.hpp"
#include "common/algorithm/feature/dog_gpu.hpp"
#include "common/algorithm/feature/mldb_descriptor.hpp"
#include "common/algorithm/feature/mldb_gpu.hpp"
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

/// The first `limit` detections of a scale space (the detector's order is
/// deterministic), enough to exercise every octave the picture produces.
std::vector<Detection> some_detections(const DogDetector& detector, const ScaleSpace& space,
                                       std::size_t limit) {
    std::vector<Detection> all = detector.detect(space);
    if (all.size() > limit) {
        all.resize(limit);
    }
    return all;
}

struct DescriptorAgreement {
    std::size_t descriptors = 0;
    std::size_t identical_descriptors = 0;
    std::size_t bytes = 0;
    std::size_t identical_bytes = 0;
};

DescriptorAgreement compare_descriptors(const std::vector<Descriptor>& a,
                                        const std::vector<Descriptor>& b) {
    DescriptorAgreement out;
    out.descriptors = a.size();
    for (std::size_t i = 0; i < a.size(); ++i) {
        std::size_t same = 0;
        for (std::size_t k = 0; k < Descriptor::kBytes; ++k) {
            if (a[i].bytes[k] == b[i].bytes[k]) ++same;
        }
        out.bytes += Descriptor::kBytes;
        out.identical_bytes += same;
        if (same == Descriptor::kBytes) ++out.identical_descriptors;
    }
    return out;
}

// True when the device descriptors matched the host's bit for bit on every
// fixture on every platform this suite has run on. The spec's fallback bound
// (at most 0.5% of bytes differing) is kept below for the day it is not.
constexpr bool kExpectBitIdentical = true;

TEST(DetectorGpu, DescriptorsBitIdenticalToCpu) {
    REQUIRE_GPU_DOG();
    const DogDetector detector(gpu_params());
    DescriptorAgreement total;
    for (const std::string& name : fixture_names()) {
        const FloatImage luminance = load_luminance(name);
        // Both a host-built and a device-built scale space must describe the same.
        const ScaleSpace host_space = build_on_host(detector, luminance);
        const ScaleSpace device_space = detector.build_scale_space(luminance);
        for (const ScaleSpace* space : {&host_space, &device_space}) {
            const std::vector<Detection> detections = some_detections(detector, *space, 5000);
            ASSERT_GT(detections.size(), 20U) << name;
            ASSERT_TRUE(mldb_gpu_supported(*space, detections)) << name;
            const std::vector<Descriptor> cpu = compute_mldb(*space, detections);
            const std::vector<Descriptor> device = describe_device(*space, detections);
            ASSERT_EQ(device.size(), cpu.size());
            const DescriptorAgreement agreement = compare_descriptors(cpu, device);
            std::fprintf(stderr,
                         "[ MLDB    ] %s (%s space): %zu descriptors, %.4f%% identical (%zu/%zu), "
                         "%.4f%% of bytes identical (%zu/%zu)\n",
                         name.c_str(), space == &host_space ? "host" : "device",
                         agreement.descriptors,
                         100.0 * static_cast<double>(agreement.identical_descriptors) /
                             static_cast<double>(agreement.descriptors),
                         agreement.identical_descriptors, agreement.descriptors,
                         100.0 * static_cast<double>(agreement.identical_bytes) /
                             static_cast<double>(agreement.bytes),
                         agreement.identical_bytes, agreement.bytes);
            if (agreement.identical_descriptors != agreement.descriptors) {
                std::size_t zero = 0;
                for (const Descriptor& d : device) {
                    bool all_zero = true;
                    for (const std::uint8_t byte : d.bytes) all_zero = all_zero && byte == 0;
                    if (all_zero) ++zero;
                }
                std::fprintf(stderr, "[ MLDB    ] %zu all-zero device descriptors; first pair:\n", zero);
                {
                    const std::vector<std::uint32_t> dbg = mldb_gpu_debug_words();
                    const auto f = [&](std::size_t i) {
                        float v;
                        std::memcpy(&v, &dbg[i], sizeof(v));
                        return static_cast<double>(v);
                    };
                    std::fprintf(stderr, "DBG means:");
                    for (std::size_t k = 0; k < 98; ++k) std::fprintf(stderr, " %.6g", f(k));
                    std::fprintf(stderr, "\nDBG patch:");
                    for (std::size_t k = 0; k < 24; ++k) std::fprintf(stderr, " %.6g", f(100 + k));
                    std::fprintf(stderr, "\nDBG du:");
                    for (std::size_t k = 0; k < 24; ++k) std::fprintf(stderr, " %.6g", f(130 + k));
                    std::fprintf(stderr, "\nDBG dv:");
                    for (std::size_t k = 0; k < 24; ++k) std::fprintf(stderr, " %.6g", f(160 + k));
                    std::fprintf(stderr, "\nDBG t0 rcp64 kp:");
                    std::fprintf(stderr, " %.6g %.6g", f(190), f(191));
                    for (std::size_t k = 192; k < 198; ++k) std::fprintf(stderr, " %.6g", f(k));
                    std::fprintf(stderr, "\n");
                }
                for (const Descriptor* d : {&cpu[0], &device[0]}) {
                    for (const std::uint8_t byte : d->bytes) std::fprintf(stderr, "%02x", byte);
                    std::fprintf(stderr, "\n");
                }
            }
            total.descriptors += agreement.descriptors;
            total.identical_descriptors += agreement.identical_descriptors;
            total.bytes += agreement.bytes;
            total.identical_bytes += agreement.identical_bytes;
        }
    }
    std::fprintf(stderr, "[ MLDB    ] all fixtures: %.4f%% of descriptors and %.4f%% of bytes identical\n",
                 100.0 * static_cast<double>(total.identical_descriptors) /
                     static_cast<double>(total.descriptors),
                 100.0 * static_cast<double>(total.identical_bytes) /
                     static_cast<double>(total.bytes));
    RecordProperty("identical_descriptors", std::to_string(total.identical_descriptors));
    RecordProperty("descriptors", std::to_string(total.descriptors));
    RecordProperty("identical_bytes", std::to_string(total.identical_bytes));
    RecordProperty("bytes", std::to_string(total.bytes));
    if (kExpectBitIdentical) {
        EXPECT_EQ(total.identical_descriptors, total.descriptors);
        EXPECT_EQ(total.identical_bytes, total.bytes);
    } else {
        EXPECT_LE(static_cast<double>(total.bytes - total.identical_bytes),
                  0.005 * static_cast<double>(total.bytes));
    }
}

TEST(DetectorGpu, DescriptorFallbackOnFailure) {
    REQUIRE_GPU_DOG();
    const DogDetector detector(gpu_params());
    const FloatImage luminance = load_luminance("scene_2.jpg");
    const ScaleSpace space = build_on_host(detector, luminance);
    const std::vector<Detection> detections = some_detections(detector, space, 500);
    ASSERT_GT(detections.size(), 20U);
    ASSERT_TRUE(mldb_gpu_supported(space, detections));
    const std::vector<Descriptor> reference = compute_mldb(space, detections);

    MldbParams params;
    params.use_gpu = true;
    const std::uint64_t before = gpu::failure_count();
    mldb_gpu_force_failure(true);
    const std::vector<Descriptor> fallback = compute_mldb(space, detections, params);
    mldb_gpu_force_failure(false);
    EXPECT_EQ(gpu::failure_count(), before + 1);
    // The fallback is the host computation, byte for byte.
    EXPECT_TRUE(fallback == reference);

    // The hook is one-shot: the next call runs on the device again and counts nothing.
    const std::uint64_t after = gpu::failure_count();
    const std::vector<Descriptor> again = compute_mldb(space, detections, params);
    EXPECT_EQ(gpu::failure_count(), after);
    ASSERT_EQ(again.size(), reference.size());

    // Without the switch the device is never involved, even with the hook armed.
    mldb_gpu_force_failure(true);
    const std::vector<Descriptor> off = compute_mldb(space, detections);
    mldb_gpu_force_failure(false);
    EXPECT_EQ(gpu::failure_count(), after);
    EXPECT_TRUE(off == reference);
}

TEST(DetectorGpu, DescriptorSupportLimits) {
    const DogDetector detector(gpu_params());
    const FloatImage luminance = load_luminance("scene_0.jpg");
    const ScaleSpace space = build_on_host(detector, luminance);
    std::vector<Detection> detections = some_detections(detector, space, 50);
    ASSERT_FALSE(detections.empty());
    EXPECT_FALSE(mldb_gpu_supported(space, {}));  // nothing to describe
    if (!gpu::available()) {
        EXPECT_FALSE(mldb_gpu_supported(space, detections));
        return;
    }
    EXPECT_TRUE(mldb_gpu_supported(space, detections));
    MldbParams other_grid;
    other_grid.samples = 12;
    EXPECT_FALSE(mldb_gpu_supported(space, detections, other_grid));
    detections.front().layer = 99;  // no such level
    EXPECT_FALSE(mldb_gpu_supported(space, detections));
}

TEST(DetectorGpu, DescriptorTimingAgainstCpu) {
    REQUIRE_GPU_DOG();
    const std::shared_ptr<gpu::Context> context = gpu::default_context();
    if (context != nullptr && gpu::is_software_device(context->info())) {
        GTEST_SKIP() << "needs a hardware GPU, found " << context->info().name;
    }
    const DogDetector detector(gpu_params());
    const FloatImage picture = synthetic_picture(2048, 1536);
    const ScaleSpace space = detector.build_scale_space(picture);
    const std::vector<Detection> detections = some_detections(detector, space, 5000);
    ASSERT_GT(detections.size(), 1000U);
    const auto seconds = [](auto&& fn) {
        const auto start = std::chrono::steady_clock::now();
        fn();
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    (void)describe_device(space, detections);  // warm the pipeline
    double device_best = 1e30;
    double cpu_best = 1e30;
    for (int run = 0; run < 3; ++run) {
        device_best = std::min(device_best, seconds([&] { (void)describe_device(space, detections); }));
        cpu_best = std::min(cpu_best, seconds([&] { (void)compute_mldb(space, detections); }));
    }
    const double speedup = cpu_best / device_best;
    std::fprintf(stderr, "[ TIMING ] %zu descriptors: cpu %.4f s, device %.4f s, %.2fx\n",
                 detections.size(), cpu_best, device_best, speedup);
    RecordProperty("cpu_seconds", std::to_string(cpu_best));
    RecordProperty("device_seconds", std::to_string(device_best));
    RecordProperty("speedup", std::to_string(speedup));
    if (test::perf_asserts_enabled()) {
        EXPECT_GE(speedup, 1.2);
    }
}

}  // namespace
}  // namespace alphashape
