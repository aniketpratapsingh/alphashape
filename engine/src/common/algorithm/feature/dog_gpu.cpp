#include "common/algorithm/feature/dog_gpu.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "gpu/gpu.hpp"

// GPU scale-space build: the Gaussian and DoG levels of dog_detector.cpp's
// reference build, computed on the gpu:: layer.
//
// Scheme. Each Gaussian level is the previous one blurred by an incremental
// sigma (dog_level_sigmas), exactly as the host does it. A level is three
// dispatches in one submission: a horizontal pass, a vertical pass and the
// difference with the previous level (the DoG level). The kernel weights are
// the host's own normalised floats (gaussian_kernel), uploaded once, and the
// shader sums the taps in the host's order with clamped edge indices, so the
// device result agrees with the host to float rounding and the extremum search
// that follows makes the same decisions. The shader loop is bounded by the
// per-level radius, clamped to kMaxRadius on the host and again in the shader.
//
// Memory. Octaves are processed one at a time on three buffers sized for the
// first octave: the current level, the next level, and a scratch that holds the
// horizontal pass and then the DoG level (the horizontal result is dead by the
// time the difference is written). The levels go back to the host after each
// step, because the descriptor and the extremum search read them there; the
// next octave's base is the host-side downsample of level S, uploaded into the
// same buffers.

namespace alphashape {
namespace {

namespace g = alphashape::gpu;

/// Largest blur radius the shader's tap loop accepts (MAX_RADIUS in dog_blur.comp).
constexpr int kMaxRadius = 16;
/// Weights reserved per level in the weight buffer (2 * kMaxRadius + 1).
constexpr std::size_t kWeightStride = 2 * kMaxRadius + 1;
/// Gaussian levels per octave: scales_per_octave + 3, at most this many.
constexpr int kMaxLevels = 6;
constexpr int kMaxOctaves = 8;
/// Largest supported image: 24 * 2^20 pixels, each side at most kMaxSide.
constexpr long long kMaxPixels = 24LL * 1024 * 1024;
constexpr int kMaxSide = 16384;
constexpr std::uint32_t kLocalSize = 64;  // local_size_x of both kernels

std::atomic<bool> g_force_failure{false};
// DetectFeatures runs several frames at once. One device build at a time keeps
// the device memory to a single set of buffers and the submissions strictly
// sequential; the host-side work of the other frames carries on meanwhile.
// This also works around an undiagnosed hang on llvmpipe when device builds ran
// concurrently (the TvFusionGpu slow-gpu sanitizer lane); finding the root cause
// in the GPU layer is a known follow-up.
std::mutex g_build_mutex;  // exposed as feature_device_mutex()

/// Byte-for-byte the Params block of dog_blur.comp.
struct BlurParams {
    std::uint32_t w;
    std::uint32_t h;
    std::uint32_t radius;
    std::uint32_t vertical;
    std::uint32_t weight_offset;
    std::uint32_t weight_count;
};
static_assert(sizeof(BlurParams) == 24, "BlurParams must match the GLSL push-constant size");

/// Byte-for-byte the Params block of dog_diff.comp.
struct DiffParams {
    std::uint32_t w;
    std::uint32_t h;
};
static_assert(sizeof(DiffParams) == 8, "DiffParams must match the GLSL push-constant size");

std::array<std::uint32_t, 3> image_groups(int w, int h) {
    return {(static_cast<std::uint32_t>(w) + kLocalSize - 1) / kLocalSize,
            static_cast<std::uint32_t>(h), 1};
}

bool sigmas_supported(const DogParams& params) {
    if (params.scales_per_octave < 1 || params.scales_per_octave + 3 > kMaxLevels) {
        return false;
    }
    if (!(params.base_sigma > params.assumed_blur)) {
        return false;
    }
    for (const float sigma : dog_level_sigmas(params)) {
        // NaN fails the first comparison; an oversize kernel falls to the host.
        if (!(sigma > 0.0F) || gaussian_kernel(sigma).size() > kWeightStride) {
            return false;
        }
    }
    return true;
}

class OctaveBuilder {
public:
    OctaveBuilder(g::Context& context, const DogParams& params, const FloatImage& luminance)
        : context_(context),
          sigmas_(dog_level_sigmas(params)),
          width_(luminance.width()),
          height_(luminance.height()) {
        const std::size_t bytes = pixel_count() * sizeof(float);
        a_ = std::make_unique<g::Buffer>(g::make_buffer(context_, bytes, g::MemoryKind::DeviceLocal));
        b_ = std::make_unique<g::Buffer>(g::make_buffer(context_, bytes, g::MemoryKind::DeviceLocal));
        c_ = std::make_unique<g::Buffer>(g::make_buffer(context_, bytes, g::MemoryKind::DeviceLocal));
        a_->upload(luminance.pixels().data(), bytes);

        // One padded kernel per level, indexed by level number.
        std::vector<float> weights(sigmas_.size() * kWeightStride, 0.0F);
        for (std::size_t level = 0; level < sigmas_.size(); ++level) {
            const std::vector<float> kernel = gaussian_kernel(sigmas_[level]);
            radii_.push_back(static_cast<std::uint32_t>(kernel.size() / 2));
            std::copy(kernel.begin(), kernel.end(),
                      weights.begin() + static_cast<std::ptrdiff_t>(level * kWeightStride));
        }
        weights_ = std::make_unique<g::Buffer>(
            g::Buffer::of(context_, weights, g::MemoryKind::DeviceLocal));
        weight_count_ = static_cast<std::uint32_t>(weights.size());
    }

    /// The octave-0 base: the input blurred up to base_sigma. Leaves it resident
    /// as the current level and returns the host copy.
    FloatImage build_base() {
        std::vector<g::Dispatch> dispatches;
        dispatches.push_back(blur_dispatch(*a_, *c_, 0, false));
        dispatches.push_back(blur_dispatch(*c_, *b_, 0, true));
        g::run(context_, dispatches);
        cur_ = b_.get();
        next_ = a_.get();
        scratch_ = c_.get();
        return download(*cur_);
    }

    /// Makes `base` (the next octave's level 0, already half size) resident.
    void set_base(const FloatImage& base) {
        width_ = base.width();
        height_ = base.height();
        cur_->upload(base.pixels().data(), pixel_count() * sizeof(float));
    }

    /// Builds levels 1..S+2 of the octave whose level 0 is resident, appending
    /// each Gaussian level and the DoG level below it.
    void build_octave(std::vector<FloatImage>& levels, std::vector<FloatImage>& dogs) {
        for (std::size_t level = 1; level < sigmas_.size(); ++level) {
            std::vector<g::Dispatch> dispatches;
            dispatches.push_back(blur_dispatch(*cur_, *scratch_, level, false));
            dispatches.push_back(blur_dispatch(*scratch_, *next_, level, true));
            dispatches.push_back(diff_dispatch(*cur_, *next_, *scratch_));
            g::run(context_, dispatches);
            levels.push_back(download(*next_));
            dogs.push_back(download(*scratch_));
            std::swap(cur_, next_);
        }
    }

private:
    std::size_t pixel_count() const {
        return static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_);
    }

    FloatImage download(const g::Buffer& buffer) const {
        FloatImage image(width_, height_);
        buffer.download(image.pixels().data(), pixel_count() * sizeof(float));
        return image;
    }

    g::Dispatch blur_dispatch(const g::Buffer& src, const g::Buffer& dst, std::size_t level,
                              bool vertical) const {
        BlurParams params{};
        params.w = static_cast<std::uint32_t>(width_);
        params.h = static_cast<std::uint32_t>(height_);
        params.radius = std::min<std::uint32_t>(radii_[level], kMaxRadius);
        params.vertical = vertical ? 1U : 0U;
        params.weight_offset = static_cast<std::uint32_t>(level * kWeightStride);
        params.weight_count = weight_count_;
        g::Dispatch dispatch;
        dispatch.kernel = "dog_blur";
        dispatch.buffers = {&src, &dst, weights_.get()};
        dispatch.push_constants = g::push(params);
        dispatch.groups = image_groups(width_, height_);
        return dispatch;
    }

    g::Dispatch diff_dispatch(const g::Buffer& finer, const g::Buffer& coarser,
                              const g::Buffer& out) const {
        const DiffParams params{static_cast<std::uint32_t>(width_),
                                static_cast<std::uint32_t>(height_)};
        g::Dispatch dispatch;
        dispatch.kernel = "dog_diff";
        dispatch.buffers = {&finer, &coarser, &out};
        dispatch.push_constants = g::push(params);
        dispatch.groups = image_groups(width_, height_);
        return dispatch;
    }

    g::Context& context_;
    std::vector<float> sigmas_;
    std::vector<std::uint32_t> radii_;
    std::uint32_t weight_count_ = 0;
    int width_;
    int height_;
    std::unique_ptr<g::Buffer> a_;
    std::unique_ptr<g::Buffer> b_;
    std::unique_ptr<g::Buffer> c_;
    std::unique_ptr<g::Buffer> weights_;
    g::Buffer* cur_ = nullptr;
    g::Buffer* next_ = nullptr;
    g::Buffer* scratch_ = nullptr;
};

}  // namespace

bool dog_gpu_supported(int width, int height, const DogParams& params) {
    if (!g::available() || !g::enabled()) {
        return false;
    }
    if (width <= 0 || height <= 0 || width > kMaxSide || height > kMaxSide ||
        static_cast<long long>(width) * static_cast<long long>(height) > kMaxPixels) {
        return false;
    }
    if (params.max_octaves < 1 || dog_octave_count(width, height, params) > kMaxOctaves) {
        return false;
    }
    return sigmas_supported(params);
}

void dog_gpu_force_failure(bool value) { g_force_failure.store(value); }

std::mutex& feature_device_mutex() { return g_build_mutex; }

ScaleSpace build_scale_space_device(const FloatImage& luminance, const DogParams& params) {
    if (g_force_failure.exchange(false)) {
        throw g::Error("DoG scale space: forced device failure (test hook)");
    }
    const int octaves = dog_octave_count(luminance.width(), luminance.height(), params);
    if (octaves < 1 || octaves > kMaxOctaves || !sigmas_supported(params) ||
        luminance.width() > kMaxSide || luminance.height() > kMaxSide ||
        static_cast<long long>(luminance.width()) * luminance.height() > kMaxPixels) {
        throw g::Error("DoG scale space: image or parameters outside the device limits");
    }
    const std::lock_guard<std::mutex> build_lock(g_build_mutex);
    const std::shared_ptr<g::Context> context = g::default_context();
    if (context == nullptr) {
        throw g::Error("DoG scale space: no GPU context");
    }

    ScaleSpace space;
    space.scales_per_octave = params.scales_per_octave;
    space.base_sigma = params.base_sigma;

    OctaveBuilder builder(*context, params, luminance);
    FloatImage base = builder.build_base();
    for (int o = 0; o < octaves; ++o) {
        if (o > 0) {
            // Level S has twice the base blur; halving it gives the next base.
            base = dog_downsample_half(
                space.gaussians.back()[static_cast<std::size_t>(params.scales_per_octave)]);
            builder.set_base(base);
        }
        std::vector<FloatImage> levels;
        std::vector<FloatImage> dogs;
        levels.reserve(static_cast<std::size_t>(params.scales_per_octave + 3));
        dogs.reserve(static_cast<std::size_t>(params.scales_per_octave + 2));
        levels.push_back(base);
        builder.build_octave(levels, dogs);
        space.gaussians.push_back(std::move(levels));
        space.dogs.push_back(std::move(dogs));
    }
    return space;
}

}  // namespace alphashape
