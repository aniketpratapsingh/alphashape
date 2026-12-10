#include "common/algorithm/elevation/tgv_gpu.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/log.hpp"
#include "gpu/gpu.hpp"

// GPU TGV^2 denoising: the same iteration as run_primal_dual() in
// tgv_denoise.cpp, on the gpu:: layer.
//
// Device loop. tgv_dual.comp is the dual ascent + projection, tgv_primal.comp the
// primal prox + w update + over-relaxed extrapolation; both are transcribed from
// the CPU solver including the zero-last-row/column forward differences and
// their exact transposes. Each kernel reads only fields the other one writes (or
// its own cell), so no ping-pong copies are needed. The iterate x_bar starts at
// zero, as on the CPU.
//
// Stopping. The CPU checks "RMS change of u / (RMS|u| + 1) < tolerance" every 10
// iterations. Here the loop is host-driven in batches of up to 10 iterations; the
// last primal dispatch of a batch writes per-workgroup partial sums of (x - x_old)^2
// and x^2, tgv_reduce folds them to at most 1024 pairs and the host sums those in
// double, so the decision is the CPU's. One gpu::run_batched call carries a batch,
// which bounds every submission.
//
// Layout. Four storage buffers hold the fields as planes of n floats: U = {x,
// x_bar, f, c}, W = {w1, w2, w1_old, w2_old, w1_bar, w2_bar}, P = {p1, p2},
// Q = {q11, q22, q12}. Each dispatch index is checked against width/height in the
// kernel; every other access is a neighbour read inside the grid.
namespace alphashape::elevation {
namespace {

namespace g = alphashape::gpu;

constexpr int kMaxSide = 4096;
constexpr int kCheckEvery = 10;  // the CPU's convergence cadence
constexpr std::uint32_t kLocal = 16;  // tgv_dual / tgv_primal workgroup edge
constexpr std::uint32_t kReduceGroups = 1024;
constexpr std::size_t kPlanes = 4 + 6 + 2 + 3;

std::atomic<bool> g_force_failure{false};
std::atomic<int> g_last_iterations{0};

/// Push-constant block, byte-for-byte TgvParams in tgv_common.glsl.
struct TgvParams {
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t n;
    std::uint32_t check;
    float tau;
    float sigma;
    float alpha1;
    float alpha0;
    float data_weight;
    std::uint32_t l2;
    std::uint32_t group_count;
    std::uint32_t reserved;
};
static_assert(sizeof(TgvParams) == 48, "TgvParams must match the GLSL push-constant size");
static_assert(offsetof(TgvParams, tau) == 16, "TgvParams layout drifted");
static_assert(offsetof(TgvParams, data_weight) == 32, "TgvParams layout drifted");
static_assert(offsetof(TgvParams, group_count) == 40, "TgvParams layout drifted");

g::Dispatch dispatch_for(const char* kernel, std::vector<const g::Buffer*> buffers,
                         const TgvParams& params, std::array<std::uint32_t, 3> groups) {
    g::Dispatch dispatch;
    dispatch.kernel = kernel;
    dispatch.buffers = std::move(buffers);
    dispatch.push_constants = g::push(params);
    dispatch.groups = groups;
    return dispatch;
}

/// values[first, first + count) as doubles, converted explicitly.
std::vector<double> widen(const std::vector<float>& values, std::size_t first,
                          std::size_t count) {
    std::vector<double> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = static_cast<double>(values[first + i]);
    }
    return out;
}

/// The device run. Throws gpu::Error on any device failure. `u` is written only
/// after every device step succeeded, so the CPU fallback sees the caller's input.
TgvResult run_gpu(int width, int height, const std::vector<float>& f,
                  const std::vector<float>& confidence, std::vector<float>& u,
                  const TgvOptions& options) {
    const std::shared_ptr<g::Context> context = g::default_context();
    if (!context) {
        throw g::Error("no GPU context");
    }
    if (g_force_failure.exchange(false)) {
        throw g::Error("forced failure (test hook)");
    }
    const std::size_t n = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);

    // Step sizes exactly as the CPU derives them: tau = sigma = 1/sqrt(12), the
    // bound ||K||^2 <= 12. The Chambolle-Pock condition tau*sigma*||K||^2 <= 1 is
    // asserted in double before anything is dispatched.
    const double step = 1.0 / std::sqrt(12.0);
    if (!(step * step * 12.0 <= 1.0 + 1e-12)) {
        throw g::Error("TGV step sizes violate tau*sigma*|K|^2 <= 1");
    }

    // Initial iterate: the caller's u when it has the right size, else the CPU's
    // data-driven start.
    std::vector<double> start;
    if (u.size() == n) {
        start = widen(u, 0, n);
    } else {
        detail::tgv_initial_iterate(width, height, f, confidence, start);
    }

    // U = {x, x_bar (zero), f, c}.
    std::vector<float> packed_u(4 * n, 0.0F);
    for (std::size_t i = 0; i < n; ++i) {
        packed_u[i] = static_cast<float>(start[i]);
        packed_u[2 * n + i] = f[i];
        packed_u[3 * n + i] = confidence[i];
    }
    g::Buffer g_u = g::Buffer::of(*context, packed_u, g::MemoryKind::DeviceLocal);
    packed_u = std::vector<float>();
    const std::vector<float> zeros(6 * n, 0.0F);
    g::Buffer g_w = g::Buffer::of(*context, zeros, g::MemoryKind::DeviceLocal);
    const std::vector<float> zeros_p(2 * n, 0.0F);
    g::Buffer g_p = g::Buffer::of(*context, zeros_p, g::MemoryKind::DeviceLocal);
    const std::vector<float> zeros_q(3 * n, 0.0F);
    g::Buffer g_q = g::Buffer::of(*context, zeros_q, g::MemoryKind::DeviceLocal);

    const std::uint32_t groups_x = (static_cast<std::uint32_t>(width) + kLocal - 1) / kLocal;
    const std::uint32_t groups_y = (static_cast<std::uint32_t>(height) + kLocal - 1) / kLocal;
    const std::uint32_t primal_groups = groups_x * groups_y;
    const std::uint32_t reduce_groups = std::min(primal_groups, kReduceGroups);
    g::Buffer g_partials = g::make_buffer(
        *context, static_cast<std::size_t>(primal_groups) * 2 * sizeof(float),
        g::MemoryKind::DeviceLocal);
    g::Buffer g_reduced = g::make_buffer(
        *context, static_cast<std::size_t>(reduce_groups) * 2 * sizeof(float),
        g::MemoryKind::DeviceLocal);
    const std::vector<const g::Buffer*> dual_buffers = {&g_u, &g_w, &g_p, &g_q};
    const std::vector<const g::Buffer*> primal_buffers = {&g_u, &g_w, &g_p, &g_q,
                                                          &g_partials};
    const std::vector<const g::Buffer*> reduce_buffers = {&g_partials, &g_reduced};
    const std::array<std::uint32_t, 3> image_groups = {groups_x, groups_y, 1};
    const std::array<std::uint32_t, 3> reduce_launch = {reduce_groups, 1, 1};

    TgvParams params{};
    params.width = static_cast<std::uint32_t>(width);
    params.height = static_cast<std::uint32_t>(height);
    params.n = static_cast<std::uint32_t>(n);
    params.tau = static_cast<float>(step);
    params.sigma = static_cast<float>(step);
    params.alpha1 = static_cast<float>(options.alpha1);
    params.alpha0 = static_cast<float>(options.alpha0);
    params.data_weight = static_cast<float>(step * options.lambda);
    params.l2 = options.data_term == TgvDataTerm::L2 ? 1U : 0U;
    params.group_count = primal_groups;

    TgvResult result;
    result.iterations = options.max_iterations;
    g::BatchLimiter limiter(/*dispatches_per_step=*/2, /*initial_steps=*/1,
                            /*max_steps=*/kCheckEvery);
    int done = 0;
    while (done < options.max_iterations) {
        const int count = std::min(kCheckEvery, options.max_iterations - done);
        std::vector<g::Dispatch> dispatches;
        dispatches.reserve(static_cast<std::size_t>(count) * 2 + 1);
        for (int it = 0; it < count; ++it) {
            TgvParams iteration = params;
            iteration.check = (it + 1 == count) ? 1U : 0U;
            dispatches.push_back(dispatch_for("tgv_dual", dual_buffers, iteration, image_groups));
            dispatches.push_back(
                dispatch_for("tgv_primal", primal_buffers, iteration, image_groups));
        }
        dispatches.push_back(dispatch_for("tgv_reduce", reduce_buffers, params, reduce_launch));
        g::run_batched(*context, dispatches, limiter, /*leading=*/0, /*trailing=*/1);
        done += count;

        const std::vector<float> reduced = g_reduced.read<float>(
            static_cast<std::size_t>(reduce_groups) * 2);
        double delta = 0.0;
        double absu = 0.0;
        for (std::uint32_t group = 0; group < reduce_groups; ++group) {
            delta += static_cast<double>(reduced[2 * group]);
            absu += static_cast<double>(reduced[2 * group + 1]);
        }
        const double rms_change = std::sqrt(delta / static_cast<double>(n));
        const double scale = std::sqrt(absu / static_cast<double>(n)) + 1.0;
        if (Log::enabled(LogLevel::Debug)) {
            log(LogLevel::Debug) << "TGV GPU: " << done << " iterations, relative change "
                                 << rms_change / scale;
        }
        if (rms_change / scale < options.tolerance) {
            result.iterations = done;
            result.converged = true;
            break;
        }
    }

    const std::vector<float> x = g_u.read<float>(n);
    const std::vector<float> w = g_w.read<float>(2 * n);
    const std::vector<double> xd = widen(x, 0, n);
    const std::vector<double> w1 = widen(w, 0, n);
    const std::vector<double> w2 = widen(w, n, n);
    result.primal_energy =
        detail::tgv2_energy(options, width, height, f, confidence, xd, w1, w2);
    if (!result.converged) {
        log(LogLevel::Info) << "[GPU] TGV smoothing: tolerance " << options.tolerance
                            << " not reached in " << result.iterations
                            << " iterations; returning the last iterate";
    }
    g_last_iterations.store(result.iterations);
    u = x;
    return result;
}

}  // namespace

std::size_t tgv_gpu_required_bytes(int width, int height) {
    if (width < 1 || height < 1) {
        return 0;
    }
    const std::size_t n = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    return n * kPlanes * sizeof(float);
}

bool tgv_gpu_supported(int width, int height, const TgvOptions& /*options*/) {
    if (!g::available() || !g::enabled()) {
        return false;
    }
    if (width < 2 || height < 2 || width > kMaxSide || height > kMaxSide) {
        return false;
    }
    const std::uint64_t n =
        static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height);
    if (n >= (std::uint64_t{1} << 31U)) {
        return false;
    }
    const std::shared_ptr<g::Context> context = g::default_context();
    if (!context) {
        return false;
    }
    // Same 90% rule as ContextOptions::required_memory; an unreported heap size
    // (0) does not veto the device.
    const std::uint64_t memory = context->info().memory_bytes;
    return memory == 0 ||
           static_cast<double>(tgv_gpu_required_bytes(width, height)) <=
               0.9 * static_cast<double>(memory);
}

TgvResult tgv2_denoise_device(int width, int height, const std::vector<float>& f,
                              const std::vector<float>& confidence, std::vector<float>& u,
                              const TgvOptions& options) {
    // Validate with the CPU's own rules before any device work: a bad call throws
    // here and is not absorbed by the fallback, which only catches device failures.
    detail::tgv_validate(width, height, f, confidence, options);
    if (!tgv_gpu_supported(width, height, options)) {
        g_last_iterations.store(0);
        return tgv2_denoise(width, height, f, confidence, u, options);
    }
    return g::with_fallback<TgvResult>(
        "TGV smoothing", [&] { return run_gpu(width, height, f, confidence, u, options); },
        [&] {
            g_last_iterations.store(0);
            return tgv2_denoise(width, height, f, confidence, u, options);
        });
}

int tgv_gpu_last_iterations() { return g_last_iterations.load(); }

void tgv_gpu_force_failure(bool value) { g_force_failure.store(value); }

}  // namespace alphashape::elevation
