#pragma once

// GPU TGV^2 denoising of a height field (Vulkan compute).
//
// The same Chambolle-Pock iteration as tgv2_denoise() in tgv_denoise.cpp
// (Algorithm 1 of Chambolle & Pock 2011, applied to the TGV^2 model of Bredies,
// Kunisch & Pock 2010), with the same discretisation, step sizes and stopping
// rule, executed on the gpu:: layer. Two kernels run per iteration (dual
// projection, primal update with over-relaxation); every tenth iteration the
// primal kernel also emits per-workgroup partial sums of the iterate's change,
// which a small reduce kernel folds and the host sums in double.
//
// Precision. The fields live in float32 on the device while the CPU solver runs
// in double, so the result agrees with the CPU to the float noise of the
// iteration, not bit for bit. The GPU path is therefore opt-in: tgv2_denoise()
// is untouched and callers choose tgv2_denoise_device() explicitly (BuildDem's
// `tgv_gpu` parameter).

#include <cstddef>
#include <vector>

#include "common/algorithm/elevation/tgv_denoise.hpp"

namespace alphashape::elevation {

/// True when the device path can run this problem: the layer is available and
/// enabled, the grid is at most 4096 x 4096 (and below 2^31 elements), and the
/// packed fields fit in the device's memory. `options` is accepted for symmetry
/// with the CPU entry points; the kernels have no option-dependent limits.
bool tgv_gpu_supported(int width, int height, const TgvOptions& options = {});

/// Bytes of device memory the solve allocates for a width x height grid (fifteen
/// float planes plus the partial-sum buffers).
std::size_t tgv_gpu_required_bytes(int width, int height);

/// tgv2_denoise() through gpu::with_fallback: the GPU kernels when supported, the
/// CPU implementation otherwise or after a device failure (which is logged and
/// counted by gpu::failure_count()). Validates exactly where the CPU does, before
/// touching a device. If the tolerance is not reached within max_iterations the
/// last iterate is returned with converged == false, as on the CPU.
TgvResult tgv2_denoise_device(int width, int height, const std::vector<float>& f,
                              const std::vector<float>& confidence, std::vector<float>& u,
                              const TgvOptions& options = {});

/// Iterations the most recent device solve ran (0 when the CPU path ran).
int tgv_gpu_last_iterations();

/// Forces the device path to fail once, at the next call that would run it.
/// Test hook: the failure is absorbed by the fallback and counted.
void tgv_gpu_force_failure(bool value);

namespace detail {
// Entry points shared with the CPU solver, implemented in tgv_denoise.cpp: the
// CPU's input validation, its initial iterate, and its primal objective, so the
// device path reports and rejects exactly what the CPU does.
void tgv_validate(int width, int height, const std::vector<float>& f,
                  const std::vector<float>& confidence, const TgvOptions& options);
void tgv_initial_iterate(int width, int height, const std::vector<float>& f,
                         const std::vector<float>& confidence, std::vector<double>& u);
double tgv2_energy(const TgvOptions& options, int width, int height,
                   const std::vector<float>& f, const std::vector<float>& confidence,
                   const std::vector<double>& u, const std::vector<double>& w1,
                   const std::vector<double>& w2);
}  // namespace detail

}  // namespace alphashape::elevation
