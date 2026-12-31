#pragma once

// The per-neighbour photometric cost of the PatchMatch search, with runtime CPU
// dispatch. Every tier returns exactly the same bits as the plain one-sample-at-
// a-time definition (the order of every addition is kept, no multiply-add is
// fused), so which tier runs changes the speed and never a depth, normal or
// cost. The build baseline is not raised: the wider tier is compiled with a
// per-function target attribute and chosen after probing the CPU.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "model/camera/calibration.hpp"

namespace alphashape::stereo::detail {

constexpr double kNoMatchCost = 2.0;   // ZNCC = -1 (no agreement)
constexpr double kCameraZEps = 1e-9;   // neighbour z > eps (a guard against division blow-up)

/// A neighbour reduced to what the inner loop needs: the composed transform
/// X_n = M X_ref + c (M = Rn Rref^T), the calibration parameters already packed
/// in the order try_project_point() expects, and a raw view of its image.
///
/// The projection is the shared non-throwing forward model, so one general path
/// covers every sensor (frame or fisheye, with or without distortion).
struct NeighbourView {
    const float* data = nullptr;   // image pixels, row-major
    int width = 0;
    int height = 0;
    float max_x = 0.0F;            // width - 1
    float max_y = 0.0F;            // height - 1
    CameraType type = CameraType::Frame;
    double params[kCalibrationParamCount] = {};
    Eigen::Matrix3d M = Eigen::Matrix3d::Identity();
    Eigen::Vector3d c = Eigen::Vector3d::Zero();
    /// Optional exclusion flags (non-zero = masked), width * height bytes at the
    /// view's own resolution; null when this view is unmasked.
    const std::uint8_t* mask = nullptr;
};

/// Index of the pixel a bilinear sample position (integer-centred, as passed to
/// the sampler) falls in: the nearest pixel centre, clamped into the image.
inline std::size_t mask_pixel_index(int width, int height, float x, float y) {
    int ix = static_cast<int>(std::floor(x + 0.5F));
    int iy = static_cast<int>(std::floor(y + 0.5F));
    ix = ix < 0 ? 0 : (ix > width - 1 ? width - 1 : ix);
    iy = iy < 0 ? 0 : (iy > height - 1 ? height - 1 : iy);
    return static_cast<std::size_t>(iy) * static_cast<std::size_t>(width) +
           static_cast<std::size_t>(ix);
}

/// Instruction-set tiers of the cost kernel. Every tier returns the same bits.
enum class CostIsa {
    Portable,  ///< plain loops, left to the compiler
    Avx2,      ///< x86-64 AVX2: four window samples at a time (no fused multiply-add)
    Neon,      ///< arm64 NEON (clang): four window samples at a time, no fused multiply-add
};

const char* cost_isa_name(CostIsa isa);

/// Tiers this CPU and build can run, always starting with Portable.
std::vector<CostIsa> cost_available_isas();

/// The tier the search uses: the best available one unless capped.
CostIsa cost_active_isa();

/// Restrict dispatch to at most `isa`; returns the previous cap. Test hook, not
/// thread-safe against a concurrent search.
CostIsa cost_set_isa_cap(CostIsa isa);

/// ZNCC cost, in [0, 2], of one neighbour for one candidate plane.
///
/// `ref` holds the n_samples reference window values, `dq` the candidate's plane
/// depth at every sample (a non-positive entry is skipped), `mb` is M * b_q per
/// sample and `mb_soa` the same numbers as three planes of n_samples doubles
/// (x, then y, then z) for the vector tier; it may be null, which keeps any tier
/// on the plain loop. `voted_out` is whether enough of the window reached the
/// neighbour for the view to count as a vote; a view that did not vote returns
/// kNoMatchCost.
using NeighbourCostFn = double (*)(const NeighbourView& view, const float* ref, const double* dq,
                                   const Eigen::Vector3d* mb, const double* mb_soa,
                                   int n_samples, int n_base, int min_valid, bool& voted_out);

/// The kernel of a tier (which must be available).
NeighbourCostFn neighbour_cost_for(CostIsa isa);

}  // namespace alphashape::stereo::detail
