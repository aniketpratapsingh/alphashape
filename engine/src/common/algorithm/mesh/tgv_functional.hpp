#pragma once

// Quadratic-data regularised fields on a voxel grid, solved with the
// Chambolle-Pock primal-dual algorithm (Chambolle & Pock 2011, "A first-order
// primal-dual algorithm for convex problems with applications to imaging"),
// with the diagonal preconditioning of Pock & Chambolle (ICCV 2011), which sets
// every step size from the row / column sums of the operator so that
// tau * sigma * ||K||^2 <= 1 holds without estimating the operator norm.
//
// Three regularisers are offered for  min_u  1/2 sum_i w_i (u_i - f_i)^2 + R(u):
//
//   Tikhonov   R = alpha/2 * ||grad u||^2            (linear smoothing)
//   Tv         R = alpha   * ||grad u||_1            (piecewise constant)
//   Tgv        R = min_v  alpha1 * ||grad u - v||_1 + alpha0 * ||E v||_1
//
// The last is the second-order total generalised variation of Bredies, Kunisch
// & Pock (2010), "Total generalized variation", SIAM J. Imaging Sci. 3(3), with
// E the symmetrised gradient of the auxiliary vector field v. It removes the
// staircasing TV leaves on a ramp because an affine field costs nothing: v =
// grad u makes both terms vanish.
//
// Gradients are forward differences with a zero (Neumann) difference at the last
// voxel of each axis, in voxel units; the norms are isotropic per voxel.

#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "base/algorithm/voxel_grid.hpp"
#include "common/algorithm/mesh/tv_fusion.hpp"
#include "common/algorithm/mesh/volume.hpp"

namespace alphashape::meshing {

enum class FunctionalKind { Tikhonov, Tv, Tgv };

struct FunctionalOptions {
    FunctionalKind kind = FunctionalKind::Tgv;
    /// Weight of the data term (functional_lambda_data).
    double lambda_data = 1.0;
    /// Regularisation weight of Tv (functional_lambda_tv); Tikhonov uses it too.
    double lambda_tv = 0.1;
    /// alpha1 of Tgv, the weight of ||grad u - v||_1 (functional_lambda_tgv).
    double lambda_tgv = 0.2;
    /// alpha0 / alpha1 for Tgv. 2 is the usual choice of Bredies et al.; the
    /// value is ours, picked so a noisy affine ramp is recovered better than
    /// by Tv (see test_tgv_mesh.cpp), not tuned against any other system.
    double alpha0_ratio = 2.0;
    /// Noise scale of the data: the per-voxel data weight is
    /// lambda_data / sigma^2 (functional_sigma).
    double sigma = 1.0;
    /// Iteration cap and the relative primal-energy change that stops early.
    int max_iterations = 300;
    double tolerance = 1e-4;
};

struct FunctionalResult {
    std::vector<float> field;
    int iterations = 0;
    double energy = 0.0;  ///< primal energy at the returned field
};

/// Solve the functional for data `f` with per-voxel weights `weights` (empty =
/// all ones; a zero weight leaves that voxel to the regulariser alone). Fully
/// deterministic: no reduction runs in parallel.
FunctionalResult solve_functional(const GridSpec& grid, const std::vector<float>& f,
                                  const std::vector<float>& weights,
                                  const FunctionalOptions& options);

/// Depth-map fusion with a quadratic functional: the histogram setup of
/// tv_l1_fusion supplies the per-voxel median measurement, which becomes the
/// data of solve_functional on the observed voxels. Same VolumeResult contract
/// as tv_l1_fusion.
VolumeResult functional_fusion(const std::vector<FusionView>& views,
                               const Eigen::Vector3d& bbox_min, const Eigen::Vector3d& bbox_max,
                               const TvFusionOptions& fusion, const FunctionalOptions& options);

}  // namespace alphashape::meshing
