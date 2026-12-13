#pragma once

// Streaming primal-dual sweeps over the out-of-core fusion volume.
//
// The TV-L1 range-image fusion (tv_fusion.hpp) and its second-order variant
// minimise, over a field u on the lattice,
//     R(u) + lambda * sum_v sum_k h_vk |u_v - c_k|
// where h_v is the voxel's normalised depth histogram, c_k its bin centres and
// R is the total variation (TV) or the second-order total generalised
// variation (TGV-2, Bredies, Kunisch and Pock 2010). Both are solved with the
// Chambolle-Pock iteration. OutOfCoreVolume::sweep runs one such iteration over
// the active bricks of a level without ever holding the whole lattice.
//
// State. A sweep volume stores, after each voxel's ten histogram words, the
// solver state as 32-bit floats in the brick payload (layouts HistogramTv and
// HistogramTgv):
//   TV   u, u-bar, p (3)                                   5 fields
//   TGV  u, u-bar, p (3), w (3), w-bar (3), q (6)         17 fields
// where p is the dual of the gradient (of u - w for TGV), w the auxiliary
// vector field, and q the dual of its symmetric gradient, stored as
// q00 q11 q22 q01 q02 q12. u-bar and w-bar are the extrapolated primal values.
//
// Discretisation. Gradients and the symmetric gradient use forward differences
// that vanish on the last voxel along an axis; divergences are their exact
// transposes. A neighbour in an inactive brick counts as outside the lattice:
// the forward difference towards it is zero, and the dual variables of inactive
// voxels are zero. With every brick active this is the grid boundary of the
// in-memory solver, and the TV sweep performs the same float arithmetic as
// tv_l1_fusion_solve.
//
// Streaming. The lattice is cut into slabs of `bands` brick layers. For a slab
// the dual step needs the extrapolated field one plane above the slab (read
// ahead from the next layer's bricks, unmodified so far in this sweep) and the
// primal step needs the new dual planes one plane below it (kept by
// VolumeHaloCache). Per slab the sweep loads the slab's bricks into a dense
// workspace, applies the dual step to all its planes, then the primal step,
// and writes the state back, so the resident set is one slab, one plane of
// read-ahead and the halo, independent of the lattice height.

#include <vector>

#include "base/io/scratch_dir.hpp"
#include "common/algorithm/mesh/out_of_core_volume.hpp"
#include "common/core/memory_budget.hpp"
#include "common/tasks/task.hpp"

namespace alphashape::meshing {

/// The step size used for both tau and sigma: 1/sqrt(12) for TV, the bound of
/// the 3D forward-difference gradient; 1/sqrt(20) for TGV, whose stacked
/// operator [[grad, -I], [0, E]] has squared norm below (sqrt(12) + 1)^2 < 20.
double standard_sweep_step(SweepFunctional functional);

/// Copy the histograms of `level` of `histogram` into a new volume (under its
/// own scratch tree; one OutOfCoreVolume per ScratchDir) with the layout of
/// `functional` and initialise the state: u = u-bar = the weighted median bin
/// centre of the histogram where the voxel was measured, `unmeasured` (+1,
/// free space) elsewhere; every dual and auxiliary field zero. Only the active
/// bricks of the histogram volume are copied.
OutOfCoreVolume make_sweep_volume(const OutOfCoreVolume& histogram, int level,
                                  SweepFunctional functional, ScratchDir& scratch,
                                  core::MemoryBudget& budget, float unmeasured = 1.0F);

/// `iterations` sweeps with tau = sigma = standard_sweep_step() and theta = 1.
/// Throws CancelledError when `progress` requests a stop between sweeps.
void run_sweeps(OutOfCoreVolume& volume, int level, SweepFunctional functional, int iterations,
                double lambda, const SweepOptions& options = {}, const Progress& progress = {});

/// u over the whole lattice of `level`, x fastest; 0 in inactive bricks.
std::vector<float> read_sweep_field(const OutOfCoreVolume& volume, int level);

/// The TV energy  sum |grad u| + lambda * sum_v sum_k h_vk |u_v - c_k|  of the
/// active bricks, accumulated in double.
double sweep_tv_energy(const OutOfCoreVolume& volume, int level, double lambda);

}  // namespace alphashape::meshing
