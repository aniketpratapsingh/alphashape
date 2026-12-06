#pragma once

// Rig constraints for bundle adjustment.
//
// A fixed camera group is a rigid multi-camera rig: its members keep one
// relative pose. The group's first camera is the master and stays free; every
// other member b is tied to it by a BARigConstraint (a star, which pins the
// whole rig with one constraint per slave rather than one per pair).
//
// Relative pose of b with respect to a (poses are world -> camera):
//     X_b = R_ab X_a + t_ab,   R_ab = R_b R_a^T,   t_ab = t_b - R_ab t_a.
//
// Residual (6): with E = R_ab^T (R_b R_a^T), the rotation part is Log(E) /
// sigma_rotation, and the translation part is R_ab^T (t_rel - t_ab) /
// sigma_translation with t_rel = t_b - R_b R_a^T t_a, i.e. the difference of the
// relative translations expressed in a's frame.
//
// Weights. sigma_rotation = 1e-4 rad. sigma_translation = 1e-4 x the camera
// distance, the distance between the two projection centres (|t_ab|, floored
// at 1e-6 problem units so a degenerate rig keeps a finite weight). The weights
// are tight on purpose: the rig is a hard geometric fact, not a measurement.

#include <cstddef>
#include <vector>

#include <Eigen/Core>

#include "common/algorithm/sfm/bundle_adjustment.hpp"

namespace ceres {
class CostFunction;
}  // namespace ceres

namespace alphashape::sfm {

constexpr double kRigSigmaRotationRad = 1e-4;
constexpr double kRigSigmaTranslationFraction = 1e-4;  ///< times the camera distance
constexpr double kRigMinCameraDistance = 1e-6;

/// The pose of b relative to a: {R_ab, t_ab} in a BAPose.
BAPose relative_pose(const BAPose& a, const BAPose& b);

/// A constraint holding b at the relative pose (R_ab, t_ab) to a, with the
/// default weights above.
BARigConstraint make_rig_constraint(std::size_t camera_a, std::size_t camera_b,
                                    const Eigen::Matrix3d& R_ab, const Eigen::Vector3d& t_ab);

/// Constraints for one rig whose members are the BA camera indices `members`
/// (the first is the master). The reference relative poses are taken from
/// `poses`, the starting state of the solve. Fewer than two members => none.
std::vector<BARigConstraint> rig_constraints_from_poses(const std::vector<BAPose>& poses,
                                                        const std::vector<std::size_t>& members);

/// The six-residual cost of `rig` over (R_a, t_a, R_b, t_b) angle-axis /
/// translation blocks. Ownership passes to the caller (Ceres).
ceres::CostFunction* make_rig_cost(const BARigConstraint& rig);

/// The unweighted six-vector residual (rotation log, translation difference) of
/// the two poses under `rig`; zero when the rig relation holds exactly.
Eigen::Matrix<double, 6, 1> rig_residual(const BAPose& a, const BAPose& b,
                                         const BARigConstraint& rig);

}  // namespace alphashape::sfm
