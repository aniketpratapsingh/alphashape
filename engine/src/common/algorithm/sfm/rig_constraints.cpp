#include "common/algorithm/sfm/rig_constraints.hpp"

#include <algorithm>

#include <Eigen/Geometry>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wconversion"
#pragma clang diagnostic ignored "-Wsign-conversion"
#pragma clang diagnostic ignored "-Wshadow"
#pragma clang diagnostic ignored "-Wold-style-cast"
#pragma clang diagnostic ignored "-Wcast-align"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wdouble-promotion"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wpedantic"
#elif defined(__GNUC__)
// g++ needs the same third-party suppressions; its installed Ceres headers are
// not system-included here, so the warnings would otherwise reach -Werror.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wold-style-cast"
#pragma GCC diagnostic ignored "-Wcast-align"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#pragma GCC diagnostic ignored "-Wdouble-promotion"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wpedantic"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#include "ceres/ceres.h"
#include "ceres/rotation.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace alphashape::sfm {
namespace {

/// Six-residual functor. Blocks: rotation a (3), translation a (3), rotation b
/// (3), translation b (3), angle-axis rotations as in bundle_adjust.
struct RigCost {
    explicit RigCost(const BARigConstraint& rig)
        : R_ab_(rig.R_ab),
          t_ab_(rig.t_ab),
          inv_sigma_rotation_(1.0 / rig.sigma_rotation),
          inv_sigma_translation_(1.0 / rig.sigma_translation) {}

    template <typename T>
    bool operator()(const T* const rot_a, const T* const t_a, const T* const rot_b,
                    const T* const t_b, T* residual) const {
        using Mat3 = Eigen::Matrix<T, 3, 3>;
        using Vec3 = Eigen::Matrix<T, 3, 1>;
        T ra[9];
        T rb[9];
        ceres::AngleAxisToRotationMatrix(rot_a, ra);
        ceres::AngleAxisToRotationMatrix(rot_b, rb);
        const Eigen::Map<const Mat3> Ra(ra);
        const Eigen::Map<const Mat3> Rb(rb);
        const Mat3 R_rel = Rb * Ra.transpose();
        const Mat3 Rref = R_ab_.template cast<T>();
        const Mat3 E = Rref.transpose() * R_rel;
        T e[9];
        for (int k = 0; k < 9; ++k) {
            e[k] = E.data()[k];
        }
        T log_e[3];
        ceres::RotationMatrixToAngleAxis(e, log_e);
        for (int k = 0; k < 3; ++k) {
            residual[k] = log_e[k] * T(inv_sigma_rotation_);
        }
        const Eigen::Map<const Vec3> ta(t_a);
        const Eigen::Map<const Vec3> tb(t_b);
        const Vec3 t_rel = tb - R_rel * ta;
        const Vec3 dt = Rref.transpose() * (t_rel - t_ab_.template cast<T>());
        for (int k = 0; k < 3; ++k) {
            residual[3 + k] = dt[k] * T(inv_sigma_translation_);
        }
        return true;
    }

private:
    Eigen::Matrix3d R_ab_;
    Eigen::Vector3d t_ab_;
    double inv_sigma_rotation_;
    double inv_sigma_translation_;
};

}  // namespace

BAPose relative_pose(const BAPose& a, const BAPose& b) {
    BAPose rel;
    rel.R = b.R * a.R.transpose();
    rel.t = b.t - rel.R * a.t;
    return rel;
}

BARigConstraint make_rig_constraint(std::size_t camera_a, std::size_t camera_b,
                                    const Eigen::Matrix3d& R_ab, const Eigen::Vector3d& t_ab) {
    BARigConstraint rig;
    rig.camera_a = camera_a;
    rig.camera_b = camera_b;
    rig.R_ab = R_ab;
    rig.t_ab = t_ab;
    rig.sigma_rotation = kRigSigmaRotationRad;
    rig.sigma_translation =
        kRigSigmaTranslationFraction * std::max(t_ab.norm(), kRigMinCameraDistance);
    return rig;
}

std::vector<BARigConstraint> rig_constraints_from_poses(const std::vector<BAPose>& poses,
                                                        const std::vector<std::size_t>& members) {
    std::vector<BARigConstraint> out;
    if (members.size() < 2) {
        return out;
    }
    const std::size_t master = members.front();
    for (std::size_t i = 1; i < members.size(); ++i) {
        const BAPose rel = relative_pose(poses[master], poses[members[i]]);
        out.push_back(make_rig_constraint(master, members[i], rel.R, rel.t));
    }
    return out;
}

ceres::CostFunction* make_rig_cost(const BARigConstraint& rig) {
    return new ceres::AutoDiffCostFunction<RigCost, 6, 3, 3, 3, 3>(new RigCost(rig));
}

Eigen::Matrix<double, 6, 1> rig_residual(const BAPose& a, const BAPose& b,
                                         const BARigConstraint& rig) {
    Eigen::Matrix<double, 6, 1> out;
    const BAPose rel = relative_pose(a, b);
    const Eigen::Matrix3d E = rig.R_ab.transpose() * rel.R;
    const Eigen::AngleAxisd aa(E);
    out.head<3>() = aa.angle() * aa.axis();
    out.tail<3>() = rig.R_ab.transpose() * (rel.t - rig.t_ab);
    return out;
}

}  // namespace alphashape::sfm
