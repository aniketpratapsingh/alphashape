// Milestone 4: bundle adjustment (see bundle_adjustment.hpp for the contract).

#include "common/algorithm/sfm/bundle_adjustment.hpp"

#include "common/algorithm/sfm/bundle_adjustment_detail.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include <Eigen/Geometry>

// Ceres (and its Eigen/glog/suite-sparse headers) is pulled in here only — never
// in the public header — and its headers are not written to the engine's strict
// warning set. Wrap them so imported-target system-ness is not relied upon.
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
#include "common/algorithm/sfm/covariance.hpp"
#include "common/algorithm/sfm/rig_constraints.hpp"
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include "base/utils/error.hpp"

namespace alphashape::sfm {

Eigen::Vector3d predicted_antenna_position(const BAPose& pose,
                                           const Eigen::Vector3d& lever_arm) {
    return pose.R.transpose() * (lever_arm - pose.t);
}

Eigen::Vector3d predicted_rotation_residual(const BAPose& pose,
                                            const BARotationPrior& prior) {
    // Eigen's AngleAxis from a rotation matrix is the log map (angle in
    // [0, pi]); its vector part matches RotationPriorCost's rotation_log.
    const Eigen::AngleAxisd angle_axis(pose.R.transpose() * prior.measured);
    const Eigen::Vector3d delta_w = angle_axis.angle() * angle_axis.axis();
    const Eigen::Vector3d delta_h = prior.heading_frame.transpose() * delta_w;
    return Eigen::Vector3d(delta_h.z(), delta_h.y(), delta_h.x());
}

namespace {

/// Error charged to an observation whose point falls behind a Frame camera.
/// Kept large so such residuals can never be mistaken for an inlier, and bold
/// enough that any solution leaving a point behind the camera is rejected.
constexpr double kBehindCameraErrorPx = 1.0e6;

/// Pack a Calibration into the kCalibrationParamCount doubles project_point<T>
/// expects: f, cx, cy, b1, b2, k1..k4, p1..p4.
void pack_calibration(const Calibration& c, double* params) {
    params[0] = c.f;
    params[1] = c.cx;
    params[2] = c.cy;
    params[3] = c.b1;
    params[4] = c.b2;
    params[5] = c.k1;
    params[6] = c.k2;
    params[7] = c.k3;
    params[8] = c.k4;
    params[9] = c.p1;
    params[10] = c.p2;
    params[11] = c.p3;
    params[12] = c.p4;
}

/// One residual block: reprojection error of a single point in a single camera.
/// Parameter order is (angle-axis rotation, translation, 3-D point, intrinsics);
/// the intrinsics arrive as a 13-double parameter block (f, cx, cy, b1, b2,
/// k1, k2, k3, k4, p1, p2, p3, p4) so self-calibration can free selected
/// coefficients.
/// The block is shared by every camera on the same sensor.
struct ReprojectionCost {
    ReprojectionCost(CameraType type, int width, int height, const Eigen::Vector2d& pixel,
                     double sigma_px = 1.0)
        : pixel_(pixel), sigma_px_(sigma_px > 0.0 && std::isfinite(sigma_px) ? sigma_px : 1.0),
          type_(type), width_(width), height_(height) {}

    template <typename T>
    bool operator()(const T* const rotation, const T* const translation, const T* const point,
                    const T* const intr, T* residual) const {
        T p[3];
        ceres::AngleAxisRotatePoint(rotation, point, p);
        p[0] += translation[0];
        p[1] += translation[1];
        p[2] += translation[2];

        // project_point<T> throws for a Frame camera when z <= 0, and throwing
        // through autodiff is forbidden; returning false makes Ceres reject the
        // step instead. Fisheye is valid behind the image plane (no check).
        if (type_ == CameraType::Frame && !(p[2] > T(0))) {
            return false;
        }

        T uv[2];
        // A point where the model is undefined (a spherical point on the polar
        // axis) rejects the step the same way as the behind-camera test above.
        if (!try_project_point<T>(type_, width_, height_, intr, p, uv)) {
            return false;
        }
        // Whitened by this observation's own sigma: the robust loss attached to
        // the block therefore also acts in sigma units, so a tight marker
        // measurement is not treated as an outlier by a threshold meant for
        // tie points.
        residual[0] = (uv[0] - T(pixel_[0])) / T(sigma_px_);
        residual[1] = (uv[1] - T(pixel_[1])) / T(sigma_px_);
        return true;
    }

private:
    Eigen::Vector2d pixel_;
    double sigma_px_ = 1.0;
    CameraType type_ = CameraType::Frame;
    int width_ = 0;
    int height_ = 0;
};

/// Reprojection error of one point in one rolling-shutter camera. The pose the
/// point is projected with is the camera's pose interpolated to the exposure
/// time of the observed pixel row:
///     R(a) = exp(a * log(R_b R_a^T)) R_a,   t(a) = t_a + a (t_b - t_a)
/// with a = (row fraction) * readout / dt, where (R_a, t_a) is this camera's
/// pose at the frame start and (R_b, t_b) its partner's, dt seconds later.
/// Parameter order: own rotation and translation, partner rotation and
/// translation, 3-D point, intrinsics, readout time (one double, seconds).
struct RollingShutterReprojectionCost {
    RollingShutterReprojectionCost(CameraType type, int width, int height,
                                   const Eigen::Vector2d& pixel, double sigma_px,
                                   double row_fraction, double dt_s)
        : pixel_(pixel), sigma_px_(sigma_px > 0.0 && std::isfinite(sigma_px) ? sigma_px : 1.0),
          type_(type), width_(width), height_(height), scale_(row_fraction / dt_s) {}

    template <typename T>
    bool operator()(const T* const rotation_a, const T* const translation_a,
                    const T* const rotation_b, const T* const translation_b,
                    const T* const point, const T* const intr, const T* const readout,
                    T* residual) const {
        const T alpha = T(scale_) * readout[0];

        // Relative rotation R_b R_a^T as a rotation vector, scaled by alpha.
        T ra[9];
        T rb[9];
        ceres::AngleAxisToRotationMatrix(rotation_a, ra);
        ceres::AngleAxisToRotationMatrix(rotation_b, rb);
        T delta[9];  // column-major, delta(i, j) = sum_k Rb(i, k) Ra(j, k)
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                T sum = T(0);
                for (int k = 0; k < 3; ++k) {
                    sum += rb[k * 3 + i] * ra[k * 3 + j];
                }
                delta[j * 3 + i] = sum;
            }
        }
        T w[3];
        ceres::RotationMatrixToAngleAxis(delta, w);
        const T step[3] = {alpha * w[0], alpha * w[1], alpha * w[2]};

        T base[3];
        ceres::AngleAxisRotatePoint(rotation_a, point, base);
        T p[3];
        ceres::AngleAxisRotatePoint(step, base, p);
        for (int k = 0; k < 3; ++k) {
            p[k] += translation_a[k] + alpha * (translation_b[k] - translation_a[k]);
        }

        if (type_ == CameraType::Frame && !(p[2] > T(0))) {
            return false;
        }
        T uv[2];
        if (!try_project_point<T>(type_, width_, height_, intr, p, uv)) {
            return false;
        }
        residual[0] = (uv[0] - T(pixel_[0])) / T(sigma_px_);
        residual[1] = (uv[1] - T(pixel_[1])) / T(sigma_px_);
        return true;
    }

private:
    Eigen::Vector2d pixel_;
    double sigma_px_ = 1.0;
    CameraType type_ = CameraType::Frame;
    int width_ = 0;
    int height_ = 0;
    double scale_ = 0.0;
};

/// Residual for a GPS-like prior on a camera centre or, when a lever arm is
/// set, on the antenna mounted on the camera. The pose block is (angle-axis
/// rotation, translation). The modelled antenna position is
///     A = C + R^T * lever_arm,   C = -R^T t,
/// which with angle-axis `aa` is A = AngleAxisRotatePoint(-aa, lever_arm - t).
/// A fixed-size 3-residual is written; an axis whose sigma is <= 0 or
/// non-finite is left 0 and so contributes nothing. Measure is held as a
/// member (a parameter block cannot carry it).
struct CentrePriorCost {
    CentrePriorCost(const Eigen::Vector3d& centre, const Eigen::Vector3d& sigma,
                    const Eigen::Vector3d& lever_arm = Eigen::Vector3d::Zero())
        : centre_(centre), sigma_(sigma), lever_arm_(lever_arm) {}

    template <typename T>
    bool operator()(const T* const rotation, const T* const translation, T* residual) const {
        // R^T (lever - t): rotate that vector by the inverse of `rotation`,
        // i.e. by -rotation.
        T neg_aa[3] = {-rotation[0], -rotation[1], -rotation[2]};
        const T lever[3] = {T(lever_arm_.x()), T(lever_arm_.y()), T(lever_arm_.z())};
        T shifted[3] = {lever[0] - translation[0], lever[1] - translation[1],
                        lever[2] - translation[2]};
        T antenna[3];
        ceres::AngleAxisRotatePoint(neg_aa, shifted, antenna);

        for (int k = 0; k < 3; ++k) {
            const double s = sigma_[k];
            if (std::isfinite(s) && s > 0.0) {
                residual[k] = (antenna[k] - T(centre_[k])) / T(s);
            } else {
                residual[k] = T(0);
            }
        }
        return true;
    }

private:
    Eigen::Vector3d centre_;
    Eigen::Vector3d sigma_;
    Eigen::Vector3d lever_arm_;
};

/// Log map of a rotation matrix: `delta = theta * axis`. `r` is the
/// column-major 9-element layout ceres::AngleAxisToRotationMatrix writes, so
/// element (row, col) is `r[col * 3 + row]`.
///
/// Near the identity the axis is undefined but `vee(E - E^T)` is smooth and
/// vanishes there, so `sin(theta)` is floored at a tiny positive value: the
/// scale `theta / (2 sin theta)` then tends to 1/2 and `delta` differentiates
/// like `vee(E - E^T) / 2`, which is the correct first-order log map. Near pi
/// the skew part vanishes, so the axis is rebuilt from the symmetric part
/// (`E = 2 u u^T - I`) using the largest diagonal. With `E = cos(t) I +
/// (1 - cos t) u u^T + sin(t) [u]x`, the diagonal difference is
/// `E_ii - E_jj - E_kk + 1 = 4 u_i^2 sin^2(t/2)`, so the square root carries a
/// factor of 1/2, not 1/sqrt(2): dividing by 0.25, then multiplying the
/// off-diagonal pairs by `1 / (4 u_i)`, recovers `u` exactly when the branch
/// is entered. That branch is entered only where the chosen component is at
/// least 1/sqrt(3), so it never divides by a vanishing value.
template <typename T>
void rotation_log(const T* r, T* delta) {
    using std::atan2;
    using std::max;
    using std::sqrt;

    const T cos_theta = (r[0] + r[4] + r[8] - T(1.0)) * T(0.5);
    T sin_sq = T(1.0) - cos_theta * cos_theta;
    sin_sq = max(sin_sq, T(0.0));
    const T theta = atan2(max(sqrt(sin_sq), T(1e-12)), cos_theta);
    if (cos_theta < T(-0.999999)) {
        const T e00 = r[0];
        const T e11 = r[4];
        const T e22 = r[8];
        T u[3] = {T(0), T(0), T(0)};
        if (e00 >= e11 && e00 >= e22) {
            const T ux = sqrt(max((e00 - e11 - e22 + T(1.0)) * T(0.25), T(0.0)));
            u[0] = ux;
            if (ux > T(0)) {
                u[1] = (r[1] + r[3]) / (T(4.0) * ux);
                u[2] = (r[2] + r[6]) / (T(4.0) * ux);
            }
        } else if (e11 >= e22) {
            const T uy = sqrt(max((e11 - e00 - e22 + T(1.0)) * T(0.25), T(0.0)));
            u[1] = uy;
            if (uy > T(0)) {
                u[0] = (r[1] + r[3]) / (T(4.0) * uy);
                u[2] = (r[5] + r[7]) / (T(4.0) * uy);
            }
        } else {
            const T uz = sqrt(max((e22 - e00 - e11 + T(1.0)) * T(0.25), T(0.0)));
            u[2] = uz;
            if (uz > T(0)) {
                u[0] = (r[2] + r[6]) / (T(4.0) * uz);
                u[1] = (r[5] + r[7]) / (T(4.0) * uz);
            }
        }
        for (int k = 0; k < 3; ++k) {
            delta[k] = theta * u[k];
        }
        return;
    }
    const T sin_theta = max(sqrt(sin_sq), T(1e-12));
    const T scale = theta / (T(2.0) * sin_theta);
    delta[0] = scale * (r[5] - r[7]);
    delta[1] = scale * (r[6] - r[2]);
    delta[2] = scale * (r[1] - r[3]);
}

/// Residual for an attitude prior (see BARotationPrior for the exact formula).
/// The pose block is (angle-axis rotation, translation); this cost constrains
/// only the rotation block. An axis whose sigma is <= 0 or non-finite is left
/// 0 and so contributes nothing.
struct RotationPriorCost {
    RotationPriorCost(const Eigen::Matrix3d& measured, const Eigen::Matrix3d& heading_frame,
                      const Eigen::Vector3d& sigma_rad)
        : measured_(measured), heading_frame_(heading_frame), sigma_rad_(sigma_rad) {}

    template <typename T>
    bool operator()(const T* const rotation, T* residual) const {
        T r[9];
        ceres::AngleAxisToRotationMatrix(rotation, r);
        // E = R^T * R_meas, column-major. E(row, col) = sum_k R(k,row) M(k,col).
        T e[9];
        for (int col = 0; col < 3; ++col) {
            for (int row = 0; row < 3; ++row) {
                T sum = T(0);
                for (int k = 0; k < 3; ++k) {
                    sum += r[row * 3 + k] * T(measured_(k, col));
                }
                e[col * 3 + row] = sum;
            }
        }
        T delta_w[3];
        rotation_log(e, delta_w);
        // delta_h[i] = column i of heading_frame dotted with delta_w.
        T delta_h[3];
        for (int i = 0; i < 3; ++i) {
            T sum = T(0);
            for (int j = 0; j < 3; ++j) {
                sum += T(heading_frame_(j, i)) * delta_w[j];
            }
            delta_h[i] = sum;
        }
        // (yaw, pitch, roll) select up, left, forward.
        constexpr int kAxis[3] = {2, 1, 0};
        for (int k = 0; k < 3; ++k) {
            const double s = sigma_rad_[k];
            if (std::isfinite(s) && s > 0.0) {
                residual[k] = delta_h[kAxis[k]] / T(s);
            } else {
                residual[k] = T(0);
            }
        }
        return true;
    }

private:
    Eigen::Matrix3d measured_;
    Eigen::Matrix3d heading_frame_;
    Eigen::Vector3d sigma_rad_;
};

/// Huber loss scale for centre priors, in sigma units (ours): residuals beyond
/// 3 sigma are downweighted linearly, so a single bad GPS fix cannot drag the
/// solution.
constexpr double kPriorLossScaleSigma = 3.0;

/// Robust loss scale for observations of a point that carries a control or
/// scale-bar residual, as a multiple of the caller's reprojection loss scale
/// (ours). Cauchy's influence collapses to zero for a large residual, so a
/// control residual that moves only the marker's point block can detach that
/// point from its rays and stall the poses; Huber's influence never collapses,
/// so the rays keep pulling the poses along.
constexpr double kControlObservationLossScale = 3.0;

/// An axis with sigma <= 0 or non-finite is unconstrained.
bool valid_sigma(double s) { return std::isfinite(s) && s > 0.0; }

/// Short, stable name for a solver termination category. The report carries it
/// so a caller can tell "hit the iteration cap" from "converged".
const char* termination_name(ceres::TerminationType type) {
    switch (type) {
        case ceres::CONVERGENCE:
            return "convergence";
        case ceres::NO_CONVERGENCE:
            return "no_convergence";
        case ceres::FAILURE:
            return "numerical_failure";
        case ceres::USER_SUCCESS:
            return "user_success";
        case ceres::USER_FAILURE:
            return "user_failure";
    }
    return "unknown";
}

/// True when `point` is flagged in a check mask (and the mask covers it).
bool is_check_point(const std::vector<std::uint8_t>& check, std::size_t point) {
    return point < check.size() && check[point] != 0;
}

/// The effective check mask: BAProblem::checkpoint_point (when given) OR every
/// point carrying a BAControlPoint with checkpoint == true. Both spellings of
/// "this point only validates" therefore agree, and the solve excludes the
/// point's observations whichever one the caller used.
std::vector<std::uint8_t> effective_check_mask(const BAProblem& problem) {
    std::vector<std::uint8_t> mask(problem.points.size(), 0);
    if (!problem.checkpoint_point.empty()) {
        mask = problem.checkpoint_point;
    }
    for (const BAControlPoint& cp : problem.control_points) {
        if (cp.checkpoint && cp.point < mask.size()) {
            mask[cp.point] = 1;
        }
    }
    return mask;
}

/// A scale bar takes part in the solve only when it is not itself a check bar,
/// neither endpoint is a check point, and its length/sigma are usable.
bool scalebar_active(const std::vector<std::uint8_t>& check, const BAScalebar& bar) {
    return !bar.checkpoint && !is_check_point(check, bar.point_a) &&
           !is_check_point(check, bar.point_b) && std::isfinite(bar.length) &&
           bar.length > 0.0 && valid_sigma(bar.sigma);
}

/// Residual for a known 3-D position. Acts on the point block only; an axis
/// whose sigma is <= 0 or non-finite is left 0 and contributes nothing.
struct ControlPointCost {
    ControlPointCost(const Eigen::Vector3d& reference, const Eigen::Vector3d& sigma)
        : reference_(reference), sigma_(sigma) {}

    template <typename T>
    bool operator()(const T* const point, T* residual) const {
        for (int k = 0; k < 3; ++k) {
            const double s = sigma_[k];
            residual[k] = valid_sigma(s) ? (point[k] - T(reference_[k])) / T(s) : T(0);
        }
        return true;
    }

private:
    Eigen::Vector3d reference_;
    Eigen::Vector3d sigma_;
};

/// Residual for a measured distance between two points, with an analytic
/// Jacobian (the residual itself lives in detail::scalebar_residual_and_jacobian
/// so tests can compare it with autodiff).
class ScalebarCost : public ceres::SizedCostFunction<1, 3, 3> {
public:
    ScalebarCost(double length, double sigma) : length_(length), sigma_(sigma) {}

    bool Evaluate(const double* const* parameters, double* residuals,
                  double** jacobians) const override {
        detail::scalebar_residual_and_jacobian(
            parameters[0], parameters[1], length_, sigma_, residuals,
            jacobians == nullptr ? nullptr : jacobians[0],
            jacobians == nullptr ? nullptr : jacobians[1]);
        return true;
    }

private:
    double length_ = 0.0;
    double sigma_ = 0.001;
};

/// Calibration index for a camera: the sensor map when present, else the camera
/// index itself (the pre-existing one-calibration-per-camera layout).
std::size_t sensor_index(const BAProblem& problem, std::size_t camera) {
    return problem.camera_sensor.empty() ? camera : problem.camera_sensor[camera];
}

/// True when an observation by `camera` is modelled with a rolling shutter:
/// its sensor has the model enabled with a readout to start from (or free to
/// fit) and the camera has a usable partner pose.
bool uses_rolling_shutter(const BAProblem& problem, std::size_t camera) {
    if (problem.rolling_shutter.empty() || problem.camera_motion.empty()) {
        return false;
    }
    const std::size_t sensor = sensor_index(problem, camera);
    const RollingShutter& rs = problem.rolling_shutter[sensor];
    const BACameraMotion& motion = problem.camera_motion[camera];
    if (!rs.enabled || motion.partner < 0 || !(motion.dt_s != 0.0) ||
        !std::isfinite(motion.dt_s)) {
        return false;
    }
    const bool fit =
        !problem.fit_rolling_shutter.empty() && problem.fit_rolling_shutter[sensor] != 0;
    return fit || rs.effective_readout_s(problem.calibrations[sensor].height) > 0.0;
}

/// The camera-frame position of a point under the rolling-shutter pose of the
/// row `v` of `camera` (double precision twin of RollingShutterReprojectionCost).
Eigen::Vector3d rolling_shutter_camera_point(const BAProblem& problem, std::size_t camera,
                                             double v, double readout_s,
                                             const Eigen::Vector3d& p_world) {
    const std::size_t sensor = sensor_index(problem, camera);
    const RollingShutter& rs = problem.rolling_shutter[sensor];
    const BACameraMotion& motion = problem.camera_motion[camera];
    const BAPose& a = problem.poses[camera];
    const BAPose& b = problem.poses[static_cast<std::size_t>(motion.partner)];
    const double alpha =
        rs.row_fraction(v, problem.calibrations[sensor].height) * readout_s / motion.dt_s;
    Eigen::Matrix3d R;
    Eigen::Vector3d t;
    interpolate_pose(a.R, a.t, b.R, b.t, alpha, &R, &t);
    return R * p_world + t;
}

/// Cross-product matrix [v]_x, i.e. [v]_x w == v.cross(w).
Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
    Eigen::Matrix3d m;
    m << 0.0, -v.z(), v.y(),
         v.z(), 0.0, -v.x(),
         -v.y(), v.x(), 0.0;
    return m;
}

/// Triangulate one point from its observations with the final poses, using the
/// linear pinhole DLT (2x3 normal equations per observation). Each pixel is
/// turned back into a camera-frame ray with Calibration::unproject, so
/// distortion, affine terms and fisheye are all inverted. Rays with z > 0 use
/// the normalised form (x/z, y/z); a ray at or behind the image plane (a
/// fisheye ray beyond 90 degrees) uses the equivalent cross-product form
/// [ray]_x (R X + t) = 0. Each observation enters with its own 1/sigma^2
/// weight, the same weighting the bundle adjustment gives it. Check points are
/// only scored, never allowed to move the solve. Returns false for fewer than
/// two usable observations or a degenerate system.
bool triangulate_point(const BAProblem& problem, std::size_t point, Eigen::Vector3d* out) {
    Eigen::Matrix3d ata = Eigen::Matrix3d::Zero();
    Eigen::Vector3d atb = Eigen::Vector3d::Zero();
    std::size_t used = 0;
    for (const BAObservation& obs : problem.observations) {
        if (obs.point != point) {
            continue;
        }
        const Calibration& cal = problem.calibrations[sensor_index(problem, obs.camera)];
        if (!std::isfinite(cal.f) || cal.f == 0.0) {
            continue;
        }
        const Eigen::Vector3d ray = cal.unproject(obs.pixel);
        if (!ray.allFinite()) {
            continue;
        }
        const double weight =
            valid_sigma(obs.sigma_px) ? 1.0 / (obs.sigma_px * obs.sigma_px) : 1.0;
        const BAPose& pose = problem.poses[obs.camera];
        if (ray.z() > 0.0) {
            const double xn = ray.x() / ray.z();
            const double yn = ray.y() / ray.z();
            const Eigen::Vector3d r0 = pose.R.row(0).transpose();
            const Eigen::Vector3d r1 = pose.R.row(1).transpose();
            const Eigen::Vector3d r2 = pose.R.row(2).transpose();
            const Eigen::Vector3d row_a = xn * r2 - r0;
            const Eigen::Vector3d row_b = yn * r2 - r1;
            const double rhs_a = pose.t.x() - xn * pose.t.z();
            const double rhs_b = pose.t.y() - yn * pose.t.z();
            ata += weight * (row_a * row_a.transpose() + row_b * row_b.transpose());
            atb += weight * (row_a * rhs_a + row_b * rhs_b);
        } else {
            // [ray]_x (R X + t) = 0, i.e. (ray_x R) X = -ray_x t. The third
            // row is linearly dependent; the normal equations only add rank 2.
            const Eigen::Matrix3d a = skew(ray) * pose.R;
            const Eigen::Vector3d b = -(skew(ray) * pose.t);
            ata += weight * (a.transpose() * a);
            atb += weight * (a.transpose() * b);
        }
        ++used;
    }
    if (used < 2) {
        return false;
    }
    const Eigen::Vector3d x = ata.ldlt().solve(atb);
    if (!x.allFinite()) {
        return false;
    }
    *out = x;
    return true;
}

/// Fill the control/check/scale-bar part of the report from the final state.
/// Check points are re-triangulated from their observations and their positions
/// cached, so a check scale bar scores against re-triangulated endpoints; one
/// with fewer than two observations gets a NaN residual and is left out of the
/// RMS.
void fill_constraint_report(const BAProblem& problem,
                            const std::vector<std::uint8_t>& check, BAReport* report) {
    double control_sq = 0.0;
    double check_sq = 0.0;
    Eigen::Vector3d control_xyz = Eigen::Vector3d::Zero();
    Eigen::Vector3d check_xyz = Eigen::Vector3d::Zero();
    std::size_t control_n = 0;
    std::size_t check_n = 0;
    std::vector<Eigen::Vector3d> checked_pos(problem.points.size());
    std::vector<std::uint8_t> checked_ok(problem.points.size(), 0);
    for (const BAControlPoint& cp : problem.control_points) {
        if (!cp.checkpoint) {
            ++report->control_points;
            const Eigen::Vector3d control_residual =
                problem.points[cp.point] - cp.reference;
            control_sq += control_residual.squaredNorm();
            control_xyz += control_residual.cwiseProduct(control_residual);
            ++control_n;
            continue;
        }
        ++report->checkpoints;
        Eigen::Vector3d x;
        if (!triangulate_point(problem, cp.point, &x)) {
            report->checkpoint_residuals.push_back(
                Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN()));
            continue;
        }
        checked_pos[cp.point] = x;
        checked_ok[cp.point] = 1;
        const Eigen::Vector3d r = x - cp.reference;
        report->checkpoint_residuals.push_back(r);
        check_sq += r.squaredNorm();
        check_xyz += r.cwiseProduct(r);
        ++check_n;
    }
    double bar_sq = 0.0;
    std::size_t bar_n = 0;
    double checkbar_sq = 0.0;
    std::size_t checkbar_n = 0;
    // A check endpoint is scored at its re-triangulated position; a free
    // endpoint keeps the solved position.
    const auto bar_endpoint = [&](std::size_t i, Eigen::Vector3d* out) {
        if (is_check_point(check, i)) {
            if (i >= checked_ok.size() || checked_ok[i] == 0) {
                return false;
            }
            *out = checked_pos[i];
            return true;
        }
        *out = problem.points[i];
        return true;
    };
    for (const BAScalebar& bar : problem.scalebars) {
        const bool usable = std::isfinite(bar.length) && bar.length > 0.0 &&
                            valid_sigma(bar.sigma);
        if (!usable) {
            continue;
        }
        const bool check_bar = bar.checkpoint || is_check_point(check, bar.point_a) ||
                               is_check_point(check, bar.point_b);
        Eigen::Vector3d xa = Eigen::Vector3d::Zero();
        Eigen::Vector3d xb = Eigen::Vector3d::Zero();
        const bool ok_a = bar_endpoint(bar.point_a, &xa);
        const bool ok_b = bar_endpoint(bar.point_b, &xb);
        const bool ok = ok_a && ok_b;
        if (check_bar) {
            ++report->checkbars;
            if (!ok) {
                continue;
            }
            const double e = (xa - xb).norm() - bar.length;
            checkbar_sq += e * e;
            ++checkbar_n;
            continue;
        }
        if (!scalebar_active(check, bar)) {
            continue;
        }
        ++report->scalebars;
        const double e = (xa - xb).norm() - bar.length;
        bar_sq += e * e;
        ++bar_n;
    }
    const auto rms = [](double sum_sq, std::size_t n) {
        return n == 0 ? 0.0 : std::sqrt(sum_sq / static_cast<double>(n));
    };
    report->control_rms_m = rms(control_sq, control_n);
    report->checkpoint_rms_m = rms(check_sq, check_n);
    const auto rms_axis = [](const Eigen::Vector3d& sum_sq,
                             std::size_t n) -> Eigen::Vector3d {
        if (n == 0) {
            return Eigen::Vector3d::Zero();
        }
        return (sum_sq / static_cast<double>(n)).cwiseSqrt();
    };
    report->control_rms_xyz = rms_axis(control_xyz, control_n);
    report->checkpoint_rms_xyz = rms_axis(check_xyz, check_n);
    report->scalebar_rms_m = rms(bar_sq, bar_n);
    report->checkbar_rms_m = rms(checkbar_sq, checkbar_n);
}

/// Number of constrained prior axes (finite sigma > 0) over every prior,
/// centre and rotation alike.
std::size_t count_prior_axes(const BAProblem& problem) {
    std::size_t n = 0;
    for (const BACentrePrior& prior : problem.centre_priors) {
        for (int k = 0; k < 3; ++k) {
            const double s = prior.sigma[k];
            if (std::isfinite(s) && s > 0.0) {
                ++n;
            }
        }
    }
    for (const BARotationPrior& prior : problem.rotation_priors) {
        for (int k = 0; k < 3; ++k) {
            const double s = prior.sigma_rad[k];
            if (std::isfinite(s) && s > 0.0) {
                ++n;
            }
        }
    }
    return n;
}

/// RMS of the normalised prior residuals over all constrained axes: the
/// centre-prior (A - centre)/sigma with A the modelled antenna position, and
/// the rotation-prior delta_h/sigma, both from the current poses. 0 when there
/// are none.
double prior_rms_sigma(const BAProblem& problem) {
    double sum_sq = 0.0;
    std::size_t n = 0;
    for (const BACentrePrior& prior : problem.centre_priors) {
        const BAPose& pose = problem.poses[prior.camera];
        const Eigen::Vector3d centre =
            predicted_antenna_position(pose, prior.lever_arm);
        for (int k = 0; k < 3; ++k) {
            const double s = prior.sigma[k];
            if (std::isfinite(s) && s > 0.0) {
                const double r = (centre[k] - prior.centre[k]) / s;
                sum_sq += r * r;
                ++n;
            }
        }
    }
    for (const BARotationPrior& prior : problem.rotation_priors) {
        const Eigen::Vector3d residual =
            predicted_rotation_residual(problem.poses[prior.camera], prior);
        for (int k = 0; k < 3; ++k) {
            const double s = prior.sigma_rad[k];
            if (std::isfinite(s) && s > 0.0) {
                const double r = residual[k] / s;
                sum_sq += r * r;
                ++n;
            }
        }
    }
    return n == 0 ? 0.0 : std::sqrt(sum_sq / static_cast<double>(n));
}

}  // namespace

namespace detail {

Eigen::Vector3d rotation_log_matrix(const Eigen::Matrix3d& rotation) {
    // rotation_log expects ceres' column-major 9-element layout.
    double r[9];
    for (int col = 0; col < 3; ++col) {
        for (int row = 0; row < 3; ++row) {
            r[col * 3 + row] = rotation(row, col);
        }
    }
    double delta[3] = {0.0, 0.0, 0.0};
    rotation_log(r, delta);
    return Eigen::Vector3d(delta[0], delta[1], delta[2]);
}

Eigen::Matrix3d heading_frame_from_body(const Eigen::Matrix3d& world_from_body,
                                        bool* degenerate) {
    const Eigen::Vector3d up(0.0, 0.0, 1.0);
    // Body x is forward. Its world image is the heading direction when the
    // airframe is level; a pitched body leaves only its horizontal projection.
    Eigen::Vector3d flat = world_from_body.col(0);
    flat.z() = 0.0;
    bool fallback = flat.norm() < 1e-3;
    if (fallback) {
        // Body forward is ~vertical, so it carries no heading. Use whichever
        // body axis is most horizontal; body down (-e_z) is the natural first
        // choice for an airframe whose nose is up or down, then the side and
        // nose axes and their opposites.
        const std::array<Eigen::Vector3d, 6> candidates{
            -world_from_body.col(2), world_from_body.col(1),
            -world_from_body.col(1), world_from_body.col(0),
            -world_from_body.col(0), world_from_body.col(2)};
        double best = -1.0;
        for (const Eigen::Vector3d& candidate : candidates) {
            Eigen::Vector3d horizontal = candidate;
            horizontal.z() = 0.0;
            const double norm = horizontal.norm();
            if (norm > best) {
                best = norm;
                flat = horizontal;
            }
        }
    }
    const double length = flat.norm();
    const Eigen::Vector3d forward =
        length > 0.0 ? (flat / length).eval() : Eigen::Vector3d(1.0, 0.0, 0.0);
    const Eigen::Vector3d left = up.cross(forward);
    Eigen::Matrix3d frame;
    frame.col(0) = forward;
    frame.col(1) = left;
    frame.col(2) = up;
    if (degenerate != nullptr) {
        *degenerate = fallback;
    }
    return frame;
}

void scalebar_residual_and_jacobian(const double* a, const double* b, double length,
                                    double sigma, double* residual, double* jac_a,
                                    double* jac_b) {
    const double d0 = a[0] - b[0];
    const double d1 = a[1] - b[1];
    const double d2 = a[2] - b[2];
    const double dist = std::sqrt(d0 * d0 + d1 * d1 + d2 * d2);
    const auto zero_jacobians = [&]() {
        for (int k = 0; k < 3; ++k) {
            if (jac_a != nullptr) {
                jac_a[k] = 0.0;
            }
            if (jac_b != nullptr) {
                jac_b[k] = 0.0;
            }
        }
    };
    if (!std::isfinite(length) || length <= 0.0 || !valid_sigma(sigma) ||
        !std::isfinite(dist)) {
        residual[0] = 0.0;
        zero_jacobians();
        return;
    }
    if (!(dist > 1e-12)) {
        // Coincident endpoints: the distance has no usable gradient, but the
        // honest residual is still (0 - length)/sigma. Keeping it with a zero
        // Jacobian reports the truth without letting the solve chase a
        // direction it cannot observe.
        residual[0] = -length / sigma;
        zero_jacobians();
        return;
    }
    residual[0] = (dist - length) / sigma;
    const double factor = 1.0 / (dist * sigma);
    const double g0 = d0 * factor;
    const double g1 = d1 * factor;
    const double g2 = d2 * factor;
    if (jac_a != nullptr) {
        jac_a[0] = g0;
        jac_a[1] = g1;
        jac_a[2] = g2;
    }
    if (jac_b != nullptr) {
        jac_b[0] = -g0;
        jac_b[1] = -g1;
        jac_b[2] = -g2;
    }
}

}  // namespace detail

double reprojection_rms_px(const BAProblem& problem) {
    if (problem.observations.empty()) {
        return 0.0;
    }
    // Check-point observations are scored separately (and only after
    // re-triangulation), so they must not dilute the image-space RMS.
    const std::vector<std::uint8_t> check = effective_check_mask(problem);
    double sum_sq = 0.0;
    std::size_t used = 0;
    double params[kCalibrationParamCount] = {};
    for (const BAObservation& obs : problem.observations) {
        if (is_check_point(check, obs.point)) {
            continue;
        }
        ++used;
        const Calibration& cal = problem.calibrations[sensor_index(problem, obs.camera)];
        pack_calibration(cal, params);

        const BAPose& pose = problem.poses[obs.camera];
        const Eigen::Vector3d p_world = problem.points[obs.point];
        Eigen::Vector3d p_cam = pose.R * p_world + pose.t;
        if (uses_rolling_shutter(problem, obs.camera)) {
            const std::size_t sensor = sensor_index(problem, obs.camera);
            p_cam = rolling_shutter_camera_point(
                problem, obs.camera, obs.pixel.y(),
                problem.rolling_shutter[sensor].effective_readout_s(cal.height), p_world);
        }

        double err = 0.0;
        if (cal.type == CameraType::Frame && !(p_cam.z() > 0.0)) {
            // Behind the image plane: charge the fixed large error instead of
            // letting project() throw.
            const double d = kBehindCameraErrorPx;
            err = std::sqrt(d * d + d * d);
        } else {
            double uv[2] = {};
            const double p_in[3] = {p_cam.x(), p_cam.y(), p_cam.z()};
            if (try_project_point<double>(cal.type, cal.width, cal.height, params, p_in, uv)) {
                const double du = uv[0] - obs.pixel.x();
                const double dv = uv[1] - obs.pixel.y();
                err = std::hypot(du, dv);
            } else {
                err = std::sqrt(2.0) * kBehindCameraErrorPx;  // undefined: charge the fixed error
            }
        }
        sum_sq += err * err;
    }
    return used == 0 ? 0.0 : std::sqrt(sum_sq / static_cast<double>(used));
}

int choose_scale_anchor_axis(const BAPose& pose0, const BAPose& pose1) {
    // The baseline in camera-1 coordinates: the transform mapping camera 0's
    // centre into camera 1's frame. t_rel is the ONLY part of t1 that responds
    // to a scale about pose0's centre (see the gauge note in the header), so its
    // largest component is the one to pin.
    const Eigen::Vector3d t_rel = pose1.t - pose1.R * pose0.R.transpose() * pose0.t;
    int axis = 0;
    if (std::abs(t_rel.y()) > std::abs(t_rel[axis])) {
        axis = 1;
    }
    if (std::abs(t_rel.z()) > std::abs(t_rel[axis])) {
        axis = 2;
    }
    return axis;
}

BAReport bundle_adjust(BAProblem& problem, const BAOptions& options) {
    // ---- Validation ------------------------------------------------------
    const std::size_t num_cameras = problem.poses.size();
    const std::size_t num_calibrations = problem.calibrations.size();
    if (problem.camera_sensor.empty()) {
        // Pre-existing layout: one calibration per camera.
        if (num_calibrations != num_cameras) {
            throw ValueError("bundle_adjust: calibrations.size() != poses.size()");
        }
    } else {
        if (problem.camera_sensor.size() != num_cameras) {
            throw ValueError("bundle_adjust: camera_sensor.size() != poses.size()");
        }
        for (const std::size_t sensor : problem.camera_sensor) {
            if (sensor >= num_calibrations) {
                throw ValueError("bundle_adjust: camera_sensor index out of range");
            }
        }
    }
    if (!problem.rolling_shutter.empty() && problem.rolling_shutter.size() != num_calibrations) {
        throw ValueError("bundle_adjust: rolling_shutter.size() != calibrations.size()");
    }
    if (!problem.fit_rolling_shutter.empty() &&
        problem.fit_rolling_shutter.size() != num_calibrations) {
        throw ValueError("bundle_adjust: fit_rolling_shutter.size() != calibrations.size()");
    }
    if (!problem.camera_motion.empty()) {
        if (problem.camera_motion.size() != num_cameras) {
            throw ValueError("bundle_adjust: camera_motion.size() != poses.size()");
        }
        for (std::size_t i = 0; i < num_cameras; ++i) {
            const int partner = problem.camera_motion[i].partner;
            if (partner >= 0 && (static_cast<std::size_t>(partner) >= num_cameras ||
                                 static_cast<std::size_t>(partner) == i)) {
                throw ValueError("bundle_adjust: camera_motion partner out of range or self");
            }
        }
    }
    if (!problem.fit_intrinsics.empty() && problem.fit_intrinsics.size() != num_calibrations) {
        throw ValueError("bundle_adjust: fit_intrinsics.size() != calibrations.size()");
    }
    if (!problem.fixed_pose.empty() && problem.fixed_pose.size() != num_cameras) {
        throw ValueError("bundle_adjust: fixed_pose.size() != poses.size()");
    }
    for (const BAObservation& obs : problem.observations) {
        if (obs.camera >= num_cameras) {
            throw ValueError("bundle_adjust: observation camera index out of range");
        }
        if (obs.point >= problem.points.size()) {
            throw ValueError("bundle_adjust: observation point index out of range");
        }
    }
    for (const BACentrePrior& prior : problem.centre_priors) {
        if (prior.camera >= num_cameras) {
            throw ValueError("bundle_adjust: centre_prior camera index out of range");
        }
    }
    for (const BARotationPrior& prior : problem.rotation_priors) {
        if (prior.camera >= num_cameras) {
            throw ValueError("bundle_adjust: rotation_prior camera index out of range");
        }
    }
    if (problem.scale_anchor_camera >= 0) {
        if (static_cast<std::size_t>(problem.scale_anchor_camera) >= num_cameras) {
            throw ValueError("bundle_adjust: scale_anchor_camera out of range");
        }
        if (problem.scale_anchor_axis < 0 || problem.scale_anchor_axis > 2) {
            throw ValueError("bundle_adjust: scale_anchor_axis out of range");
        }
    }
    if (!problem.checkpoint_point.empty() &&
        problem.checkpoint_point.size() != problem.points.size()) {
        throw ValueError("bundle_adjust: checkpoint_point.size() != points.size()");
    }
    for (const BAControlPoint& cp : problem.control_points) {
        if (cp.point >= problem.points.size()) {
            throw ValueError("bundle_adjust: control point index out of range");
        }
    }
    // One effective mask for both spellings of "check point": an entry in
    // checkpoint_point or a BAControlPoint with checkpoint == true.
    const std::vector<std::uint8_t> check_mask = effective_check_mask(problem);
    // A checkpoint_point entry with no BAControlPoint at all would drop the
    // point's observations and then have no reference to report it against.
    for (std::size_t i = 0; i < problem.checkpoint_point.size(); ++i) {
        if (problem.checkpoint_point[i] == 0) {
            continue;
        }
        bool has_control = false;
        for (const BAControlPoint& cp : problem.control_points) {
            if (cp.point == i) {
                has_control = true;
                break;
            }
        }
        if (!has_control) {
            throw ValueError("bundle_adjust: checkpoint_point entry has no control point");
        }
    }
    // Two non-check control points for one point would weight it twice.
    for (std::size_t a = 0; a < problem.control_points.size(); ++a) {
        if (problem.control_points[a].checkpoint) {
            continue;
        }
        for (std::size_t b = a + 1; b < problem.control_points.size(); ++b) {
            if (!problem.control_points[b].checkpoint &&
                problem.control_points[b].point == problem.control_points[a].point) {
                throw ValueError("bundle_adjust: duplicate control point");
            }
        }
    }
    for (const BAControlPoint& cp : problem.control_points) {
        if (!cp.checkpoint && is_check_point(check_mask, cp.point)) {
            throw ValueError("bundle_adjust: control point refers to a check point");
        }
    }
    for (const BAScalebar& bar : problem.scalebars) {
        if (bar.point_a >= problem.points.size() || bar.point_b >= problem.points.size()) {
            throw ValueError("bundle_adjust: scale bar point index out of range");
        }
    }

    BAReport report;
    report.observations = problem.observations.size();
    report.priors = count_prior_axes(problem);
    const bool has_priors =
        !problem.centre_priors.empty() || !problem.rotation_priors.empty();
    const bool has_constraints =
        has_priors || !problem.control_points.empty() || !problem.scalebars.empty();
    if ((problem.observations.empty() && !has_constraints) ||
        (problem.points.empty() && !has_constraints) || num_cameras == 0) {
        report.usable = true;
        report.initial_rms_px = reprojection_rms_px(problem);
        report.final_rms_px = report.initial_rms_px;
        report.prior_rms_sigma = prior_rms_sigma(problem);
        fill_constraint_report(problem, check_mask, &report);
        return report;
    }

    report.initial_rms_px = reprojection_rms_px(problem);

    // ---- Parameter blocks ------------------------------------------------
    const std::vector<BAPose> original_poses = problem.poses;
    std::vector<std::array<double, 6>> cam_blocks(num_cameras);
    for (std::size_t i = 0; i < num_cameras; ++i) {
        double angle_axis[3] = {};
        ceres::RotationMatrixToAngleAxis(problem.poses[i].R.data(), angle_axis);
        cam_blocks[i] = {angle_axis[0],
                         angle_axis[1],
                         angle_axis[2],
                         problem.poses[i].t.x(),
                         problem.poses[i].t.y(),
                         problem.poses[i].t.z()};
    }
    std::vector<std::array<double, 3>> point_blocks(problem.points.size());
    for (std::size_t i = 0; i < problem.points.size(); ++i) {
        point_blocks[i] = {problem.points[i].x(), problem.points[i].y(), problem.points[i].z()};
    }
    // One kCalibrationParamCount-double intrinsics block per calibration, shared by every camera
    // that maps to it. Unchanged coefficients are held via SubsetManifold below.
    std::vector<std::array<double, kCalibrationParamCount>> intr_blocks(num_calibrations);
    for (std::size_t i = 0; i < num_calibrations; ++i) {
        pack_calibration(problem.calibrations[i], intr_blocks[i].data());
    }

    // Rolling-shutter readout times: one double per calibration, a constant
    // unless the problem asks to fit it.
    std::vector<std::array<double, 1>> readout_blocks(num_calibrations);
    for (std::size_t i = 0; i < num_calibrations; ++i) {
        const double readout =
            problem.rolling_shutter.empty()
                ? 0.0
                : problem.rolling_shutter[i].effective_readout_s(problem.calibrations[i].height);
        readout_blocks[i] = {readout};
    }

    // The Problem takes ownership of the loss function (allocated once, shared
    // by every residual block, freed by the Problem), so no smart pointer here.
    // Allocate lazily: a problem whose observations are all check points adds no
    // reprojection block, and an eagerly allocated loss would leak.
    ceres::LossFunction* loss = nullptr;
    const auto loss_ptr = [&]() -> ceres::LossFunction* {
        if (options.loss_scale_px <= 0.0) {
            return nullptr;
        }
        if (loss == nullptr) {
            loss = new ceres::CauchyLoss(options.loss_scale_px);
        }
        return loss;
    };
    // Priors use their own robust loss (Huber, 3 sigma), owned by the Problem.
    ceres::LossFunction* prior_loss = nullptr;
    if (!problem.centre_priors.empty() || !problem.rotation_priors.empty()) {
        prior_loss = new ceres::HuberLoss(kPriorLossScaleSigma);
    }
    ceres::Problem ceres_problem;

    // Observations of a point that carries a control residual (or is an
    // endpoint of an active scale bar) get a Huber loss instead of the shared
    // Cauchy one, scaled to kControlObservationLossScale * loss_scale_px.
    // Cauchy's influence falls to ~0 for a large residual, which would let the
    // point detach from its rays; Huber keeps a constant influence so the rays
    // keep pulling the poses along.
    std::vector<std::uint8_t> control_observation(problem.points.size(), 0);
    for (const BAControlPoint& cp : problem.control_points) {
        if (!cp.checkpoint) {
            control_observation[cp.point] = 1;
        }
    }
    for (const BAScalebar& bar : problem.scalebars) {
        if (scalebar_active(check_mask, bar)) {
            control_observation[bar.point_a] = 1;
            control_observation[bar.point_b] = 1;
        }
    }
    // Lazily allocated so a problem with no control observations (or a run
    // without a robust loss) never leaks one. The Problem takes ownership once
    // a block is added, same as the shared Cauchy loss above.
    ceres::LossFunction* control_observation_loss = nullptr;
    const auto control_observation_loss_ptr = [&]() -> ceres::LossFunction* {
        if (options.loss_scale_px <= 0.0) {
            return nullptr;
        }
        if (control_observation_loss == nullptr) {
            control_observation_loss =
                new ceres::HuberLoss(kControlObservationLossScale * options.loss_scale_px);
        }
        return control_observation_loss;
    };

    for (const BAObservation& obs : problem.observations) {
        // Check points must have zero influence on the estimate.
        if (is_check_point(check_mask, obs.point)) {
            continue;
        }
        const std::size_t sensor = sensor_index(problem, obs.camera);
        const Calibration& cal = problem.calibrations[sensor];
        ceres::LossFunction* obs_loss =
            control_observation[obs.point] != 0 ? control_observation_loss_ptr() : loss_ptr();
        if (uses_rolling_shutter(problem, obs.camera)) {
            const BACameraMotion& motion = problem.camera_motion[obs.camera];
            const std::size_t partner = static_cast<std::size_t>(motion.partner);
            auto* rs_cost = new ceres::AutoDiffCostFunction<RollingShutterReprojectionCost, 2, 3,
                                                            3, 3, 3, 3, kCalibrationParamCount, 1>(
                new RollingShutterReprojectionCost(
                    cal.type, cal.width, cal.height, obs.pixel, obs.sigma_px,
                    problem.rolling_shutter[sensor].row_fraction(obs.pixel.y(), cal.height),
                    motion.dt_s));
            ceres_problem.AddResidualBlock(
                rs_cost, obs_loss, cam_blocks[obs.camera].data(),
                cam_blocks[obs.camera].data() + 3, cam_blocks[partner].data(),
                cam_blocks[partner].data() + 3, point_blocks[obs.point].data(),
                intr_blocks[sensor].data(), readout_blocks[sensor].data());
            continue;
        }
        auto* cost = new ceres::AutoDiffCostFunction<ReprojectionCost, 2, 3, 3, 3, kCalibrationParamCount>(
            new ReprojectionCost(cal.type, cal.width, cal.height, obs.pixel, obs.sigma_px));
        ceres_problem.AddResidualBlock(cost, obs_loss, cam_blocks[obs.camera].data(),
                                       cam_blocks[obs.camera].data() + 3, point_blocks[obs.point].data(),
                                       intr_blocks[sensor].data());
    }
    for (const BACentrePrior& prior : problem.centre_priors) {
        auto* cost = new ceres::AutoDiffCostFunction<CentrePriorCost, 3, 3, 3>(
            new CentrePriorCost(prior.centre, prior.sigma, prior.lever_arm));
        ceres_problem.AddResidualBlock(cost, prior_loss, cam_blocks[prior.camera].data(),
                                       cam_blocks[prior.camera].data() + 3);
    }
    for (const BARotationPrior& prior : problem.rotation_priors) {
        auto* cost = new ceres::AutoDiffCostFunction<RotationPriorCost, 3, 3>(
            new RotationPriorCost(prior.measured, prior.heading_frame, prior.sigma_rad));
        ceres_problem.AddResidualBlock(cost, prior_loss, cam_blocks[prior.camera].data());
    }
    for (const BARigConstraint& rig : problem.rig_constraints) {
        if (rig.camera_a >= num_cameras || rig.camera_b >= num_cameras ||
            rig.camera_a == rig.camera_b) {
            throw ValueError("bundle_adjust: rig constraint camera index out of range");
        }
        ceres_problem.AddResidualBlock(make_rig_cost(rig), nullptr,
                                       cam_blocks[rig.camera_a].data(),
                                       cam_blocks[rig.camera_a].data() + 3,
                                       cam_blocks[rig.camera_b].data(),
                                       cam_blocks[rig.camera_b].data() + 3);
    }

    // Control points and scale bars share the priors' robust loss (Huber, 3
    // sigma in sigma units). The Problem owns the loss; allocate lazily so no
    // block-free run leaks one.
    ceres::LossFunction* constraint_loss = nullptr;
    const auto constraint_loss_ptr = [&constraint_loss]() -> ceres::LossFunction* {
        if (constraint_loss == nullptr) {
            constraint_loss = new ceres::HuberLoss(kPriorLossScaleSigma);
        }
        return constraint_loss;
    };
    for (const BAControlPoint& cp : problem.control_points) {
        if (cp.checkpoint) {
            continue;
        }
        auto* cost = new ceres::AutoDiffCostFunction<ControlPointCost, 3, 3>(
            new ControlPointCost(cp.reference, cp.sigma));
        ceres_problem.AddResidualBlock(cost, constraint_loss_ptr(), point_blocks[cp.point].data());
    }
    for (const BAScalebar& bar : problem.scalebars) {
        if (!scalebar_active(check_mask, bar)) {
            continue;
        }
        auto* cost = new ScalebarCost(bar.length, bar.sigma);
        ceres_problem.AddResidualBlock(cost, constraint_loss_ptr(),
                                       point_blocks[bar.point_a].data(),
                                       point_blocks[bar.point_b].data());
    }

    // ---- Gauge fixes -----------------------------------------------------
    for (std::size_t i = 0; i < num_cameras; ++i) {
        const bool fixed = !problem.fixed_pose.empty() && problem.fixed_pose[i] != 0;
        // A camera whose every observation was excluded (e.g. all on check
        // points) has no residual, so Ceres never registered its blocks and
        // would abort on SetParameterBlockConstant. Such a block is untouched
        // by the solve anyway.
        if (fixed && ceres_problem.HasParameterBlock(cam_blocks[i].data())) {
            ceres_problem.SetParameterBlockConstant(cam_blocks[i].data());
            ceres_problem.SetParameterBlockConstant(cam_blocks[i].data() + 3);
        }
    }
    for (std::size_t s = 0; s < num_calibrations; ++s) {
        if (!ceres_problem.HasParameterBlock(readout_blocks[s].data())) {
            continue;
        }
        const bool fit =
            !problem.fit_rolling_shutter.empty() && problem.fit_rolling_shutter[s] != 0;
        if (fit) {
            ceres_problem.SetParameterLowerBound(readout_blocks[s].data(), 0, 0.0);
        } else {
            ceres_problem.SetParameterBlockConstant(readout_blocks[s].data());
        }
    }
    if (problem.scale_anchor_camera >= 0) {
        const std::size_t cam = static_cast<std::size_t>(problem.scale_anchor_camera);
        const bool pose_fixed = !problem.fixed_pose.empty() && problem.fixed_pose[cam] != 0;
        if (!pose_fixed && ceres_problem.HasParameterBlock(cam_blocks[cam].data() + 3)) {
            ceres_problem.SetManifold(cam_blocks[cam].data() + 3,
                                      new ceres::SubsetManifold(
                                          3, {problem.scale_anchor_axis}));
        }
    }
    // Intrinsics: a block with no free coefficients is constant; otherwise the
    // fixed indices are pinned with a SubsetManifold, leaving the free ones to
    // the solver. f (index 0), when free, gets a lower bound of 1e-3 * max(W, H).
    for (std::size_t s = 0; s < num_calibrations; ++s) {
        if (!ceres_problem.HasParameterBlock(intr_blocks[s].data())) {
            continue;  // no residual uses this calibration (see the pose note above)
        }
        if (problem.fit_intrinsics.empty()) {
            ceres_problem.SetParameterBlockConstant(intr_blocks[s].data());
            continue;
        }
        std::vector<int> fixed;
        for (int k = 0; k < kCalibrationParamCount; ++k) {
            if (!problem.fit_intrinsics[s][static_cast<std::size_t>(k)]) {
                fixed.push_back(k);
            }
        }
        if (fixed.size() == static_cast<std::size_t>(kCalibrationParamCount)) {
            ceres_problem.SetParameterBlockConstant(intr_blocks[s].data());
            continue;
        }
        if (!fixed.empty()) {
            ceres_problem.SetManifold(intr_blocks[s].data(),
                                      new ceres::SubsetManifold(kCalibrationParamCount, fixed));
        }
        if (problem.fit_intrinsics[s][0]) {
            const Calibration& cal = problem.calibrations[s];
            const double bound =
                1e-3 * static_cast<double>(std::max(cal.width, cal.height));
            ceres_problem.SetParameterLowerBound(intr_blocks[s].data(), 0, bound);
        }
    }
    // Points with no observations are simply never added to the Problem, so
    // they cannot move and need no explicit constant marking.

    // ---- Solve -----------------------------------------------------------
    // A non-positive iteration limit is an evaluation-only pass: the objective
    // is evaluated at the given state and no optimiser step is taken. It is
    // used to obtain the posterior covariance at an already accepted solution
    // without moving it (Ceres rejects max_num_iterations == 0 itself).
    const bool stepped = options.max_iterations > 0;
    ceres::Solver::Summary summary;
    double evaluated_cost = 0.0;
    bool evaluated_ok = false;
    if (stepped) {
        ceres::Solver::Options solver_options;
        solver_options.linear_solver_type = ceres::SPARSE_SCHUR;
        solver_options.minimizer_type = ceres::TRUST_REGION;
        solver_options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
        solver_options.max_num_iterations = options.max_iterations;
        solver_options.function_tolerance = options.function_tolerance;
        if (options.num_threads > 0) {
            solver_options.num_threads = options.num_threads;
        }
        solver_options.logging_type = ceres::SILENT;
        ceres::Solve(solver_options, &ceres_problem, &summary);
    } else {
        evaluated_ok = ceres_problem.Evaluate(ceres::Problem::EvaluateOptions(),
                                              &evaluated_cost, nullptr, nullptr, nullptr);
    }

    // Exact dimensions of the solve. Ceres knows which blocks are constant and
    // removes manifold-held components from each block's tangent space, so this
    // respects SubsetManifold-held intrinsics, fixed poses and blocks that were
    // never added because nothing observed them.
    std::vector<double*> parameter_blocks;
    ceres_problem.GetParameterBlocks(&parameter_blocks);
    std::size_t free_parameter_count = 0;
    for (double* block : parameter_blocks) {
        if (ceres_problem.IsParameterBlockConstant(block)) {
            continue;
        }
        const int tangent_size = ceres_problem.ParameterBlockTangentSize(block);
        if (tangent_size > 0) {
            free_parameter_count += static_cast<std::size_t>(tangent_size);
        }
    }

    // ---- Write back ------------------------------------------------------
    // An evaluation-only pass leaves every parameter block as it was, so the
    // state must not be round-tripped through the angle-axis representation.
    if (stepped) {
        // Fixed cameras are restored bitwise, not round-tripped through Ceres:
        // R -> angle-axis -> R is only accurate to ~1e-16, and a fixed pose must
        // come back exactly as given.
        for (std::size_t i = 0; i < num_cameras; ++i) {
            const bool fixed = !problem.fixed_pose.empty() && problem.fixed_pose[i] != 0;
            if (fixed) {
                problem.poses[i] = original_poses[i];
                continue;
            }
            double R[9] = {};
            ceres::AngleAxisToRotationMatrix(cam_blocks[i].data(), R);
            problem.poses[i].R << R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8];
            problem.poses[i].t =
                Eigen::Vector3d(cam_blocks[i][3], cam_blocks[i][4], cam_blocks[i][5]);
        }
        for (std::size_t i = 0; i < problem.points.size(); ++i) {
            problem.points[i] = Eigen::Vector3d(
                point_blocks[i][0], point_blocks[i][1], point_blocks[i][2]);
        }
        // Fitted rolling-shutter readout times.
        if (!problem.fit_rolling_shutter.empty()) {
            for (std::size_t s = 0; s < num_calibrations; ++s) {
                if (problem.fit_rolling_shutter[s] != 0 &&
                    ceres_problem.HasParameterBlock(readout_blocks[s].data())) {
                    problem.rolling_shutter[s].readout_time_s = readout_blocks[s][0];
                    problem.rolling_shutter[s].line_delay_s =
                        readout_blocks[s][0] / static_cast<double>(problem.calibrations[s].height);
                }
            }
        }
        // Intrinsics: write back only the coefficients marked free, so entries
        // held fixed come back bitwise as given (the block holds them unchanged
        // anyway, but this makes that guarantee explicit).
        if (!problem.fit_intrinsics.empty()) {
            for (std::size_t s = 0; s < num_calibrations; ++s) {
                Calibration& c = problem.calibrations[s];
                const std::array<double, kCalibrationParamCount>& b = intr_blocks[s];
                const std::array<bool, kCalibrationParamCount>& fit =
                    problem.fit_intrinsics[s];
                if (fit[0]) c.f = b[0];
                if (fit[1]) c.cx = b[1];
                if (fit[2]) c.cy = b[2];
                if (fit[3]) c.b1 = b[3];
                if (fit[4]) c.b2 = b[4];
                if (fit[5]) c.k1 = b[5];
                if (fit[6]) c.k2 = b[6];
                if (fit[7]) c.k3 = b[7];
                if (fit[8]) c.k4 = b[8];
                if (fit[9]) c.p1 = b[9];
                if (fit[10]) c.p2 = b[10];
                if (fit[11]) c.p3 = b[11];
                if (fit[12]) c.p4 = b[12];
            }
        }
    }

    if (stepped) {
        report.usable = summary.IsSolutionUsable();
        report.iterations = static_cast<int>(summary.iterations.size());
        report.robust_cost = summary.final_cost;
        report.initial_cost = summary.initial_cost;
        if (!summary.iterations.empty()) {
            const double cost = summary.iterations.back().cost;
            const double change = summary.iterations.back().cost_change;
            report.final_relative_cost_change =
                std::isfinite(cost) && cost > 0.0 ? std::abs(change) / cost : 0.0;
        }
        report.termination = termination_name(summary.termination_type);
        report.cost_valid =
            std::isfinite(summary.final_cost) && summary.final_cost >= 0.0;
    } else {
        // A finite evaluation of the given state is a usable cost, even though
        // no trust-region step was taken.
        report.usable = evaluated_ok && std::isfinite(evaluated_cost);
        report.iterations = 0;
        report.robust_cost = evaluated_cost;
        report.initial_cost = evaluated_cost;
        report.cost_valid =
            evaluated_ok && std::isfinite(evaluated_cost) && evaluated_cost >= 0.0;
    }
    report.residual_count = static_cast<std::size_t>(ceres_problem.NumResiduals());
    report.free_parameter_count = free_parameter_count;
    const std::size_t redundancy =
        report.residual_count > report.free_parameter_count
            ? report.residual_count - report.free_parameter_count
            : 0;
    report.sigma0_squared =
        (report.cost_valid && redundancy > 0)
            ? 2.0 * report.robust_cost / static_cast<double>(redundancy)
            : 0.0;

    if (options.compute_camera_covariance || options.compute_point_covariance ||
        options.compute_calibration_covariance) {
        if (!report.usable || !report.cost_valid ||
            report.residual_count <= report.free_parameter_count) {
            // sigma0^2 is only defined when the solve produced a usable cost
            // and the residual count exceeds the free parameters; without it a
            // posterior covariance would be meaningless (or negative).
            report.covariance_valid = false;
            report.covariance_reason =
                "covariance skipped: the solve has no usable redundancy";
        } else {
            CovarianceRequest request;
            request.cameras = options.compute_camera_covariance;
            request.points = options.compute_point_covariance;
            request.calibrations = options.compute_calibration_covariance;
            request.max_cameras = options.covariance_max_cameras;
            request.max_points = options.covariance_max_points;
            CovarianceBlocks blocks;
            blocks.cameras.reserve(num_cameras);
            for (std::array<double, 6>& block : cam_blocks) {
                blocks.cameras.push_back(block.data());
            }
            blocks.points.reserve(point_blocks.size());
            for (std::array<double, 3>& block : point_blocks) {
                blocks.points.push_back(block.data());
            }
            blocks.calibrations.reserve(num_calibrations);
            for (std::array<double, kCalibrationParamCount>& block : intr_blocks) {
                blocks.calibrations.push_back(block.data());
            }
            CovarianceOutput covariance =
                compute_covariance(ceres_problem, blocks, request, report.sigma0_squared);
            report.covariance_valid = covariance.valid;
            report.covariance_reason = std::move(covariance.reason);
            report.camera_covariance = std::move(covariance.camera_covariance);
            report.point_covariance = std::move(covariance.point_covariance);
            report.calibration_covariance = std::move(covariance.calibration_covariance);
        }
    }

    if (!problem.rolling_shutter.empty()) {
        for (std::size_t s = 0; s < num_calibrations; ++s) {
            report.rolling_shutter_readout_s.push_back(
                problem.rolling_shutter[s].effective_readout_s(problem.calibrations[s].height));
        }
    }
    report.final_rms_px = reprojection_rms_px(problem);
    report.prior_rms_sigma = prior_rms_sigma(problem);
    fill_constraint_report(problem, check_mask, &report);
    return report;
}

}  // namespace alphashape::sfm
