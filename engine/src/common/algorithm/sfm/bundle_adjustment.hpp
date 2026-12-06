#pragma once

// Milestone 4: bundle adjustment over a fixed set of calibrated cameras.
//
// The problem is the standard one — minimise the sum of squared reprojection
// errors of 3-D points seen by pinhole / fisheye cameras — solved with Ceres
// (sparse Schur, Levenberg-Marquardt, autodiff through the *same*
// project_point<T> the runtime uses; see model/camera/calibration.hpp).
//
// This header deliberately keeps Ceres out of the public surface: callers get
// plain Eigen types, so the solver dependency never leaks into the rest of the
// engine. Interiors (cost functors, Ceres options) live in the .cpp.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "common/algorithm/sfm/control_points.hpp"
#include "model/camera/calibration.hpp"
#include "model/camera/rolling_shutter.hpp"

namespace alphashape::sfm {

/// World->camera: X_cam = R X_world + t.  (Same layout as sfm::AbsolutePose,
/// which another module defines; keep these two field-compatible: R then t.)
struct BAPose {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
};

/// One 2-D measurement of a 3-D point in one camera.
struct BAObservation {
    std::size_t camera = 0;  ///< index into BAProblem::poses / calibrations
    std::size_t point = 0;   ///< index into BAProblem::points
    Eigen::Vector2d pixel;   ///< Calibration pixel convention (top-left pixel centre = (0.5,0.5))
    /// 1-sigma image-space accuracy of this measurement, pixels. Each residual
    /// is divided by it, so every observation carries its own weight 1/sigma^2
    /// in the one weighted least-squares system (Triggs et al. 2000). A value
    /// that is not finite and positive means "unweighted": 1 px, the historical
    /// shared weight.
    double sigma_px = 0.0;
};

/// A GPS-like prior on one camera centre, in the problem's coordinate frame.
/// For each axis k with a finite sigma[k] > 0 the solve adds
///     ((C[k] - centre[k]) / sigma[k])^2
/// with C = -R^T t the camera centre of that pose. An axis with sigma <= 0 or
/// non-finite contributes nothing (residual 0). Priors are robustified with a
/// Huber loss of scale 3 in sigma units (see bundle_adjust) so one bad fix
/// cannot drag the solution.
struct BACentrePrior {
    std::size_t camera = 0;   ///< index into BAProblem::poses
    Eigen::Vector3d centre;   ///< measured camera centre, in the problem's coordinate frame
    Eigen::Vector3d sigma;    ///< per-axis standard deviation; sigma <= 0 or non-finite => axis unconstrained

    /// GNSS antenna lever arm in the CAMERA frame (x right, y down, z
    /// forward), in the problem's local units, already rotated by the sensor's
    /// body->camera boresight. The prior constrains the antenna position
    /// `C + R^T * lever_arm`, not the projection centre `C`; zero means the
    /// reference measures the projection centre (the pre-WP-13.19 behaviour).
    Eigen::Vector3d lever_arm = Eigen::Vector3d::Zero();
};

/// A fixed relative pose between two cameras of a rig (camera `a` is the rig's
/// free master). With X_b = R_ab X_a + t_ab for X_a in camera a's frame, the
/// solve adds six residuals: the log of the relative-rotation error divided by
/// `sigma_rotation` (rad), and the relative-translation difference, expressed
/// in a's frame, divided by `sigma_translation` (problem units). See
/// rig_constraints.hpp for the builders and the default weights.
struct BARigConstraint {
    std::size_t camera_a = 0;  ///< index into BAProblem::poses
    std::size_t camera_b = 0;
    Eigen::Matrix3d R_ab = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_ab = Eigen::Vector3d::Zero();
    double sigma_rotation = 1e-4;
    double sigma_translation = 1e-4;
};

/// The position a centre prior measures for `pose`: the camera centre, or the
/// mounted antenna when a lever arm is supplied. With C = -R^T t (the camera
/// centre) the modelled antenna is A = C + R^T * lever_arm, in the same frame
/// as the pose. Zero lever reproduces the centre exactly; CentrePriorCost
/// evaluates the same expression.
Eigen::Vector3d predicted_antenna_position(const BAPose& pose,
                                           const Eigen::Vector3d& lever_arm);

/// A stochastic prior on one camera's attitude, in the problem frame (WP-13.21).
///
/// With `R` the pose's world->camera rotation and `R_meas` the measured
/// world->camera rotation, camera-to-world is the transpose, so the rotation
/// that takes the measurement onto the estimate is
///
///     E = R_est_cw * R_meas_cw^T = R^T * R_meas,
///     delta_w = Log(E),                     (a small rotation in the problem frame)
///     delta_h = heading_frame^T * delta_w,  (components in heading axes)
///     residual = (delta_h.z / sigma_yaw,
///                 delta_h.y / sigma_pitch,
///                 delta_h.x / sigma_roll).
///
/// `heading_frame`'s columns are (forward-level, left-level, up) at the
/// measured heading, so delta_h.z is rotation about up (yaw), delta_h.y about
/// left (pitch) and delta_h.x about forward (roll). An axis whose sigma is
/// <= 0 or non-finite is unconstrained (residual 0). Like the centre priors,
/// the residual carries a Huber loss of scale 3 in sigma units.
///
/// The engine's stored `orientation_deg` is a BODY attitude, not a camera
/// attitude: `R_wb` is the body-to-world rotation in the slot CRS's local ENU
/// basis (see `reference/convert_reference.hpp`). The caller forms `measured`
/// from it with the fixed nadir camera mount B =
/// `reference::body_to_camera_nadir()`: camera-to-world is `R_wb * B^T`, so
/// the world->camera measurement is `B * R_wb^T`; an antenna boresight, when
/// the effective master sensor has one, replaces B. The
/// heading frame is built from `R_wb`, not from the stored angles, so it is
/// well defined in any rotation order and at body pitch +/-90 degrees (see
/// `detail::heading_frame_from_body`). In that degenerate pitch case yaw and
/// roll about the frame are not separable, so the caller gives them the same
/// sigma.
///
/// Rotation priors never enter the gauge decision: they constrain attitude, not
/// the similarity the caller has already fixed with `fixed_pose` /
/// `scale_anchor_camera` and the centre/control-point priors.
struct BARotationPrior {
    std::size_t camera = 0;          ///< index into BAProblem::poses
    Eigen::Matrix3d measured = Eigen::Matrix3d::Identity();  ///< world->camera
    Eigen::Matrix3d heading_frame = Eigen::Matrix3d::Identity();
    Eigen::Vector3d sigma_rad = Eigen::Vector3d::Zero();  ///< (yaw, pitch, roll)
};

/// The unnormalised attitude residual of `pose` under `prior`, ordered
/// (yaw, pitch, roll) in radians: `delta_h = heading_frame^T * Log(R^T R_meas)`.
/// Reporting evaluates this; RotationPriorCost evaluates the same expression.
Eigen::Vector3d predicted_rotation_residual(const BAPose& pose,
                                            const BARotationPrior& prior);

/// The bundle-adjustment problem, in place. Intrinsics are held fixed in this
/// milestone, so `calibrations` is read-only during the solve.
///
/// Gauge. The objective is invariant under a global similarity: an arbitrary
/// rotation, translation and uniform scale applied to (poses, points) leaves
/// every reprojection error unchanged. One gauge is removed by holding a camera
/// fully constant (`fixed_pose`, i.e. 6 DoF); the 7th DoF, the global scale, is
/// removed by pinning one translation component of another camera
/// (`scale_anchor_camera` / `scale_anchor_axis`).
///
/// Which component to pin matters. Fixing camera 0 removes its 6 DoF, so the
/// remaining freedom is a similarity about camera 0's centre C0. Under a scale
/// factor s applied about C0, camera 1's translation does NOT scale as s*t1:
/// writing the world->camera-1 transform through camera 0,
///     X_cam1 = R1 R0^T X_cam0 + t_rel,   t_rel = t1 - R1 R0^T t0,
/// the transform C0 -> camera 1 is exactly `t_rel`, the baseline expressed in
/// camera 1's frame. Scaling the world about C0 multiplies t_rel by s and leaves
/// the camera-1 orientation untouched, so the component of t that actually
/// carries the scale signal is t_rel, not t1. t1 itself is dominated by the
/// depth to the world origin, which barely moves under a scale about C0 and so
/// barely constrains s — that is why `choose_scale_anchor_axis` picks
/// argmax_k |t_rel[k]|. A camera whose baseline to the fixed camera is near zero
/// (t_rel ~ 0) is a poor anchor: no component of its translation responds to s,
/// so the scale stays unconstrained.
///
/// Gauge with priors. When the caller supplies at least three centre priors
/// whose measured centres are NOT collinear, those priors pin all 7 similarity
/// degrees of freedom (3 rotation, 3 translation, 1 scale), so callers may leave
/// every pose free and set no scale anchor. Otherwise the caller must keep
/// fixing a camera plus the scale anchor, as above. `bundle_adjust` itself only
/// obeys the flags: it never auto-detects whether the priors suffice.
///
/// Gauge with control points. Three or more non-collinear non-check control
/// points whose three axes are all constrained pin the same 7 similarity
/// degrees of freedom as three non-collinear centre priors: their references
/// fix position, orientation and scale in the problem frame, so callers may
/// leave every pose free and set no scale anchor. A single scale bar fixes only
/// the scale, replacing the scale anchor; the caller still fixes one camera for
/// the other 6 DoF. As with priors, `bundle_adjust` only obeys the flags.
/// Where a camera sits in its sensor's capture sequence, for rolling-shutter
/// compensation: the neighbouring camera whose pose, together with this
/// camera's own, defines the trajectory the rows are exposed along, and the
/// signed capture-time gap to it in seconds (negative when the neighbour was
/// captured earlier). A camera with no partner (`partner < 0`) has no motion
/// information and is treated as a global shutter.
struct BACameraMotion {
    int partner = -1;
    double dt_s = 0.0;
};

struct BAProblem {
    std::vector<Calibration> calibrations;  ///< one per camera; fixed unless fit_intrinsics frees terms
    std::vector<BAPose> poses;
    std::vector<Eigen::Vector3d> points;
    std::vector<BAObservation> observations;
    std::vector<std::uint8_t> fixed_pose;  ///< per camera, 1 = constant (gauge); size == poses.size()

    /// Rolling-shutter compensation. Both vectors are empty (the default) for a
    /// plain global-shutter solve, which is then bit-identical to a solve
    /// without these fields. `rolling_shutter` is per entry of `calibrations`
    /// (size 0 or calibrations.size()); `camera_motion` is per camera (size 0 or
    /// poses.size()). An observation uses the rolling-shutter model only when its
    /// sensor has `enabled` set with a positive readout (or is asked to fit one)
    /// and its camera has a partner; the pose it is projected with is then the
    /// camera's pose interpolated to the exposure time of its pixel row (see
    /// model/camera/rolling_shutter.hpp). A camera's partner is also a free (or
    /// fixed) pose in the problem. Check-point re-triangulation and the
    /// posterior covariance of the poses use the reference (row 0) poses.
    std::vector<RollingShutter> rolling_shutter;
    std::vector<BACameraMotion> camera_motion;
    /// Per entry of `calibrations`: 1 frees that sensor's readout time in the
    /// solve (estimated from the observations; it stays >= 0). Empty => every
    /// readout is held at the value given in `rolling_shutter`.
    std::vector<std::uint8_t> fit_rolling_shutter;

    /// Camera -> index into `calibrations`. Empty => calibrations is one per
    /// camera (index = camera), the pre-existing behaviour.
    std::vector<std::size_t> camera_sensor;
    /// Per entry of `calibrations`: which of the 13 coefficients are free (order
    /// as in calibration.hpp). Empty => every calibration fully fixed
    /// (pre-existing behaviour). Otherwise size == calibrations.size().
    std::vector<std::array<bool, kCalibrationParamCount>> fit_intrinsics;

    /// GPS-like camera-centre priors. Empty => no priors (pre-existing
    /// behaviour). See BACentrePrior and the gauge note above.
    std::vector<BACentrePrior> centre_priors;

    /// Attitude priors. Empty => no rotation priors (pre-existing behaviour).
    /// See BARotationPrior. These do not affect the gauge.
    std::vector<BARotationPrior> rotation_priors;

    /// Rig (relative pose) constraints. Empty => none (pre-existing behaviour,
    /// bit-identical). They constrain only the relation between two poses, so
    /// they never affect the gauge.
    std::vector<BARigConstraint> rig_constraints;

    /// Known 3-D positions. Marker observations are ordinary BAObservations of
    /// the marker's point; no separate observation type is needed.
    std::vector<BAControlPoint> control_points;
    /// Measured distances between points (scale constraints).
    std::vector<BAScalebar> scalebars;
    /// Optional per point: 1 marks a check point, whose image observations are
    /// EXCLUDED from the solve. Empty => no check-point mask. Size must be
    /// either 0 or points.size(). This mask is combined (OR) with every
    /// BAControlPoint whose `checkpoint` is true, so the two spellings agree;
    /// an entry here must have a BAControlPoint, or bundle_adjust throws.
    std::vector<std::uint8_t> checkpoint_point;

    /// Scale gauge: if scale_anchor_camera >= 0, that camera's world->camera
    /// translation component scale_anchor_axis (0..2) is held constant
    /// (ceres::SubsetManifold on the t block). Choose the axis with
    /// `choose_scale_anchor_axis` (see above) so the anchor binds the scale.
    int scale_anchor_camera = -1;
    int scale_anchor_axis = 0;
};

struct BAOptions {
    /// Ours: Cauchy loss scale in pixels; <= 0 => plain least squares.
    /// Observations of a point that carries a control or scale-bar residual use
    /// a Huber loss at 3x this scale instead, so their influence never collapses
    /// and the rays keep pulling the poses along.
    double loss_scale_px = 1.0;
    int max_iterations = 100;    ///< ours
    int num_threads = 0;         ///< 0 => hardware concurrency
    double function_tolerance = 1e-8;

    /// Posterior covariance (Triggs et al. 2000, "Bundle Adjustment -- A Modern
    /// Synthesis", sec. 4): sigma0^2 * (J^T J)^-1 at the solution, computed for
    /// selected blocks only by Schur-complement elimination of the point
    /// columns. Off by default: a solve with every flag false does no
    /// covariance work and is bit-identical.
    bool compute_camera_covariance = false;
    bool compute_point_covariance = false;
    bool compute_calibration_covariance = false;
    /// Ours: above these counts the corresponding covariance is skipped (the
    /// report says why) rather than spending unbounded time and memory.
    std::size_t covariance_max_cameras = 2000;
    std::size_t covariance_max_points = 50000;
};

struct BAReport {
    bool usable = false;  ///< Ceres returned a usable solution
    int iterations = 0;
    /// Plain (non-robust) RMS over the non-check observations (check points are
    /// scored only after re-triangulation).
    double initial_rms_px = 0, final_rms_px = 0;
    std::size_t observations = 0;
    /// Robust objective value (the sum of 0.5 * rho(r^2) the solver minimised).
    /// Only meaningful when `cost_valid` is true.
    double robust_cost = 0;
    /// Robust objective at the starting state, same units as robust_cost, so a
    /// caller can tell a converged solve from one that barely moved.
    double initial_cost = 0;
    /// The solver's termination category as a short name ("convergence",
    /// "max_iterations", "numerical_failure", ...). Empty for an
    /// evaluation-only pass.
    std::string termination;
    /// Relative cost change of the last accepted iteration,
    /// |cost_change| / max(cost, eps). Near zero at convergence; the caller can
    /// tell a solve that stalled from one that hit the iteration cap. 0 for an
    /// evaluation-only pass.
    double final_relative_cost_change = 0;

    /// Dimension of the residual vector Ceres actually assembled. Exact: points
    /// with no observations are never added, and check observations are skipped
    /// inside their residual block, so this is the number the solver reports.
    std::size_t residual_count = 0;
    /// Tangent-space dimension of the non-constant parameter blocks as Ceres
    /// sees them, so SubsetManifold-held intrinsic components, fixed poses and
    /// constant blocks are all excluded. residual_count - free_parameter_count is
    /// the exact number of degrees of freedom the solve used.
    std::size_t free_parameter_count = 0;
    /// True when the solve produced an objective value that may be compared with
    /// another solve's (the solver's final cost is only meaningful for a usable
    /// solution).
    bool cost_valid = false;

    /// Number of constrained prior axes (sigma finite and > 0) over all priors,
    /// centre and rotation alike.
    std::size_t priors = 0;
    /// RMS of the normalised prior residuals after the solve, over every
    /// constrained axis of both centre priors ((A[k] - centre[k]) / sigma[k])
    /// and rotation priors (delta_h[axis] / sigma[axis]). 0 when there are none.
    double prior_rms_sigma = 0;

    /// Number of non-check control points, check control points, non-check
    /// scale bars and check scale bars with valid length/sigma respectively.
    /// A bar is a check bar when it is flagged `checkpoint` or either endpoint
    /// is a check point; it is scored after re-triangulation, like a check point.
    std::size_t control_points = 0, checkpoints = 0, scalebars = 0, checkbars = 0;
    /// 3-D RMS of X - reference over non-check control points, in problem
    /// units (metres when the problem frame is metric).
    double control_rms_m = 0;
    /// The same residual split per axis (x, y, z), so a weak vertical can be
    /// told from a uniform offset.
    Eigen::Vector3d control_rms_xyz = Eigen::Vector3d::Zero();
    /// 3-D RMS of the re-triangulated X - reference over check control points,
    /// finite ones only, in problem units. 0 when there are none.
    double checkpoint_rms_m = 0;
    /// The same check residual split per axis.
    Eigen::Vector3d checkpoint_rms_xyz = Eigen::Vector3d::Zero();
    /// RMS of the length error (|Xa - Xb| - length) over non-check scale bars
    /// with valid length/sigma, in problem units. 0 when there are none.
    double scalebar_rms_m = 0;
    /// RMS of the length error over check scale bars, using the re-triangulated
    /// position of any check endpoint, in problem units. 0 when there are none,
    /// or none could be re-triangulated.
    double checkbar_rms_m = 0;
    /// One residual per check control point, in input order; NaN when that
    /// point has fewer than two usable observations.
    std::vector<Eigen::Vector3d> checkpoint_residuals;

    /// Posterior covariance. `covariance_valid` is true only when every
    /// requested block was computed; otherwise `covariance_reason` says why
    /// (rank-deficient solve, cap exceeded, no free parameters, ...) and the
    /// vectors below stay empty. `sigma0_squared` is the redundancy-corrected
    /// variance factor 2 * robust_cost / (residual_count - free_parameter_count)
    /// (0 when the redundancy is not positive). Blocks are already scaled by it.
    bool covariance_valid = false;
    std::string covariance_reason;
    double sigma0_squared = 0;
    /// Per camera, order rotation angle-axis (3) then translation (3), in the
    /// chunk-local frame the problem uses.
    std::vector<Eigen::Matrix<double, 6, 6>> camera_covariance;
    /// Per point in BAProblem::points order.
    std::vector<Eigen::Matrix3d> point_covariance;
    /// Per calibration: kCalibrationParamCount square in the packed order.
    /// Rows/columns held by a SubsetManifold (or a constant block) are zero.
    std::vector<Eigen::MatrixXd> calibration_covariance;

    /// Per calibration, the readout time (seconds) in force after the solve:
    /// the fitted value for a sensor whose readout was free, the given one
    /// otherwise. Empty when the problem carried no rolling-shutter data.
    std::vector<double> rolling_shutter_readout_s;
};

/// Validates indices/sizes (ValueError from base/utils/error.hpp on any
/// mismatch), then solves in place with Ceres (SPARSE_SCHUR, LM, AutoDiff),
/// writing poses and points back.
BAReport bundle_adjust(BAProblem& problem, const BAOptions& options);

/// RMS reprojection error in pixels (no Ceres; usable anywhere). Observations
/// of check points are excluded (they are scored only after re-triangulation,
/// see BAReport). Observations whose point falls behind a Frame camera count as
/// a fixed large error (see kBehindCameraErrorPx in the .cpp).
double reprojection_rms_px(const BAProblem& problem);

/// The translation axis of `pose1` best suited as the scale anchor when `pose0`
/// is held fixed: argmax_k |t_rel[k]|, t_rel = pose1.t - pose1.R * pose0.R^T *
/// pose0.t (the baseline in camera-1 coordinates). Fixing that component pins
/// the global scale. Returns 0 if pose0 and pose1 coincide (t_rel ~ 0), which is
/// the degenerate-anchor case.
int choose_scale_anchor_axis(const BAPose& pose0, const BAPose& pose1);

}  // namespace alphashape::sfm
