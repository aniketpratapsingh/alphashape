#pragma once

// Rolling-shutter exposure model.
//
// A rolling-shutter sensor exposes its rows one after another, so each row sees
// the camera at a slightly different moment. With frame start time t0 and a
// full-frame readout of R seconds, pixel row v (0 at the top edge, H at the
// bottom edge) is exposed at
//
//     t(v) = t0 + (v / H) * R            direction = +1  (top to bottom)
//     t(v) = t0 + ((H - v) / H) * R      direction = -1  (bottom to top)
//
// The camera pose at that moment is interpolated along the trajectory between
// two key poses (the frame's own pose, taken at t0, and its neighbour in the
// sequence): orientation linearly in the Lie algebra (a rotation about the
// relative rotation's axis by a fraction of its angle) and translation
// linearly. A fraction outside [0, 1] extrapolates, so the same code covers a
// neighbour that precedes the frame.
//
// A sensor with `enabled == false` (the default) is a global shutter and
// nothing here applies.

#include <Eigen/Core>

namespace alphashape {

struct RollingShutter {
    bool enabled = false;
    double readout_time_s = 0.0;  ///< full-frame readout duration, seconds
    double line_delay_s = 0.0;    ///< per-row delay; used when readout_time_s is 0
    int direction = 1;            ///< +1 top-to-bottom, -1 bottom-to-top

    /// The readout duration in effect for an image `height` rows tall:
    /// readout_time_s when set, otherwise line_delay_s * height.
    double effective_readout_s(int height) const;

    /// Position of row `v` in the readout, in [0, 1] (0 = first row exposed,
    /// 1 = last), honouring `direction`. `v` is clamped to [0, height].
    double row_fraction(double v, int height) const;

    /// Seconds after the frame start at which row `v` is exposed.
    double exposure_offset_s(double v, int height) const;

    bool operator==(const RollingShutter& other) const;
};

/// Pose (world -> camera, X_cam = R X + t) a fraction `alpha` of the way from
/// the pose (Ra, ta) to the pose (Rb, tb): R = exp(alpha * log(Rb Ra^T)) Ra,
/// t = ta + alpha (tb - ta). alpha == 0 returns (Ra, ta) exactly.
void interpolate_pose(const Eigen::Matrix3d& Ra, const Eigen::Vector3d& ta,
                      const Eigen::Matrix3d& Rb, const Eigen::Vector3d& tb, double alpha,
                      Eigen::Matrix3d* R, Eigen::Vector3d* t);

}  // namespace alphashape
