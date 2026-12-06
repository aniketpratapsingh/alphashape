#include "model/camera/rolling_shutter.hpp"

#include <algorithm>

#include <Eigen/Geometry>

namespace alphashape {

double RollingShutter::effective_readout_s(int height) const {
    if (readout_time_s > 0.0) {
        return readout_time_s;
    }
    return line_delay_s > 0.0 ? line_delay_s * static_cast<double>(height) : 0.0;
}

double RollingShutter::row_fraction(double v, int height) const {
    if (height <= 0) {
        return 0.0;
    }
    const double h = static_cast<double>(height);
    const double fraction = std::clamp(v, 0.0, h) / h;
    return direction < 0 ? 1.0 - fraction : fraction;
}

double RollingShutter::exposure_offset_s(double v, int height) const {
    return row_fraction(v, height) * effective_readout_s(height);
}

bool RollingShutter::operator==(const RollingShutter& other) const {
    return enabled == other.enabled && readout_time_s == other.readout_time_s &&
           line_delay_s == other.line_delay_s && direction == other.direction;
}

void interpolate_pose(const Eigen::Matrix3d& Ra, const Eigen::Vector3d& ta,
                      const Eigen::Matrix3d& Rb, const Eigen::Vector3d& tb, double alpha,
                      Eigen::Matrix3d* R, Eigen::Vector3d* t) {
    if (alpha == 0.0) {
        *R = Ra;
        *t = ta;
        return;
    }
    const Eigen::AngleAxisd relative(Rb * Ra.transpose());
    const Eigen::AngleAxisd step(alpha * relative.angle(), relative.axis());
    *R = step.toRotationMatrix() * Ra;
    *t = ta + alpha * (tb - ta);
}

}  // namespace alphashape
