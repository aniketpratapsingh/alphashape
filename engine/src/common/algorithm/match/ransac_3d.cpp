#include "common/algorithm/match/ransac_3d.hpp"

#include <cmath>
#include <exception>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "common/algorithm/feature/detect_features_task.hpp"  // keypoint_to_pixel

namespace alphashape::match {
namespace {

/// Below this sine of the angle between the two rays the intersection is
/// ill-conditioned and the match cannot be judged (ours, ~1e-4 rad).
constexpr double kMinRaySine = 1e-4;

/// Mid-point of the two rays o1 + s*d1 and o2 + u*d2 (d unit vectors). False when
/// the rays are near parallel or the closest points lie behind a camera.
bool midpoint(const Eigen::Vector3d& o1, const Eigen::Vector3d& d1, const Eigen::Vector3d& o2,
              const Eigen::Vector3d& d2, Eigen::Vector3d& point) {
    const Eigen::Vector3d n = d1.cross(d2);
    const double n2 = n.squaredNorm();
    if (!(n2 > kMinRaySine * kMinRaySine)) {
        return false;
    }
    const Eigen::Vector3d w = o2 - o1;
    const double s = w.cross(d2).dot(n) / n2;
    const double u = w.cross(d1).dot(n) / n2;
    if (!(s > 0.0) || !(u > 0.0)) {
        return false;
    }
    point = 0.5 * ((o1 + s * d1) + (o2 + u * d2));
    return true;
}

/// True when `point` reprojects into the view within `limit_px` of `pixel`.
bool reprojects(const PairView& view, const Eigen::Vector3d& point, const Eigen::Vector3d& bearing,
                const Eigen::Vector2d& pixel, double limit_px) {
    const Eigen::Matrix3d rotation = view.pose.block<3, 3>(0, 0);
    const Eigen::Vector3d translation = view.pose.block<3, 1>(0, 3);
    const Eigen::Vector3d p_cam = rotation * point + translation;
    if (!(p_cam.dot(bearing) > 0.0)) {
        return false;
    }
    try {
        const Eigen::Vector2d projected = view.calibration->project(p_cam);
        return (projected - pixel).norm() <= limit_px;
    } catch (const std::exception&) {
        return false;  // not representable by the lens model
    }
}

Eigen::Vector3d camera_origin(const PairView& view) {
    const Eigen::Matrix3d rotation = view.pose.block<3, 3>(0, 0);
    const Eigen::Vector3d translation = view.pose.block<3, 1>(0, 3);
    return -(rotation.transpose() * translation);
}

}  // namespace

Ransac3dResult verify_pair_3d(const std::vector<KeypointMatch>& matches, const PairView& view_a,
                              const PairView& view_b, const Ransac3dOptions& options) {
    Ransac3dResult result;
    result.consistent.assign(matches.size(), 0);

    const Eigen::Matrix3d rot_a = view_a.pose.block<3, 3>(0, 0);
    const Eigen::Matrix3d rot_b = view_b.pose.block<3, 3>(0, 0);
    const Eigen::Vector3d origin_a = camera_origin(view_a);
    const Eigen::Vector3d origin_b = camera_origin(view_b);

    for (std::size_t k = 0; k < matches.size(); ++k) {
        const Eigen::Vector2d pixel_a =
            keypoint_to_pixel(view_a.keypoints->keypoints[matches[k].index_a]);
        const Eigen::Vector2d pixel_b =
            keypoint_to_pixel(view_b.keypoints->keypoints[matches[k].index_b]);
        const Eigen::Vector3d bearing_a = view_a.calibration->unproject(pixel_a);
        const Eigen::Vector3d bearing_b = view_b.calibration->unproject(pixel_b);

        Eigen::Vector3d point = Eigen::Vector3d::Zero();
        const Eigen::Vector3d dir_a = (rot_a.transpose() * bearing_a).normalized();
        const Eigen::Vector3d dir_b = (rot_b.transpose() * bearing_b).normalized();
        if (!midpoint(origin_a, dir_a, origin_b, dir_b, point)) {
            continue;
        }
        if (reprojects(view_a, point, bearing_a, pixel_a, options.reprojection_px) &&
            reprojects(view_b, point, bearing_b, pixel_b, options.reprojection_px)) {
            result.consistent[k] = 1;
            ++result.inliers;
        }
    }
    result.support = matches.empty() ? 0.0
                                     : static_cast<double>(result.inliers) /
                                           static_cast<double>(matches.size());
    result.keep = result.inliers >= options.min_inliers && result.support >= options.min_support;
    return result;
}

}  // namespace alphashape::match
