#include "common/algorithm/photos/undistort_map.hpp"

#include <cmath>
#include <cstddef>

#include "base/utils/error.hpp"

namespace alphashape {
namespace {

/// True when the ray (x, y, 1) projects to a finite point inside the source.
bool projects_inside(const Calibration& calibration, double x, double y) {
    const Eigen::Vector2d p = calibration.project(Eigen::Vector3d(x, y, 1.0));
    return std::isfinite(p.x()) && std::isfinite(p.y()) && p.x() >= 0.0 &&
           p.x() <= static_cast<double>(calibration.width) && p.y() >= 0.0 &&
           p.y() <= static_cast<double>(calibration.height);
}

/// Whether all four corners of a W x H frame at focal length `f` fall inside.
bool corners_inside(const Calibration& calibration, double f) {
    const double hx = 0.5 * static_cast<double>(calibration.width) / f;
    const double hy = 0.5 * static_cast<double>(calibration.height) / f;
    return projects_inside(calibration, -hx, -hy) && projects_inside(calibration, hx, -hy) &&
           projects_inside(calibration, -hx, hy) && projects_inside(calibration, hx, hy);
}

}  // namespace

UndistortMap undistort_map(const Calibration& calibration, int width, int height) {
    if (calibration.width <= 0 || calibration.height <= 0) {
        throw ValueError("undistort_map: the calibration has no image size");
    }
    if (!(calibration.f > 0.0) || !std::isfinite(calibration.f)) {
        throw ValueError("undistort_map: the calibration's focal length must be positive");
    }
    if (width == 0) width = calibration.width;
    if (height == 0) height = calibration.height;
    if (width <= 0 || height <= 0) {
        throw ValueError("undistort_map: the destination size must be positive");
    }

    // Smallest focal length (in source pixels) whose corners all land inside.
    double lo = calibration.f / 20.0;
    double hi = calibration.f * 20.0;
    double f_new = lo;
    if (!corners_inside(calibration, lo)) {
        if (!corners_inside(calibration, hi)) {
            throw ValueError(
                "undistort_map: no focal length keeps the image corners inside the source");
        }
        for (int i = 0; i < 60; ++i) {
            const double mid = 0.5 * (lo + hi);
            if (corners_inside(calibration, mid)) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        f_new = hi;
    }

    const double sx = static_cast<double>(width) / static_cast<double>(calibration.width);
    const double sy = static_cast<double>(height) / static_cast<double>(calibration.height);
    const double half_w = 0.5 * static_cast<double>(calibration.width);
    const double half_h = 0.5 * static_cast<double>(calibration.height);

    UndistortMap result;
    result.width = width;
    result.height = height;
    result.calibration = Calibration::initial(CameraType::Frame, width, height, f_new * sx);
    result.source.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
    for (int row = 0; row < height; ++row) {
        const double y = ((static_cast<double>(row) + 0.5) / sy - half_h) / f_new;
        for (int col = 0; col < width; ++col) {
            const double x = ((static_cast<double>(col) + 0.5) / sx - half_w) / f_new;
            const Eigen::Vector2d p = calibration.project(Eigen::Vector3d(x, y, 1.0));
            result.source[static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                          static_cast<std::size_t>(col)] =
                Eigen::Vector2f(static_cast<float>(p.x()), static_cast<float>(p.y()));
        }
    }
    return result;
}

}  // namespace alphashape
