#pragma once

/// @file refine_view.hpp
/// @brief The per-photograph data mesh refinement samples: a greyscale image
/// (possibly reduced in size) with the camera that took it.
///
/// Refinement only compares local brightness patterns between views, so one
/// luminance plane is enough. Large photographs are box-averaged down to at
/// most `max_side` pixels on the long side, which keeps a dozen views of a
/// 20 MP survey inside a sensible memory budget; the calibration is scaled by
/// the same factor so projections stay consistent.

#include <cstdint>

#include <Eigen/Core>

#include "image/image.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape {

struct RefineView {
    /// Camera id this view came from (-1 for a synthetic view).
    std::int32_t camera_id = -1;
    /// Luminance in [0, 1], at the working (possibly reduced) resolution.
    FloatImage gray;
    /// Calibration at the working resolution: width/height match `gray`.
    Calibration calibration;
    /// World-to-camera rotation and translation.
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    /// Camera centre in world coordinates (-R^T t).
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
};

/// Build a view from a full-resolution photograph. `calibration` must describe
/// `image` (same width and height). A photograph whose long side exceeds
/// `max_side` is box-averaged down by the smallest integer factor that fits.
/// Throws ValueError for an empty image, a size mismatch or `max_side` < 16.
RefineView make_refine_view(const Image& image, const Calibration& calibration,
                            const Eigen::Matrix3d& R, const Eigen::Vector3d& t, int max_side,
                            std::int32_t camera_id = -1);

}  // namespace alphashape
