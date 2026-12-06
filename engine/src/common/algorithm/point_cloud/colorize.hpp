#pragma once

/// @file colorize.hpp
/// @brief Point colouring from photographs or from an orthomosaic.
///
/// Photographs. Every view is processed in turn: the cloud itself is splatted
/// into a coarse depth buffer (a cell per `downscale` x `downscale` pixels, each
/// holding the nearest point distance, then widened by a 3 x 3 minimum so the gaps
/// between sparse points close), and a point is "seen" by the view when it lies
/// inside the image and no clearly nearer point shares its cell. A seen point scores
///
///     score = max(cos(angle between its normal and the ray to the camera), 0)
///             x border taper
///
/// (the cosine is 1 when the cloud has no normals; the taper falls linearly to 0 over
/// a band at the image border). Each point keeps its best `max_views` scores with the
/// bilinearly sampled colours, and the result is the score-weighted mean. Views are
/// loaded one at a time through a callback, so memory does not grow with the camera
/// count. The result is deterministic: every point is independent and the views are
/// visited in the order given.
///
/// Orthomosaic. A point takes the colour at its plane coordinates (x, y) from the
/// raster, bilinear and alpha-aware; the raster's grid must be in the same frame as
/// the cloud.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include <Eigen/Core>

#include "image/image.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/point_cloud.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape::cloud {

/// One camera as the colourer sees it: full-resolution calibration and the
/// world-to-camera pose.
struct ColorView {
    std::int32_t camera_id = -1;
    Calibration calibration;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
};

struct ColorizeOptions {
    /// Depth-buffer cell side in image pixels; at least 1.
    int downscale = 4;
    /// A point is hidden when a point nearer than depth * (1 - tolerance) shares its cell.
    double occlusion_tolerance = 0.05;
    /// Views blended per point (1..8).
    int max_views = 3;
    /// Border band, as a fraction of the shorter image side, over which a view's score ramps up.
    double border_fraction = 0.05;
    /// Points whose normal faces away from the camera by more than this cosine floor are skipped.
    double min_cosine = 0.05;
    /// Called with the completed fraction in [0, 1], non-decreasing.
    std::function<void(double)> on_progress;
    /// Optional: exclusion flags of view `index` at its calibration size (width * height
    /// bytes, nonzero = masked; empty = nothing masked). A masked pixel never supplies a
    /// colour, though the point still hides what lies behind it.
    std::function<std::vector<std::uint8_t>(std::size_t index)> excluded;
    /// Polled between views; true aborts with an Error.
    std::function<bool()> cancelled;
};

struct ColorizeResult {
    /// 3 bytes per point; zero where the point is not covered.
    std::vector<std::uint8_t> colours;
    /// One flag per point: nonzero when at least one source supplied a colour.
    std::vector<std::uint8_t> covered;
};

/// Supplies the decoded photograph of view `index`.
using ViewImageProvider = std::function<Image(std::size_t index)>;

/// Colours `cloud` from photographs. Throws ValueError for an invalid option.
ColorizeResult colorize_from_views(const PointCloud& cloud, const std::vector<ColorView>& views,
                                   const ViewImageProvider& images,
                                   const ColorizeOptions& options);

/// Colours `cloud` from a 1, 3 or 4 channel (grey, RGB, RGBA) raster by the point's
/// plane coordinates. Points outside the raster or on alpha 0 cells are uncovered.
ColorizeResult colorize_from_raster(const PointCloud& cloud, const GeoRaster<std::uint8_t>& raster,
                                    const ColorizeOptions& options);

}  // namespace alphashape::cloud
