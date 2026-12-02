#pragma once

/// @file undistort_map.hpp
/// @brief The backward map that turns a photo into its undistorted copy
/// (WP-15.12, PH-14).
///
/// ## Convention
///
/// The undistorted image is an ideal pinhole picture: the principal point is
/// the exact image centre, there is no skew or affinity and no lens
/// distortion, and the focal length is a new value f'. For a destination pixel
/// (col, row) of a `width` x `height` raster, whose centre is
///
///     u_d = col + 0.5,   v_d = row + 0.5          (top-left pixel centre (0.5, 0.5))
///
/// the viewing ray is
///
///     X = (u_d / sx - W/2) / f',  Y = (v_d / sy - H/2) / f',  Z = 1
///
/// where W x H is the source calibration's size and sx = width / W,
/// sy = height / H are the output-to-source scale factors. The source
/// coordinate stored for that pixel is the ray pushed through the real camera
/// model, `Calibration::project((X, Y, 1))`, in the same convention (and in
/// source pixel units, so a resampler on a source raster of another size scales
/// it). The map is therefore a pure backward map: bilinear sampling of the
/// source at `source[row * width + col]` produces the undistorted picture.
/// Points that project outside [0, W] x [0, H] (or whose projection is not
/// finite) are reported as is; the caller treats them as holes.
///
/// ## Choosing f'
///
/// f' trades field of view against border: a small f' sees a wide angle and
/// its border falls outside the source, a large f' crops. We take the smallest
/// f' for which the whole border of the destination frame projects inside the
/// source rectangle. The border is tested at the four corners and at a point
/// every N pixels along each edge, N = max(1, min(W, H) / 64), because
/// pincushion distortion or a decentred principal point can push the middle of
/// an edge outside while all four corners stay inside. f' is found by
/// bisection on [f / 20, 20 f] (60 halvings; the predicate "border inside" is
/// monotone in f' for the usual barrel and pincushion lenses). If the bracket's
/// lower end already satisfies it, f / 20 is used. The result has no invalid
/// sliver along the edges (to the sampling step N) and keeps as much of the
/// field of view as that allows. This is this project's own derivation, not a
/// port of any other
/// tool's undistortion routine.
///
/// The returned Calibration describes the undistorted raster: Frame type, size
/// `width` x `height`, focal length f' * sx, principal point at the centre, and
/// every distortion coefficient zero. Reprojecting through it a ray taken from
/// the original camera lands on the destination pixel the map assigns to that
/// ray.

#include <vector>

#include <Eigen/Core>

#include "model/camera/calibration.hpp"

namespace alphashape {

struct UndistortMap {
    int width = 0;
    int height = 0;
    /// width * height source coordinates, row-major, in the source
    /// calibration's pixel units.
    std::vector<Eigen::Vector2f> source;
    /// The calibration of the undistorted raster.
    Calibration calibration;
};

/// Build the backward map for `calibration` at a destination size of
/// `width` x `height` (0 for either means the calibration's own size). Throws
/// ValueError for a calibration with a non-positive size or focal length, a
/// non-positive destination size, or a lens for which no f' keeps all four
/// border inside the source.
UndistortMap undistort_map(const Calibration& calibration, int width = 0, int height = 0);

}  // namespace alphashape
