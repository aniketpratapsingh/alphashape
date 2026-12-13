#pragma once

// Stereo view selection: for each aligned camera, choose the neighbours that
// make useful depth-map references. A neighbour is useful when it shares enough
// tie points with the reference and its baseline subtends a triangulation angle
// inside the configured window — too small gives no depth precision, too large
// gives poor overlap and matching.

#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "common/core/chunk.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::stereo {

/// Whether neighbour candidates are first narrowed by camera position.
///   Off  - every pair of cameras that shares tracks is scored (the original path).
///   On   - each reference camera scores only its `candidate_pool` spatially closest
///          cameras (see ViewSelectionOptions::candidate_pool).
///   Auto - On when the aligned camera count exceeds `prefilter_min_cameras`, Off
///          otherwise, so small projects keep the original path unchanged.
enum class SpatialPrefilter { Auto, Off, On };

struct ViewSelectionOptions {
    int max_neighbors = 8;
    int min_common_points = 10;
    double min_angle_deg = 2.0;    // triangulation-angle window for a useful neighbour
    double max_angle_deg = 45.0;

    /// Spatial candidate narrowing (see SpatialPrefilter). The original path scores
    /// every pair that shares a track, which grows with the square of the number of
    /// cameras observing each track; the narrowed path grows with the camera count.
    SpatialPrefilter spatial_prefilter = SpatialPrefilter::Auto;
    /// Stage-1 candidates kept per reference camera when the prefilter is on.
    int candidate_pool = 30;
    /// Auto switches the prefilter on above this many aligned cameras.
    int prefilter_min_cameras = 200;
};

/// True when select_views(chunk, options) would take the narrowed path: the mode is
/// On, or it is Auto and the chunk has more than `prefilter_min_cameras` aligned
/// cameras.
bool spatial_prefilter_active(const Chunk& chunk, const ViewSelectionOptions& options);

struct ViewNeighbourhood {
    std::int32_t camera_id = -1;
    std::vector<std::int32_t> neighbours;  // camera ids, best first
    std::vector<double> scores;            // parallel to neighbours
    double depth_min = 0.0;                // range along the bearing, chunk-local units
    double depth_max = 0.0;
};

/// One entry per aligned (enabled) camera that has >= 1 neighbour, in camera order.
std::vector<ViewNeighbourhood> select_views(const Chunk& chunk, const ViewSelectionOptions& options);

/// A camera's geometry as the tile test needs it: image-resolution calibration and
/// world->camera pose (the same convention as PMView).
struct TileViewGeometry {
    Calibration calibration;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
};

/// Which of `neighbours` can see part of the reference tile [x0, x1) x [y0, y1)
/// (pixels of the reference image), as indices into `neighbours` in ascending order.
///
/// The tile's frustum is bounded by sampling a 3 x 3 grid of its pixels at the near
/// and far ends of [depth_min, depth_max] along each pixel's bearing; those points are
/// projected into each neighbour and the neighbour is kept when the bounding box of the
/// projections, padded by 2 % of the image size, meets its image. A neighbour for which
/// any sample falls behind the camera or cannot be projected is kept (the bound is
/// unknown, so it is not dropped). When fewer than `min_keep` neighbours (or all of
/// them, if there are fewer) would remain, every neighbour is returned: the tile falls
/// back to the camera-level set.
std::vector<std::size_t> neighbours_overlapping_tile(const TileViewGeometry& reference,
                                                     int x0, int y0, int x1, int y1,
                                                     double depth_min, double depth_max,
                                                     const std::vector<TileViewGeometry>& neighbours,
                                                     std::size_t min_keep);

}  // namespace alphashape::stereo
