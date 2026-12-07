#pragma once

/// @file cloud_ops.hpp
/// @brief Point selection primitives for a point cloud.
///
/// A selection is one byte per point (`PointCloud::selected`): nonzero = selected.
/// An empty `selected` vector means nothing is selected. The tests below return a
/// "hits" vector of exactly one byte per point (1 = the point passes) and leave the
/// cloud alone; `combine_selection` folds hits into the stored selection.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "model/mesh/point_cloud.hpp"

namespace alphashape::cloud {

/// How a new set of hits joins the selection already stored on the cloud.
enum class SelectCombine {
    Replace,    ///< the hits become the selection
    Add,        ///< selected or hit
    Subtract,   ///< selected and not hit
    Intersect,  ///< selected and hit
};

/// Parses "replace" / "add" / "subtract" / "intersect" (case-insensitive). Throws
/// ValueError for anything else.
SelectCombine parse_select_combine(const std::string& text);

/// The generic selection primitive: hits[i] = 1 exactly when `test(i)` is true.
std::vector<std::uint8_t> select_points(const PointCloud& cloud,
                                        const std::function<bool(std::size_t)>& test);

/// Points whose chunk-frame Z lies in the closed range [low, high]. Throws ValueError
/// when low > high or either bound is NaN.
std::vector<std::uint8_t> select_by_height(const PointCloud& cloud, double low, double high);

/// Points whose colour is within `tolerance` (0..255) of (r, g, b) on every channel.
/// Throws ValueError for a cloud with no colours or a tolerance outside 0..255.
std::vector<std::uint8_t> select_by_colour(const PointCloud& cloud, std::uint8_t r,
                                           std::uint8_t g, std::uint8_t b, int tolerance);

/// A horizontal polygon with an optional chunk-frame altitude range.
struct PolygonRegion {
    /// Ring vertices (x, y) in the chunk frame; the closing edge is implicit.
    std::vector<Eigen::Vector2d> ring;
    double z_min = -std::numeric_limits<double>::infinity();
    double z_max = std::numeric_limits<double>::infinity();
};

/// Points inside (or, with `inside` false, outside) the union of `regions`. A point
/// is inside a region when its (x, y) passes an even-odd test against the ring and
/// its Z lies in [z_min, z_max]. A ring needs at least three vertices (ValueError).
std::vector<std::uint8_t> select_in_polygons(const PointCloud& cloud,
                                             const std::vector<PolygonRegion>& regions,
                                             bool inside);

/// Points inside (or outside) an oriented box: centre + rotation * offset with
/// |offset_i| <= size_i / 2 (the chunk region's convention).
std::vector<std::uint8_t> select_in_box(const PointCloud& cloud, const Eigen::Vector3d& centre,
                                        const Eigen::Vector3d& size,
                                        const Eigen::Matrix3d& rotation, bool inside);

/// Folds `hits` (one byte per point) into `cloud.selected` per `mode`. Throws
/// ValueError for a hits vector of the wrong length. Returns the new selection
/// (never touches the cloud).
std::vector<std::uint8_t> combine_selection(const PointCloud& cloud,
                                            const std::vector<std::uint8_t>& hits,
                                            SelectCombine mode);

/// The selection with every flag flipped; an empty selection inverts to everything.
std::vector<std::uint8_t> invert_selection(const PointCloud& cloud);

/// Number of selected points.
std::size_t count_selected(const PointCloud& cloud);

/// Ascending indices of the points whose selection state equals `selected`.
std::vector<std::size_t> indices_by_selection(const PointCloud& cloud, bool selected);

}  // namespace alphashape::cloud
