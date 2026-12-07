#pragma once

// Summary statistics of a point cloud and ray picking against it.

#include <array>
#include <cstddef>
#include <optional>

#include <Eigen/Core>

#include "model/cloud/point_attributes.hpp"
#include "model/mesh/point_cloud.hpp"

namespace alphashape::cloud {

struct Statistics {
    std::size_t count = 0;
    /// Axis-aligned bounds and mean position; all zero for an empty cloud.
    Eigen::Vector3d min = Eigen::Vector3d::Zero();
    Eigen::Vector3d max = Eigen::Vector3d::Zero();
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    /// Points per class value 0..17; stays zero when the cloud carries no classes.
    /// A class byte above 17 is not counted.
    std::array<std::size_t, kPointClassCount> per_class{};
    /// Mean of the per-point confidence; 0 when the cloud carries none.
    float mean_confidence = 0.0F;
};

/// Statistics over every point. Throws ValueError when an attribute vector has a
/// size other than empty or one entry per point.
Statistics compute_statistics(const PointCloud& cloud);

/// The point nearest the ray origin among those whose distance to the ray (in
/// front of the origin) is at most `radius`. `direction` need not be unit length.
/// Returns the point index, or nullopt when nothing is within reach or the
/// direction is zero. Ties on distance along the ray go to the lower index.
std::optional<std::size_t> pick_point(const PointCloud& cloud, const Eigen::Vector3d& origin,
                                      const Eigen::Vector3d& direction, double radius);

}  // namespace alphashape::cloud
