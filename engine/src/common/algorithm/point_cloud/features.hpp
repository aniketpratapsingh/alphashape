#pragma once

// Multi-scale geometric point features (WP-15.14, PC-10).
//
// Per point and per scale r the neighbourhood covariance has eigenvalues
// l1 >= l2 >= l3 >= 0 and the unit eigenvector n of l3 (the local normal):
//
//     normal_z   = |n.z|
//     linearity  = (l1 - l2) / l1
//     planarity  = (l2 - l3) / l1
//     sphericity = l3 / l1
//
// Six scales {1, 2, 4, 8, 16, 32} x r0 give 24 floats per point, laid out scale by
// scale: [normal_z, linearity, planarity, sphericity] for scale 0, then scale 1, ...
// The family follows Hackel, Wegner and Schindler (2016), "Fast Semantic
// Segmentation of 3D Point Clouds with Strongly Varying Density": eigenvalue ratios
// at several radii, no learned descriptor.
//
// A large radius would gather thousands of points, so each scale works on a
// voxel-thinned copy of the cloud (one weighted centroid per voxel, the voxel edge
// chosen so a surface neighbourhood holds about `neighbours` representatives). That
// keeps the cost per point bounded at every scale, and it is exactly invariant under
// scaling the cloud together with the radii.

#include <cstddef>
#include <vector>

#include <Eigen/Core>

#include "model/mesh/point_cloud.hpp"

namespace alphashape::point_classification {

constexpr int kFeatureScales = 6;
constexpr int kFeaturesPerScale = 4;
constexpr int kFeatureCount = kFeatureScales * kFeaturesPerScale;

struct FeatureOptions {
    /// Exactly kFeatureScales radii, or empty for {1,2,4,8,16,32} x r0 with
    /// r0 = 3 x the median nearest-neighbour spacing.
    std::vector<double> radii;
    /// Representatives expected in a surface neighbourhood (sets the thinning voxel).
    int neighbours = 12;
};

struct PointFeatures {
    std::size_t point_count = 0;
    /// point_count * kFeatureCount values, row-major.
    std::vector<float> values;
};

/// Eigen-analysis of one neighbourhood.
struct NeighbourhoodShape {
    bool valid = false;        ///< false when there were fewer than 3 points or no spread
    double l1 = 0.0;           ///< eigenvalues, l1 >= l2 >= l3
    double l2 = 0.0;
    double l3 = 0.0;
    double normal_z = 0.0;
    double linearity = 0.0;
    double planarity = 0.0;
    double sphericity = 0.0;
};

/// Covariance eigenvalues and the derived ratios of weighted points (`weights` may be
/// empty for unit weights).
NeighbourhoodShape neighbourhood_shape(const std::vector<Eigen::Vector3d>& points,
                                       const std::vector<double>& weights);

/// Median distance to the nearest other point (sampled for large clouds). Always > 0.
double median_spacing(const std::vector<Eigen::Vector3d>& points);

/// The default radii for a cloud: r0 = 3 x median_spacing, doubling for six scales.
std::vector<double> default_radii(const std::vector<Eigen::Vector3d>& points);

/// The 24 features of every point. Throws ValueError for a bad radii list.
PointFeatures compute_features(const PointCloud& cloud, const FeatureOptions& options);

}  // namespace alphashape::point_classification
