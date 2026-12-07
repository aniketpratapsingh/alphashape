#pragma once

// Ground filtering of an unorganised point set: which points lie on the bare earth.
//
// Two interchangeable filters share one options struct and one calling convention.
// Both work on plain position arrays so they carry no document state:
//   * axelsson_ground: adaptive TIN densification (Axelsson 2000, "DEM generation
//     from laser scanner data using adaptive TIN models", IAPRS XXXIII-B4);
//   * csf_ground: cloth simulation on the inverted cloud (Zhang et al. 2016, "An
//     Easy-to-Use Airborne LiDAR Data Filtering Method Based on Cloth Simulation",
//     Remote Sensing 8(6):501).
//
// `candidate[i] != 0` marks points the filter may label ground; `fixed[i] != 0`
// marks points already known to be ground (they are always in the result and shape
// the surface but are not re-tested). Either vector may be empty: an empty
// `candidate` means every non-fixed point, an empty `fixed` means none. The result
// has one byte per point, 1 = ground.

#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "common/tasks/task.hpp"

namespace alphashape::ground {

struct Options {
    /// Largest angle (degrees) between the TIN facet and the line from a facet
    /// vertex to an accepted point.
    double max_angle = 10.0;
    /// Largest vertical distance (chunk units) of an accepted point from the surface.
    double max_distance = 1.0;
    /// Steepest facet slope (degrees) the Axelsson filter densifies.
    double max_terrain_slope = 10.0;
    /// Edge of the seed cells (Axelsson) / ten times the cloth spacing (CSF).
    double cell_size = 50.0;
    /// Radius (chunk units) used to discard isolated points below the ground; 0 = off.
    double erosion_radius = 0.0;
    /// CSF cloth rigidness, 1 (soft) .. 3 (hard).
    int rigidness = 3;
    /// Hard stop on the Axelsson densification passes.
    int max_passes = 30;
};

/// Throws ValueError for non-positive distances, cell size or angles outside (0, 90).
void validate(const Options& options);

/// Removes from `candidate` the points that lie more than the Axelsson tolerance
/// below the median of the neighbouring cell minima (cells of edge
/// `options.erosion_radius`). No-op when the radius is 0. Returns how many points
/// were dropped.
std::size_t drop_points_below_ground(const std::vector<Eigen::Vector3d>& points,
                                     std::vector<std::uint8_t>& candidate, const Options& options);

std::vector<std::uint8_t> axelsson_ground(const std::vector<Eigen::Vector3d>& points,
                                          const std::vector<std::uint8_t>& candidate,
                                          const std::vector<std::uint8_t>& fixed,
                                          const Options& options, const Progress& progress);

std::vector<std::uint8_t> csf_ground(const std::vector<Eigen::Vector3d>& points,
                                     const std::vector<std::uint8_t>& candidate,
                                     const std::vector<std::uint8_t>& fixed,
                                     const Options& options, const Progress& progress);

}  // namespace alphashape::ground
