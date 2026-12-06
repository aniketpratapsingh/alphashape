#pragma once

// initial_poses.hpp -- starting poses for alignment from camera references.
//
// A drone block usually carries a GNSS position (and sometimes an attitude) per
// photo. Those are good enough to start incremental SfM from, even though they
// are never trusted as the answer: the bundle adjustment that follows refines
// every pose against the image observations.
//
//   * Centre. The reference position (lon, lat, ellipsoidal height) taken into
//     the chunk's local frame. A chunk that is already georeferenced keeps its
//     frame (local = ENU at the stored transform's origin); a fresh chunk gets a
//     metric ENU frame at the mean of the reference positions, which is exactly
//     the frame georeference_chunk() would build, so the later georeferencing
//     step is a near-identity refit.
//   * Rotation. The measured attitude when the camera carries one (the same
//     construction OptimizeCameras and AlignFromReference use); otherwise a
//     nadir guess with the image's up direction toward north (camera x east,
//     y south, z down). A nadir guess is wrong for any block that is not shot
//     straight down (oblique or ground-level views), and starting the solver
//     from it does not converge; the alignment task therefore only starts from
//     poses whose rotation was measured, and otherwise derives rotations from
//     the relative geometry of an ordinary solve (see AlignCameras).

#include <cstddef>
#include <optional>
#include <vector>

#include <Eigen/Core>

#include "common/algorithm/sfm/absolute_pose.hpp"
#include "common/core/chunk.hpp"

namespace alphashape::sfm {

struct ReferenceSeeds {
    /// Parallel to chunk.cameras(): the seeded pose, or nullopt for a camera
    /// with no usable reference (or one the caller did not ask for).
    std::vector<std::optional<AbsolutePose>> poses;
    /// Parallel to chunk.cameras(): the reference centre in the seed frame.
    std::vector<std::optional<Eigen::Vector3d>> centres;
    /// Cameras that received a pose, and how many of those used a measured
    /// attitude rather than the nadir guess.
    std::size_t seeded = 0;
    std::size_t with_orientation = 0;
    /// Parallel to chunk.cameras(): 1 where the rotation came from a measured
    /// attitude, 0 where it is the nadir guess (or the camera got no pose).
    std::vector<char> from_attitude;
    /// Local -> ECEF of the seed frame (the chunk's own transform when it is
    /// already georeferenced).
    Eigen::Matrix4d local_to_ecef = Eigen::Matrix4d::Identity();
    /// True when the seed frame is the chunk's existing georeferenced frame;
    /// false when a fresh ENU frame was built (the chunk must be georeferenced
    /// after alignment to adopt it).
    bool existing_frame = false;
};

/// Seed a pose for every camera in `wanted` (indices into chunk.cameras()) that
/// has an enabled reference with a finite lon/lat/height. Cameras outside
/// `wanted` get nullopt. Throws ValueError when the camera CRS cannot be
/// converted to geographic coordinates.
ReferenceSeeds seed_poses_from_references(const Chunk& chunk,
                                          const std::vector<std::size_t>& wanted);

}  // namespace alphashape::sfm
