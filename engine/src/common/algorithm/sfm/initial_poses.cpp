// initial_poses.cpp -- reference-driven starting poses (see initial_poses.hpp).

#include "common/algorithm/sfm/initial_poses.hpp"

#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/LU>

#include "base/utils/error.hpp"
#include "common/algorithm/reference/convert_reference.hpp"
#include "common/algorithm/reference/reference_orientation.hpp"
#include "model/geo/geodesy.hpp"

namespace alphashape::sfm {
namespace {

bool is_finite(const Eigen::Vector3d& v) {
    return std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z());
}

/// Camera-to-ENU rotation of a nadir camera whose image-up points north: camera
/// x = east, y = south, z (viewing direction) = down. Symmetric and an
/// involution, so it is also its own inverse.
Eigen::Matrix3d nadir_camera_to_enu() {
    Eigen::Matrix3d m = Eigen::Matrix3d::Zero();
    m(0, 0) = 1.0;
    m(1, 1) = -1.0;
    m(2, 2) = -1.0;
    return m;
}

}  // namespace

ReferenceSeeds seed_poses_from_references(const Chunk& chunk,
                                          const std::vector<std::size_t>& wanted) {
    const std::size_t count = chunk.cameras().size();
    ReferenceSeeds seeds;
    seeds.poses.assign(count, std::nullopt);
    seeds.centres.assign(count, std::nullopt);
    seeds.from_attitude.assign(count, 0);

    // Reference positions as lon/lat/ellipsoidal height whatever the camera CRS.
    std::vector<std::optional<Eigen::Vector3d>> geodetic;
    try {
        geodetic = reference::geodetic_camera_locations(chunk);
    } catch (const Error& error) {
        throw ValueError(std::string("cannot read camera references: ") + error.what());
    }

    std::vector<std::size_t> usable;
    for (const std::size_t index : wanted) {
        if (index >= count || !geodetic[index].has_value()) {
            continue;
        }
        const Camera& camera = chunk.cameras()[index];
        if (!camera.reference.enabled || !is_finite(*geodetic[index])) {
            continue;
        }
        usable.push_back(index);
    }
    if (usable.empty()) {
        return seeds;
    }

    // The seed frame: the chunk's own when georeferenced, else a fresh ENU frame
    // at the mean reference position.
    seeds.existing_frame =
        (chunk.transform() - Transform::Identity()).cwiseAbs().maxCoeff() > 1e-12;
    if (seeds.existing_frame) {
        seeds.local_to_ecef = chunk.transform();
    } else {
        Eigen::Vector3d mean_ecef = Eigen::Vector3d::Zero();
        for (const std::size_t index : usable) {
            const Eigen::Vector3d& loc = *geodetic[index];
            mean_ecef += geo::geodetic_to_ecef(geo::Geodetic{loc.x(), loc.y(), loc.z()});
        }
        mean_ecef /= static_cast<double>(usable.size());
        seeds.local_to_ecef = geo::enu_to_ecef(geo::ecef_to_geodetic(mean_ecef));
    }
    const Eigen::Matrix4d ecef_to_local = seeds.local_to_ecef.inverse();
    const Eigen::Matrix3d ecef_from_local =
        reference::rotation_of_similarity(seeds.local_to_ecef.block<3, 3>(0, 0));
    const Eigen::Matrix3d nadir = nadir_camera_to_enu();

    for (const std::size_t index : usable) {
        const Camera& camera = chunk.cameras()[index];
        const Eigen::Vector3d& loc = *geodetic[index];
        const geo::Geodetic where{loc.x(), loc.y(), loc.z()};
        const Eigen::Vector3d centre =
            (ecef_to_local * geo::geodetic_to_ecef(where).homogeneous()).head<3>();

        Eigen::Matrix3d R;
        const std::optional<reference::ReferenceRotation> measured =
            reference::measured_rotation(chunk, camera, seeds.local_to_ecef, &loc);
        if (measured.has_value()) {
            R = measured->world_to_camera;
            ++seeds.with_orientation;
            seeds.from_attitude[index] = 1;
        } else {
            const Eigen::Matrix3d ecef_from_enu = geo::enu_to_ecef(where).block<3, 3>(0, 0);
            R = nadir.transpose() * ecef_from_enu.transpose() * ecef_from_local;
        }
        AbsolutePose pose;
        pose.R = R;
        pose.t = -R * centre;
        seeds.poses[index] = pose;
        seeds.centres[index] = centre;
        ++seeds.seeded;
    }
    return seeds;
}

}  // namespace alphashape::sfm
