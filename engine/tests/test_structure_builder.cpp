// Incremental structure-from-motion tests (suite StructureBuilder).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <random>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"
#include "common/algorithm/sfm/estimated_lens_graph.hpp"
#include "common/algorithm/sfm/structure_builder.hpp"
#include "model/camera/calibration.hpp"
#include "test_rng_helpers.hpp"

namespace alphashape::sfm {
namespace {

using test_rng::draw2;
using test_rng::draw3;

constexpr int kWidth = 640;
constexpr int kHeight = 480;
constexpr double kFocal = 600.0;
constexpr double kArcRadius = 15.0;
constexpr double kBoxHalf = 5.0;   // points span 10 x 10 in x,y
constexpr double kBoxHalfZ = 2.0;  // and 4 in z

Calibration frame_calibration() {
    Calibration c;
    c.type = CameraType::Frame;
    c.width = kWidth;
    c.height = kHeight;
    c.f = kFocal;
    return c;
}

struct GtScene {
    Calibration cal;
    std::vector<Eigen::Vector3d> true_points;    ///< per true point index
    std::vector<AbsolutePose> true_poses;        ///< per camera index
    std::vector<Eigen::Vector3d> true_centres;   ///< per camera index
    std::vector<std::size_t> track_to_point;     ///< track index -> true point index
    BuilderInput input;
};

Eigen::Vector3d camera_centre(const AbsolutePose& pose) {
    return -pose.R.transpose() * pose.t;
}

/// 12 cameras on a one-sided arc of `arc_deg` at `radius`, looking at the
/// origin, and `n_points` points in the given box. Observations are the clean
/// projections plus sigma-px noise, kept when inside the image and in front.
/// Tracks are built directly from the ground truth (one per point), with the
/// PairMatches implied by those tracks.
GtScene make_arc_scene(std::uint32_t seed, double sigma_px, int n_cameras = 12,
                       double arc_deg = 60.0, int n_points = 600) {
    GtScene scene;
    scene.cal = frame_calibration();
    std::mt19937 rng(seed);

    // Portable draws, not std::distributions: those map engine bits to values
    // differently under libc++ and libstdc++, so one seed built different
    // scenes on macOS and Linux (worst rotation 0.0498 vs 0.0624, 277 vs 279
    // corrupted tracks). rng::uniform_real/normal are portable.
    const auto dx = [](std::mt19937& g) { return rng::uniform_real(g, -kBoxHalf, kBoxHalf); };
    const auto dz = [](std::mt19937& g) { return rng::uniform_real(g, -kBoxHalfZ, kBoxHalfZ); };
    for (int i = 0; i < n_points; ++i) {
        scene.true_points.push_back(draw3(rng, dx, dx, dz));
    }

    const double pi = 3.14159265358979323846;
    const double arc = arc_deg * pi / 180.0;
    for (int c = 0; c < n_cameras; ++c) {
        const double a = -0.5 * arc + arc * static_cast<double>(c) / static_cast<double>(n_cameras - 1);
        const Eigen::Vector3d centre = kArcRadius * Eigen::Vector3d(std::sin(a), 0.0, std::cos(a));
        scene.true_centres.push_back(centre);

        const Eigen::Vector3d forward = (-centre).normalized();
        const Eigen::Vector3d world_up = Eigen::Vector3d::UnitY();
        const Eigen::Vector3d right = forward.cross(world_up).normalized();
        const Eigen::Vector3d up = right.cross(forward);
        Eigen::Matrix3d R_wc;  // columns: right, down, forward (camera +Y is down)
        R_wc.col(0) = right;
        R_wc.col(1) = -up;
        R_wc.col(2) = forward;
        AbsolutePose pose;
        pose.R = R_wc.transpose();
        pose.t = -pose.R * centre;
        scene.true_poses.push_back(pose);
    }

    // pixels[cam][kp]: keypoint kp of camera cam is true point kp. Invisible or
    // unprojectable keypoints keep a placeholder no track ever references.
    const auto noise = [sigma_px](std::mt19937& g) { return rng::normal(g, 0.0, sigma_px); };
    std::vector<std::vector<std::uint8_t>> visible(static_cast<std::size_t>(n_cameras));
    BuilderCamera bc;
    for (int c = 0; c < n_cameras; ++c) {
        bc.id = c;
        bc.calibration = scene.cal;
        bc.pixels.assign(scene.true_points.size(), Eigen::Vector2d(0.0, 0.0));
        visible[static_cast<std::size_t>(c)].assign(scene.true_points.size(), 0);
        for (std::size_t p = 0; p < scene.true_points.size(); ++p) {
            const Eigen::Vector3d p_cam = scene.true_poses[static_cast<std::size_t>(c)].R *
                                              scene.true_points[p] +
                                          scene.true_poses[static_cast<std::size_t>(c)].t;
            if (!(p_cam.z() > 0.0)) {
                continue;
            }
            const Eigen::Vector2d px = scene.cal.project(p_cam);
            if (px.x() < 0.0 || px.x() > kWidth || px.y() < 0.0 || px.y() > kHeight) {
                continue;
            }
            visible[static_cast<std::size_t>(c)][p] = 1;
            bc.pixels[p] = px + draw2(rng, noise, noise);
        }
        scene.input.cameras.push_back(bc);
    }

    // One track per point that at least two cameras see.
    for (std::size_t p = 0; p < scene.true_points.size(); ++p) {
        Track track;
        for (int c = 0; c < n_cameras; ++c) {
            if (visible[static_cast<std::size_t>(c)][p] != 0) {
                track.observations.push_back(Observation{c, static_cast<std::uint32_t>(p)});
            }
        }
        if (track.observations.size() < 2) {
            continue;
        }
        scene.track_to_point.push_back(p);
        scene.input.tracks.push_back(track);
    }

    // PairMatches implied by the tracks.
    for (int i = 0; i < n_cameras; ++i) {
        for (int j = i + 1; j < n_cameras; ++j) {
            PairMatches pair;
            pair.camera_a = i;
            pair.camera_b = j;
            for (std::size_t t = 0; t < scene.input.tracks.size(); ++t) {
                bool in_i = false, in_j = false;
                for (const Observation& o : scene.input.tracks[t].observations) {
                    in_i = in_i || o.camera_id == i;
                    in_j = in_j || o.camera_id == j;
                }
                if (in_i && in_j) {
                    const std::uint32_t p = static_cast<std::uint32_t>(scene.track_to_point[t]);
                    pair.matches.push_back(KeypointMatch{p, p});
                }
            }
            if (!pair.matches.empty()) {
                scene.input.matches.push_back(pair);
            }
        }
    }
    return scene;
}

// ---------------------------------------------------------------------------
// Synthetic nadir block for self-calibration
// ---------------------------------------------------------------------------
//
// A nadir drone block: a grid of downward-looking cameras over a ground plane,
// all on one sensor, with a TRUE lens that differs from the calibration the
// builder is given. The initial calibration has the wrong focal length and zero
// distortion; the true lens has f = 1.05 x initial and k1 = -0.2, k2 = 0.05.
// This is the shape of the real bug: a strong-distortion lens seeded with a
// plain pinhole bends the block by tens of metres. The tests below assert the
// builder recovers the lens and the geometry.

constexpr int kNadirWidth = 640;
constexpr int kNadirHeight = 480;
constexpr double kNadirInitialF = 600.0;   ///< the (wrong) seed focal
constexpr double kNadirTrueF = 630.0;      ///< 1.05 x the seed
constexpr double kNadirTrueK1 = -0.2;
constexpr double kNadirTrueK2 = 0.05;
constexpr double kNadirFlightHeight = 28.0;
constexpr double kNadirGroundHalf = 16.0;  ///< ground points span +/-16 in x,y

Calibration nadir_initial_calibration() {
    Calibration c;
    c.type = CameraType::Frame;
    c.width = kNadirWidth;
    c.height = kNadirHeight;
    c.f = kNadirInitialF;
    return c;
}

Calibration nadir_true_calibration() {
    Calibration c = nadir_initial_calibration();
    c.f = kNadirTrueF;
    c.k1 = kNadirTrueK1;
    c.k2 = kNadirTrueK2;
    return c;
}

/// A `grid` x `grid` nadir block over strongly undulating, tilted terrain, with
/// `n_points` ground points. Every camera looks down (camera +Z is world -Z, +Y
/// down is world +Y) from a flight height that varies per camera, and each
/// camera is rolled slightly about its optical axis.
///
/// The terrain is what makes the lens observable. A flat plane at one altitude
/// with every camera at the same orientation is degenerate for focal length: the
/// planar homography couples f with the plane distance, and identical
/// orientations leave the radial distortion unconstrained. The surface here is a
/// strong tilt plus low-frequency waves, so a ground point sits at a very
/// different depth in different views (the depth range is roughly 2.5x the
/// flight height). That depth spread is what separates f from the scene scale
/// and the radial distortion from a plain scale; the per-camera altitude spread
/// adds a distance sweep and the roll separates the principal point. Real
/// flights have all three, and the fixture carries them. Ground points (not tall
/// structures) are used so every point is seen by many overlapping cameras,
/// which is what actually constrains the lens.
///
/// Observations are the TRUE-lens projections plus sigma-px noise, kept when
/// inside the image. The builder is handed the WRONG initial calibration
/// (nadir_initial_calibration) on every camera, all on sensor 0.
GtScene make_nadir_block(std::uint32_t seed, double sigma_px, int grid = 4, int n_points = 400) {
    GtScene scene;
    scene.cal = nadir_initial_calibration();
    const Calibration truth = nadir_true_calibration();
    std::mt19937 rng(seed);

    // Terrain: a strong tilt (a hillside) plus low-frequency waves, so the
    // surface is non-planar and spans a wide depth range below the cameras
    // (roughly 11 m to 45 m for a 28 m flight height, a ~4x depth ratio).
    const auto relief = [](double x, double y) {
        return 0.30 * x + 5.0 * std::sin(0.28 * x) * std::cos(0.22 * y) +
               2.5 * std::sin(0.15 * (x + 0.8 * y));
    };
    const auto dx = [](std::mt19937& g) { return rng::uniform_real(g, -kNadirGroundHalf, kNadirGroundHalf); };
    for (int i = 0; i < n_points; ++i) {
        const Eigen::Vector2d xy = draw2(rng, dx, dx);
        scene.true_points.push_back(Eigen::Vector3d(xy.x(), xy.y(), relief(xy.x(), xy.y())));
    }

    const int n_cameras = grid * grid;
    const double step = 2.0 * kNadirGroundHalf / static_cast<double>(grid - 1);
    for (int r = 0; r < grid; ++r) {
        for (int c = 0; c < grid; ++c) {
            // Altitude varies over a wide band, so the distance to the ground
            // differs per camera (the "distance sweep" that conditions f).
            const double dz = 5.0 * std::sin(0.9 * r + 0.6 * c);
            const Eigen::Vector3d centre(-kNadirGroundHalf + step * c,
                                         -kNadirGroundHalf + step * r,
                                         kNadirFlightHeight + dz);
            scene.true_centres.push_back(centre);
            // A slight per-camera tilt (a few degrees) about a point near the
            // camera's own footprint, varying per camera, plus a small roll. A
            // pure nadir block (every camera at the same orientation) leaves the
            // radial distortion degenerate with the focal length; the tilt
            // variation breaks that, exactly as a real gimbal's small attitude
            // spread does, while the block stays essentially nadir. The frame
            // convention matches make_arc_scene: camera +Z forward, +Y down,
            // built from world_up = +Y.
            const Eigen::Vector3d target(centre.x() + 4.0 * std::sin(0.8 * r + 0.3 * c),
                                         centre.y() + 4.0 * std::cos(0.5 * r + 0.9 * c), 0.0);
            const Eigen::Vector3d forward = (target - centre).normalized();
            const Eigen::Vector3d right =
                forward.cross(Eigen::Vector3d::UnitY()).normalized();
            const Eigen::Vector3d up = right.cross(forward);
            Eigen::Matrix3d R_wc;  // columns: right, down, forward
            R_wc.col(0) = right;
            R_wc.col(1) = -up;
            R_wc.col(2) = forward;
            const double roll = 0.08 * std::sin(1.3 * r + 0.4 * c);
            const Eigen::Matrix3d R_roll =
                Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitZ()).toRotationMatrix();
            AbsolutePose pose;
            pose.R = R_roll * R_wc.transpose();
            pose.t = -pose.R * centre;
            scene.true_poses.push_back(pose);
        }
    }

    const auto noise = [sigma_px](std::mt19937& g) { return rng::normal(g, 0.0, sigma_px); };
    std::vector<std::vector<std::uint8_t>> visible(static_cast<std::size_t>(n_cameras));
    for (int c = 0; c < n_cameras; ++c) {
        BuilderCamera bc;
        bc.id = c;
        bc.sensor_id = 0;  // one sensor for the whole block
        bc.calibration = scene.cal;  // the WRONG seed
        bc.pixels.assign(scene.true_points.size(), Eigen::Vector2d(0.0, 0.0));
        visible[static_cast<std::size_t>(c)].assign(scene.true_points.size(), 0);
        for (std::size_t p = 0; p < scene.true_points.size(); ++p) {
            const Eigen::Vector3d p_cam = scene.true_poses[static_cast<std::size_t>(c)].R *
                                              scene.true_points[p] +
                                          scene.true_poses[static_cast<std::size_t>(c)].t;
            if (!(p_cam.z() > 0.0)) {
                continue;
            }
            const Eigen::Vector2d px = truth.project(p_cam);
            if (px.x() < 0.0 || px.x() > kNadirWidth || px.y() < 0.0 || px.y() > kNadirHeight) {
                continue;
            }
            visible[static_cast<std::size_t>(c)][p] = 1;
            bc.pixels[p] = px + draw2(rng, noise, noise);
        }
        scene.input.cameras.push_back(bc);
    }

    for (std::size_t p = 0; p < scene.true_points.size(); ++p) {
        Track track;
        for (int c = 0; c < n_cameras; ++c) {
            if (visible[static_cast<std::size_t>(c)][p] != 0) {
                track.observations.push_back(Observation{c, static_cast<std::uint32_t>(p)});
            }
        }
        if (track.observations.size() < 2) {
            continue;
        }
        scene.track_to_point.push_back(p);
        scene.input.tracks.push_back(track);
    }

    for (int i = 0; i < n_cameras; ++i) {
        for (int j = i + 1; j < n_cameras; ++j) {
            PairMatches pair;
            pair.camera_a = i;
            pair.camera_b = j;
            for (std::size_t t = 0; t < scene.input.tracks.size(); ++t) {
                bool in_i = false, in_j = false;
                for (const Observation& o : scene.input.tracks[t].observations) {
                    in_i = in_i || o.camera_id == i;
                    in_j = in_j || o.camera_id == j;
                }
                if (in_i && in_j) {
                    const std::uint32_t p = static_cast<std::uint32_t>(scene.track_to_point[t]);
                    pair.matches.push_back(KeypointMatch{p, p});
                }
            }
            if (!pair.matches.empty()) {
                scene.input.matches.push_back(pair);
            }
        }
    }
    return scene;
}

// ---------------------------------------------------------------------------
// Synthetic straight strip for a wrong focal prior
// ---------------------------------------------------------------------------
//
// One straight flight line of nadir cameras along x over gently undulating
// terrain, spaced for the given forward overlap at the true focal. Small
// per-camera altitude, tilt and roll variations break the focal/depth
// degeneracy of a perfectly parallel strip, so the lens is observable and a
// wrong seed focal leaves real reprojection error. The true lens projects the
// observations; the builder is handed `seed_f` on every camera of sensor 0.

constexpr int kStripWidth = 640;
constexpr int kStripHeight = 480;
constexpr double kStripFlightHeight = 30.0;

GtScene make_nadir_strip(std::uint32_t seed, double sigma_px, int n_cameras, double overlap,
                         double true_f, double seed_f, int n_points) {
    GtScene scene;
    Calibration truth;
    truth.type = CameraType::Frame;
    truth.width = kStripWidth;
    truth.height = kStripHeight;
    truth.f = true_f;
    scene.cal = truth;
    scene.cal.f = seed_f;  // the calibration the builder starts from
    std::mt19937 rng(seed);

    const double footprint_x = kStripFlightHeight * kStripWidth / true_f;
    const double footprint_y = kStripFlightHeight * kStripHeight / true_f;
    const double baseline = (1.0 - overlap) * footprint_x;
    const double x_min = -0.5 * footprint_x;
    const double x_max = (n_cameras - 1) * baseline + 0.5 * footprint_x;
    const double y_half = 0.5 * footprint_y;

    const auto relief = [](double x, double y) {
        return 2.5 * std::sin(0.09 * x) * std::cos(0.17 * y) + 1.2 * std::sin(0.21 * y);
    };
    const auto dx = [&](std::mt19937& g) { return rng::uniform_real(g, x_min, x_max); };
    const auto dy = [&](std::mt19937& g) { return rng::uniform_real(g, -y_half, y_half); };
    for (int i = 0; i < n_points; ++i) {
        const Eigen::Vector2d xy = draw2(rng, dx, dy);
        scene.true_points.push_back(Eigen::Vector3d(xy.x(), xy.y(), relief(xy.x(), xy.y())));
    }

    for (int c = 0; c < n_cameras; ++c) {
        const double x = c * baseline;
        const Eigen::Vector3d centre(x, 0.0,
                                     kStripFlightHeight + 1.5 * std::sin(0.7 * c + 0.4));
        scene.true_centres.push_back(centre);
        const Eigen::Vector3d target(centre.x() + 2.0 * std::sin(0.6 * c + 0.2),
                                     centre.y() + 2.0 * std::cos(0.4 * c + 0.7), 0.0);
        const Eigen::Vector3d forward = (target - centre).normalized();
        const Eigen::Vector3d right = forward.cross(Eigen::Vector3d::UnitY()).normalized();
        const Eigen::Vector3d up = right.cross(forward);
        Eigen::Matrix3d R_wc;  // columns: right, down, forward
        R_wc.col(0) = right;
        R_wc.col(1) = -up;
        R_wc.col(2) = forward;
        const double roll = 0.05 * std::sin(1.1 * c + 0.3);
        const Eigen::Matrix3d R_roll =
            Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        AbsolutePose pose;
        pose.R = R_roll * R_wc.transpose();
        pose.t = -pose.R * centre;
        scene.true_poses.push_back(pose);
    }

    const auto noise = [sigma_px](std::mt19937& g) { return rng::normal(g, 0.0, sigma_px); };
    std::vector<std::vector<std::uint8_t>> visible(static_cast<std::size_t>(n_cameras));
    for (int c = 0; c < n_cameras; ++c) {
        BuilderCamera bc;
        bc.id = c;
        bc.sensor_id = 0;
        bc.calibration = scene.cal;
        bc.pixels.assign(scene.true_points.size(), Eigen::Vector2d(0.0, 0.0));
        visible[static_cast<std::size_t>(c)].assign(scene.true_points.size(), 0);
        for (std::size_t p = 0; p < scene.true_points.size(); ++p) {
            const Eigen::Vector3d p_cam =
                scene.true_poses[static_cast<std::size_t>(c)].R * scene.true_points[p] +
                scene.true_poses[static_cast<std::size_t>(c)].t;
            if (!(p_cam.z() > 0.0)) {
                continue;
            }
            const Eigen::Vector2d px = truth.project(p_cam);
            if (px.x() < 0.0 || px.x() > kStripWidth || px.y() < 0.0 || px.y() > kStripHeight) {
                continue;
            }
            visible[static_cast<std::size_t>(c)][p] = 1;
            bc.pixels[p] = px + draw2(rng, noise, noise);
        }
        scene.input.cameras.push_back(bc);
    }

    for (std::size_t p = 0; p < scene.true_points.size(); ++p) {
        Track track;
        for (int c = 0; c < n_cameras; ++c) {
            if (visible[static_cast<std::size_t>(c)][p] != 0) {
                track.observations.push_back(Observation{c, static_cast<std::uint32_t>(p)});
            }
        }
        if (track.observations.size() < 2) {
            continue;
        }
        scene.track_to_point.push_back(p);
        scene.input.tracks.push_back(track);
    }

    for (int i = 0; i < n_cameras; ++i) {
        for (int j = i + 1; j < n_cameras; ++j) {
            PairMatches pair;
            pair.camera_a = i;
            pair.camera_b = j;
            for (std::size_t t = 0; t < scene.input.tracks.size(); ++t) {
                bool in_i = false, in_j = false;
                for (const Observation& o : scene.input.tracks[t].observations) {
                    in_i = in_i || o.camera_id == i;
                    in_j = in_j || o.camera_id == j;
                }
                if (in_i && in_j) {
                    const std::uint32_t p = static_cast<std::uint32_t>(scene.track_to_point[t]);
                    pair.matches.push_back(KeypointMatch{p, p});
                }
            }
            if (!pair.matches.empty()) {
                scene.input.matches.push_back(pair);
            }
        }
    }
    return scene;
}

struct Similarity {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    double scale = 1.0;
};

/// Umeyama similarity (rotation + translation + uniform scale) that best maps
/// `src` onto `dst`.
Similarity umeyama(const std::vector<Eigen::Vector3d>& src,
                   const std::vector<Eigen::Vector3d>& dst) {
    const double n = static_cast<double>(src.size());
    Eigen::Vector3d mu_src = Eigen::Vector3d::Zero(), mu_dst = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < src.size(); ++i) {
        mu_src += src[i];
        mu_dst += dst[i];
    }
    mu_src /= n;
    mu_dst /= n;

    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    double var_src = 0.0;
    for (std::size_t i = 0; i < src.size(); ++i) {
        const Eigen::Vector3d xs = src[i] - mu_src;
        cov += (dst[i] - mu_dst) * xs.transpose();
        var_src += xs.squaredNorm();
    }
    cov /= n;
    var_src /= n;

    Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d d = Eigen::Matrix3d::Identity();
    if ((svd.matrixU() * svd.matrixV().transpose()).determinant() < 0.0) {
        d(2, 2) = -1.0;
    }
    Similarity sim;
    sim.R = svd.matrixU() * d * svd.matrixV().transpose();
    const Eigen::Vector3d singular = svd.singularValues();
    sim.scale = (singular.x() * d(0, 0) + singular.y() * d(1, 1) + singular.z() * d(2, 2)) /
                var_src;
    sim.t = mu_dst - sim.scale * sim.R * mu_src;
    return sim;
}

double rotation_error_deg(const Eigen::Matrix3d& a, const Eigen::Matrix3d& b) {
    const Eigen::Matrix3d r = a.transpose() * b;
    const double cos_angle = std::min(1.0, std::max(-1.0, (r.trace() - 1.0) * 0.5));
    return std::acos(cos_angle) * 180.0 / 3.14159265358979323846;
}

/// Align the registered reconstructed camera centres to the truth, then report
/// the worst rotation and centre errors and how many tracks got a point.
struct AlignmentReport {
    Similarity sim;
    double worst_rotation_deg = 0.0;
    double worst_centre = 0.0;
    std::size_t aligned_points = 0;
};

AlignmentReport evaluate(const GtScene& scene, const BuilderResult& result) {
    AlignmentReport report;

    std::vector<Eigen::Vector3d> recon, truth;
    std::vector<std::size_t> cam_indices;
    for (std::size_t c = 0; c < result.poses.size(); ++c) {
        if (result.poses[c].has_value()) {
            recon.push_back(camera_centre(*result.poses[c]));
            truth.push_back(scene.true_centres[c]);
            cam_indices.push_back(c);
        }
    }

    // Align on the reconstructed points when there are enough of them: 600
    // points spanning the whole box give a far better-conditioned similarity
    // than 12 cameras on an arc. Fall back to the camera centres otherwise.
    std::vector<Eigen::Vector3d> recon_points, truth_points;
    for (std::size_t t = 0; t < result.points.size(); ++t) {
        if (!result.points[t].has_value()) {
            continue;
        }
        report.aligned_points += 1;
        recon_points.push_back(*result.points[t]);
        truth_points.push_back(scene.true_points[scene.track_to_point[t]]);
    }
    report.sim = recon_points.size() >= 20 ? umeyama(recon_points, truth_points)
                                           : umeyama(recon, truth);

    for (std::size_t k = 0; k < cam_indices.size(); ++k) {
        const std::size_t c = cam_indices[k];
        // The similarity maps reconstruction -> truth (x_true = s R x_recon +
        // t), so a camera's rotation in the truth frame is R_cam * R^T.
        const Eigen::Matrix3d R_aligned = result.poses[c]->R * report.sim.R.transpose();
        report.worst_rotation_deg =
            std::max(report.worst_rotation_deg, rotation_error_deg(R_aligned, scene.true_poses[c].R));
        const Eigen::Vector3d centre = report.sim.scale * report.sim.R * recon[k] + report.sim.t;
        report.worst_centre = std::max(report.worst_centre, (centre - scene.true_centres[c]).norm());
    }
    return report;
}

// TESTS

TEST(StructureBuilder, RecoversArcScene) {
    const GtScene scene = make_arc_scene(1, 0.5);
    BuilderOptions options;

    const auto t0 = std::chrono::steady_clock::now();
    const BuilderResult result = build_incremental(scene.input, options);
    const auto t1 = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(t1 - t0).count();
    std::printf("[structure_builder] build time = %.2f s\n", seconds);

    EXPECT_EQ(result.registered, scene.input.cameras.size());
    EXPECT_LT(result.final_rms_px, 0.8);

    const AlignmentReport report = evaluate(scene, result);
    std::printf("[structure_builder] worst rot = %.4f deg, worst centre = %.4f (radius %.1f) rms=%.4f\n",
                report.worst_rotation_deg, report.worst_centre, kArcRadius, result.final_rms_px);
    EXPECT_LT(report.worst_rotation_deg, 0.1);
    EXPECT_LT(report.worst_centre, 0.005 * kArcRadius);

    const std::size_t total = scene.input.tracks.size();
    EXPECT_GE(report.aligned_points, total * 9 / 10) << report.aligned_points << " / " << total;
}

TEST(StructureBuilder, ToleratesOutlierObservations) {
    GtScene scene = make_arc_scene(2, 0.5);

    // Corrupt 5% of the observations with a random pixel in the image.
    std::mt19937 rng(4242);
    const auto px = [](std::mt19937& g) { return rng::uniform_real(g, 0.0, kWidth); };
    const auto py = [](std::mt19937& g) { return rng::uniform_real(g, 0.0, kHeight); };
    std::vector<std::size_t> corrupted_tracks;
    for (std::size_t t = 0; t < scene.input.tracks.size(); ++t) {
        bool corrupted = false;
        for (Observation& o : scene.input.tracks[t].observations) {
            if ((rng() % 20) == 0) {
                BuilderCamera& cam = scene.input.cameras[static_cast<std::size_t>(o.camera_id)];
                cam.pixels[o.keypoint_index] = draw2(rng, px, py);
                corrupted = true;
            }
        }
        if (corrupted) {
            corrupted_tracks.push_back(t);
        }
    }

    BuilderOptions options;
    const BuilderResult result = build_incremental(scene.input, options);

    EXPECT_EQ(result.registered, scene.input.cameras.size());
    const AlignmentReport report = evaluate(scene, result);
    std::printf("[structure_builder] outlier run: worst centre = %.4f, points = %zu\n",
                report.worst_centre, report.aligned_points);
    EXPECT_LT(report.worst_centre, 0.01 * kArcRadius);

    // The corrupted tracks were mostly filtered out (their points cleared).
    std::size_t filtered = 0;
    for (std::size_t t : corrupted_tracks) {
        // size_t on both arms: g++ rejects the int 0/1 mix (-Wsign-conversion).
        filtered += result.points[t].has_value() ? std::size_t{0} : std::size_t{1};
    }
    std::printf("[structure_builder] corrupted tracks = %zu, filtered out = %zu\n",
                corrupted_tracks.size(), filtered);
    EXPECT_GE(filtered * 2, corrupted_tracks.size());
}

/// A private two-camera cluster (cameras `a` and `b` looking at their own cloud)
/// that no arc camera shares tracks with. Both stay unregistered; the arc is
/// still recovered.
TEST(StructureBuilder, DisconnectedCameraIsLeftUnregistered) {
    GtScene scene = make_arc_scene(3, 0.5);
    const std::size_t extra_a = scene.input.cameras.size();
    const std::size_t extra_b = extra_a + 1;

    // Two cameras facing -Z, flanking a cloud centred at (0,0,-kArcRadius).
    const Eigen::Vector3d centre_a(2.0, 0.0, -kArcRadius);
    const Eigen::Vector3d centre_b(-2.0, 0.0, -kArcRadius);
    auto make_private = [&](std::size_t id, const Eigen::Vector3d& centre) {
        BuilderCamera bc;
        bc.id = static_cast<std::int32_t>(id);
        bc.calibration = scene.cal;
        const Eigen::Vector3d forward = (-centre).normalized();
        const Eigen::Vector3d right = forward.cross(Eigen::Vector3d::UnitY()).normalized();
        const Eigen::Vector3d up = right.cross(forward);
        Eigen::Matrix3d R_wc;
        R_wc.col(0) = right;
        R_wc.col(1) = -up;
        R_wc.col(2) = forward;
        AbsolutePose pose;
        pose.R = R_wc.transpose();
        pose.t = -pose.R * centre;
        scene.input.cameras.push_back(bc);
        return pose;
    };
    const AbsolutePose pose_a = make_private(extra_a, centre_a);
    const AbsolutePose pose_b = make_private(extra_b, centre_b);

    // A private cloud, one track per point, both private cameras seeing it.
    std::mt19937 rng(11);
    const auto noise = [](std::mt19937& g) { return rng::normal(g, 0.0, 0.5); };
    const auto d = [](std::mt19937& g) { return rng::uniform_real(g, -2.0, 2.0); };
    std::vector<Eigen::Vector2d> pix_a, pix_b;
    std::vector<std::pair<int, int>> obs;
    for (int k = 0; k < 120; ++k) {
        const Eigen::Vector3d ddd = draw3(rng, d, d, d);
        const Eigen::Vector3d p(ddd.x(), ddd.y(), -kArcRadius + ddd.z());
        Eigen::Vector2d ua, ub;
        try {
            ua = scene.cal.project(pose_a.R * p + pose_a.t);
            ub = scene.cal.project(pose_b.R * p + pose_b.t);
        } catch (const ValueError&) {
            continue;
        }
        if (ua.x() < 0 || ua.x() > kWidth || ua.y() < 0 || ua.y() > kHeight ||
            ub.x() < 0 || ub.x() > kWidth || ub.y() < 0 || ub.y() > kHeight) {
            continue;
        }
        obs.emplace_back(static_cast<int>(pix_a.size()), static_cast<int>(pix_b.size()));
        pix_a.push_back(ua + draw2(rng, noise, noise));
        pix_b.push_back(ub + draw2(rng, noise, noise));
    }
    scene.input.cameras[extra_a].pixels = pix_a;
    scene.input.cameras[extra_b].pixels = pix_b;

    PairMatches private_pair;
    private_pair.camera_a = static_cast<std::int32_t>(extra_a);
    private_pair.camera_b = static_cast<std::int32_t>(extra_b);
    for (const auto& [ia, ib] : obs) {
        private_pair.matches.push_back(
            KeypointMatch{static_cast<std::uint32_t>(ia), static_cast<std::uint32_t>(ib)});
        Track track;
        track.observations.push_back(
            Observation{static_cast<std::int32_t>(extra_a), static_cast<std::uint32_t>(ia)});
        track.observations.push_back(
            Observation{static_cast<std::int32_t>(extra_b), static_cast<std::uint32_t>(ib)});
        scene.track_to_point.push_back(0);  // unused: this cloud is never checked
        scene.input.tracks.push_back(track);
    }
    scene.input.matches.push_back(private_pair);

    const BuilderResult result = build_incremental(scene.input, BuilderOptions{});

    EXPECT_FALSE(result.poses[extra_a].has_value()) << "disconnected camera must stay unregistered";
    EXPECT_FALSE(result.poses[extra_b].has_value()) << "disconnected camera must stay unregistered";
    // The 12 arc cameras still register.
    for (std::size_t c = 0; c < extra_a; ++c) {
        EXPECT_TRUE(result.poses[c].has_value()) << "arc camera " << c;
    }
    EXPECT_EQ(result.registered, extra_a);
}

// Two unrelated blocks in one input: a small one whose pairs match far more strongly and a
// larger one. Registration grows from the initial pair, so it must start in the larger
// block; starting from the strongest pair would register only the small block.
TEST(StructureBuilder, StartsFromTheLargestConnectedBlock) {
    const GtScene large = make_arc_scene(21, 0.5, 12, 60.0, 150);
    const GtScene small = make_arc_scene(22, 0.5, 3, 60.0, 600);
    constexpr std::int32_t kOffset = 100;

    BuilderInput input = large.input;
    for (const BuilderCamera& camera : small.input.cameras) {
        BuilderCamera shifted = camera;
        shifted.id += kOffset;
        input.cameras.push_back(shifted);
    }
    for (const Track& track : small.input.tracks) {
        Track shifted = track;
        for (Observation& observation : shifted.observations) {
            observation.camera_id += kOffset;
        }
        input.tracks.push_back(shifted);
    }
    for (const PairMatches& pair : small.input.matches) {
        PairMatches shifted = pair;
        shifted.camera_a += kOffset;
        shifted.camera_b += kOffset;
        input.matches.push_back(shifted);
    }
    std::size_t strongest_large = 0, strongest_small = 0;
    for (const PairMatches& pair : large.input.matches) {
        strongest_large = std::max(strongest_large, pair.matches.size());
    }
    for (const PairMatches& pair : small.input.matches) {
        strongest_small = std::max(strongest_small, pair.matches.size());
    }
    ASSERT_GT(strongest_small, strongest_large) << "the small block must hold the strongest pair";

    const BuilderResult result = build_incremental(input, BuilderOptions{});
    EXPECT_EQ(result.registered, large.input.cameras.size());
    for (std::size_t c = 0; c < large.input.cameras.size(); ++c) {
        EXPECT_TRUE(result.poses[c].has_value()) << "large-block camera " << c;
    }
    for (std::size_t c = large.input.cameras.size(); c < input.cameras.size(); ++c) {
        EXPECT_FALSE(result.poses[c].has_value()) << "small-block camera " << c;
    }
}

// A lattice of cameras where every verified pair has its own points: no point is seen by
// three cameras, so no camera can be resected, yet each neighbouring pair is verified.
GtScene make_pairwise_lattice(std::uint32_t seed, double sigma_px,
                              const Calibration& lens = frame_calibration()) {
    GtScene scene;
    scene.cal = lens;
    std::mt19937 rng(seed);
    const double pi = 3.14159265358979323846;
    const double azimuth[] = {-24.0, 0.0, 24.0};
    const double elevation[] = {-12.0, 0.0, 12.0};
    for (const double el : elevation) {
        for (const double az : azimuth) {
            const double a = az * pi / 180.0, e = el * pi / 180.0;
            const Eigen::Vector3d centre =
                kArcRadius * Eigen::Vector3d(std::sin(a) * std::cos(e), std::sin(e), std::cos(a) * std::cos(e));
            scene.true_centres.push_back(centre);
            const Eigen::Vector3d forward = (-centre).normalized();
            const Eigen::Vector3d right = forward.cross(Eigen::Vector3d::UnitY()).normalized();
            const Eigen::Vector3d up = right.cross(forward);
            Eigen::Matrix3d R_wc;
            R_wc.col(0) = right;
            R_wc.col(1) = -up;
            R_wc.col(2) = forward;
            AbsolutePose pose;
            pose.R = R_wc.transpose();
            pose.t = -pose.R * centre;
            scene.true_poses.push_back(pose);
            BuilderCamera camera;
            camera.id = static_cast<std::int32_t>(scene.input.cameras.size());
            camera.calibration = scene.cal;
            scene.input.cameras.push_back(camera);
        }
    }
    const auto dx = [](std::mt19937& g) { return rng::uniform_real(g, -kBoxHalf, kBoxHalf); };
    const auto dz = [](std::mt19937& g) { return rng::uniform_real(g, -kBoxHalfZ, kBoxHalfZ); };
    const auto noise = [sigma_px](std::mt19937& g) { return rng::normal(g, 0.0, sigma_px); };
    const std::size_t n = scene.input.cameras.size();
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const bool near_az = std::abs(static_cast<int>(i % 3) - static_cast<int>(j % 3)) <= 1;
            const bool near_el = std::abs(static_cast<int>(i / 3) - static_cast<int>(j / 3)) <= 1;
            if (!near_az || !near_el) {
                continue;
            }
            PairMatches pair;
            pair.camera_a = static_cast<std::int32_t>(i);
            pair.camera_b = static_cast<std::int32_t>(j);
            for (int k = 0; k < 70; ++k) {
                const Eigen::Vector3d point = draw3(rng, dx, dx, dz);
                Eigen::Vector2d px[2];
                bool visible = true;
                const std::size_t cams[2] = {i, j};
                for (int v = 0; v < 2; ++v) {
                    const Eigen::Vector3d p_cam =
                        scene.true_poses[cams[v]].R * point + scene.true_poses[cams[v]].t;
                    if (!(p_cam.z() > 0.0)) {
                        visible = false;
                        break;
                    }
                    px[v] = scene.cal.project(p_cam);
                    visible = visible && px[v].x() > 0.0 && px[v].x() < kWidth && px[v].y() > 0.0 &&
                              px[v].y() < kHeight;
                    px[v] += draw2(rng, noise, noise);
                }
                if (!visible) {
                    continue;
                }
                const std::uint32_t ka = static_cast<std::uint32_t>(scene.input.cameras[i].pixels.size());
                const std::uint32_t kb = static_cast<std::uint32_t>(scene.input.cameras[j].pixels.size());
                scene.input.cameras[i].pixels.push_back(px[0]);
                scene.input.cameras[j].pixels.push_back(px[1]);
                pair.matches.push_back(KeypointMatch{ka, kb});
                Track track;
                track.observations.push_back(Observation{pair.camera_a, ka});
                track.observations.push_back(Observation{pair.camera_b, kb});
                scene.input.tracks.push_back(track);
                scene.track_to_point.push_back(scene.true_points.size());
                scene.true_points.push_back(point);
            }
            scene.input.matches.push_back(pair);
        }
    }
    return scene;
}

// Without any point seen by three cameras nothing can be resected: the builder used to stop
// at the initial pair. Placing a camera from its pair geometries registers the whole lattice.
TEST(StructureBuilder, BridgesCamerasThatShareNoTracks) {
    const GtScene scene = make_pairwise_lattice(31, 0.5);

    EXPECT_EQ(build_incremental(scene.input, BuilderOptions{}).registered, 2u)
        << "off by default";

    BuilderOptions on;
    on.bridge_registration = true;
    const BuilderResult result = build_incremental(scene.input, on);
    EXPECT_EQ(result.registered, scene.input.cameras.size());
    const AlignmentReport report = evaluate(scene, result);
    std::printf("[structure_builder] lattice worst rot = %.4f deg, worst centre = %.4f, rms = %.4f\n",
                report.worst_rotation_deg, report.worst_centre, result.final_rms_px);
    EXPECT_LT(report.worst_rotation_deg, 1.0);
    EXPECT_LT(report.worst_centre, 0.03 * kArcRadius);
}

// An estimated lens carrying radial distortion (k1 = -0.3) on the same sparse
// two-view lattice. The estimated-lens pair check must fit the fundamental
// matrix on the normalized coordinates the working calibration unprojects the
// pixels to (distortion removed); fitting raw distorted pixels and converting
// with a pinhole K would bias the decomposed pair pose by the distortion and
// misplace or reject the bridged cameras.
TEST(StructureBuilder, BridgeUnprojectsDistortionForAnEstimatedLens) {
    Calibration distorted = frame_calibration();
    distorted.k1 = -0.3;
    const GtScene scene = make_pairwise_lattice(37, 0.5, distorted);
    BuilderInput input = scene.input;
    for (BuilderCamera& camera : input.cameras) camera.sensor_id = 0;
    input.sensors.push_back(BuilderSensor{0, {}, true});

    BuilderOptions on;
    on.bridge_registration = true;
    const BuilderResult result = build_incremental(input, on);
    ASSERT_EQ(result.registered, input.cameras.size());
    const AlignmentReport report = evaluate(scene, result);
    std::printf("[structure_builder] distorted estimated-lens lattice worst rot = %.4f deg, "
                "worst centre = %.4f, rms = %.4f\n",
                report.worst_rotation_deg, report.worst_centre, result.final_rms_px);
    EXPECT_LT(report.worst_rotation_deg, 1.0);
    EXPECT_LT(report.worst_centre, 0.03 * kArcRadius);
}

// A camera of an estimated-lens sensor with exactly 6 triangulated
// correspondences, 4 of them consistent with a wrong pose and 2 gross outliers.
// The estimated-lens minimum is 6, so the resection is attempted: RANSAC finds
// the 4-inlier wrong pose, which fails the 6-inlier minimum (and would fail the
// reprojection validation even if it counted). The camera must stay
// unregistered. If the estimated-lens validation were dropped -- accepting any
// successful RANSAC like the calibrated path -- the 4-inlier wrong pose would
// register it and the assertion below would fail.
TEST(StructureBuilder, ResectionWithTwoGrossOutliersIsRejected) {
    GtScene scene = make_arc_scene(41, 0.5, /*n_cameras=*/4, /*arc_deg=*/60.0,
                                   /*n_points=*/300);
    scene.input.sensors.push_back(BuilderSensor{0, {}, true});
    const std::size_t extra = scene.input.cameras.size();
    const double pi = 3.14159265358979323846;
    const double angle = 45.0 * pi / 180.0;
    const Eigen::Vector3d centre =
        kArcRadius * Eigen::Vector3d(std::sin(angle), 0.0, std::cos(angle));
    const Eigen::Vector3d forward = (-centre).normalized();
    const Eigen::Vector3d right = forward.cross(Eigen::Vector3d::UnitY()).normalized();
    const Eigen::Vector3d up = right.cross(forward);
    Eigen::Matrix3d R_wc;
    R_wc.col(0) = right;
    R_wc.col(1) = -up;
    R_wc.col(2) = forward;
    AbsolutePose true_pose;
    true_pose.R = R_wc.transpose();
    true_pose.t = -true_pose.R * centre;
    scene.true_centres.push_back(centre);
    scene.true_poses.push_back(true_pose);

    // A wrong pose for the same centre, rotated 5 degrees about its optical
    // axis. Four correspondences are generated from it, so they are perfectly
    // consistent with the wrong pose and far outside the 4 px bound of the
    // true one.
    AbsolutePose wrong_pose;
    wrong_pose.R =
        Eigen::AngleAxisd(5.0 * pi / 180.0, Eigen::Vector3d::UnitZ()).toRotationMatrix() *
        true_pose.R;
    wrong_pose.t = -wrong_pose.R * centre;

    BuilderCamera extra_camera;
    extra_camera.id = static_cast<std::int32_t>(extra);
    extra_camera.sensor_id = 0;  // the estimated-lens sensor
    extra_camera.calibration = scene.cal;

    std::mt19937 rng(77);
    const auto dx = [](std::mt19937& g) { return rng::uniform_real(g, -kBoxHalf, kBoxHalf); };
    const auto dz = [](std::mt19937& g) { return rng::uniform_real(g, -kBoxHalfZ, kBoxHalfZ); };
    std::size_t placed = 0;
    for (int attempt = 0; attempt < 20000 && placed < 6; ++attempt) {
        const Eigen::Vector3d point = draw3(rng, dx, dx, dz);
        bool visible = true;
        Eigen::Vector2d px[2];
        for (int cam = 0; cam < 2; ++cam) {
            const AbsolutePose& pose = scene.true_poses[static_cast<std::size_t>(cam)];
            const Eigen::Vector3d p_cam = pose.R * point + pose.t;
            if (!(p_cam.z() > 0.0)) {
                visible = false;
                break;
            }
            px[cam] = scene.cal.project(p_cam);
            visible = visible && px[cam].x() > 20.0 && px[cam].x() < kWidth - 20.0 &&
                      px[cam].y() > 20.0 && px[cam].y() < kHeight - 20.0;
        }
        if (!visible) continue;
        const Eigen::Vector3d extra_cam = true_pose.R * point + true_pose.t;
        if (!(extra_cam.z() > 0.0)) continue;
        const Eigen::Vector2d true_px_extra = scene.cal.project(extra_cam);
        if (true_px_extra.x() <= 20.0 || true_px_extra.x() >= kWidth - 20.0 ||
            true_px_extra.y() <= 20.0 || true_px_extra.y() >= kHeight - 20.0) {
            continue;
        }
        Eigen::Vector2d px_extra = true_px_extra;
        if (placed < 4) {
            const Eigen::Vector3d wrong_cam = wrong_pose.R * point + wrong_pose.t;
            if (!(wrong_cam.z() > 0.0)) continue;
            px_extra = scene.cal.project(wrong_cam);
            if (px_extra.x() <= 10.0 || px_extra.x() >= kWidth - 10.0 ||
                px_extra.y() <= 10.0 || px_extra.y() >= kHeight - 10.0) {
                continue;
            }
            if ((px_extra - true_px_extra).norm() < 10.0) {
                continue;
            }
        } else {
            px_extra = placed == 4 ? Eigen::Vector2d(25.0, 25.0)
                                   : Eigen::Vector2d(kWidth - 25.0, kHeight - 25.0);
        }
        const std::uint32_t kp_extra =
            static_cast<std::uint32_t>(extra_camera.pixels.size());
        extra_camera.pixels.push_back(px_extra);
        const std::uint32_t kp0 =
            static_cast<std::uint32_t>(scene.input.cameras[0].pixels.size());
        scene.input.cameras[0].pixels.push_back(px[0]);
        const std::uint32_t kp1 =
            static_cast<std::uint32_t>(scene.input.cameras[1].pixels.size());
        scene.input.cameras[1].pixels.push_back(px[1]);
        Track track;
        track.observations.push_back(Observation{0, kp0});
        track.observations.push_back(Observation{1, kp1});
        track.observations.push_back(
            Observation{static_cast<std::int32_t>(extra), kp_extra});
        scene.input.tracks.push_back(track);
        scene.true_points.push_back(point);
        scene.track_to_point.push_back(scene.true_points.size() - 1);
        ++placed;
    }
    ASSERT_EQ(placed, 6u);
    scene.input.cameras.push_back(extra_camera);

    const BuilderResult result = build_incremental(scene.input, BuilderOptions{});
    for (std::size_t c = 0; c < extra; ++c) {
        EXPECT_TRUE(result.poses[c].has_value()) << "arc camera " << c;
    }
    EXPECT_FALSE(result.poses[extra].has_value())
        << "a 6-point resection with 2 gross outliers left only 4 consistent "
           "inliers and must not register the camera";
}

// The same estimated-lens sensor with exactly `n_points` (default 6) CLEAN
// triangulated tracks is accepted: the estimated-lens minimum is 6, RANSAC
// keeps all 6, every inlier has positive depth, projects within the bound and
// the RMS stays under the cap. On the calibrated 12-point rule this camera
// would never be attempted. `extra` receives the index of the added
// estimated-lens camera.
GtScene make_estimated_six_point_scene(std::uint32_t seed, std::size_t& extra,
                                       std::size_t n_points = 6) {
    GtScene scene = make_arc_scene(seed, 0.5, /*n_cameras=*/4, /*arc_deg=*/60.0,
                                   /*n_points=*/300);
    scene.input.sensors.push_back(BuilderSensor{0, {}, true});
    extra = scene.input.cameras.size();
    const double pi = 3.14159265358979323846;
    const double angle = 45.0 * pi / 180.0;
    const Eigen::Vector3d centre =
        kArcRadius * Eigen::Vector3d(std::sin(angle), 0.0, std::cos(angle));
    const Eigen::Vector3d forward = (-centre).normalized();
    const Eigen::Vector3d right = forward.cross(Eigen::Vector3d::UnitY()).normalized();
    const Eigen::Vector3d up = right.cross(forward);
    Eigen::Matrix3d R_wc;
    R_wc.col(0) = right;
    R_wc.col(1) = -up;
    R_wc.col(2) = forward;
    AbsolutePose true_pose;
    true_pose.R = R_wc.transpose();
    true_pose.t = -true_pose.R * centre;
    scene.true_centres.push_back(centre);
    scene.true_poses.push_back(true_pose);

    BuilderCamera extra_camera;
    extra_camera.id = static_cast<std::int32_t>(extra);
    extra_camera.sensor_id = 0;  // the estimated-lens sensor
    extra_camera.calibration = scene.cal;

    std::mt19937 rng(seed + 37);
    const auto dx = [](std::mt19937& g) { return rng::uniform_real(g, -kBoxHalf, kBoxHalf); };
    const auto dz = [](std::mt19937& g) { return rng::uniform_real(g, -kBoxHalfZ, kBoxHalfZ); };
    const auto noise = [](std::mt19937& g) { return rng::normal(g, 0.0, 0.5); };
    std::size_t placed = 0;
    for (int attempt = 0; attempt < 20000 && placed < n_points; ++attempt) {
        const Eigen::Vector3d point = draw3(rng, dx, dx, dz);
        Eigen::Vector2d px[3];
        bool visible = true;
        const AbsolutePose* poses[3] = {&scene.true_poses[0], &scene.true_poses[1],
                                        &true_pose};
        for (int v = 0; v < 3; ++v) {
            const Eigen::Vector3d p_cam = poses[v]->R * point + poses[v]->t;
            if (!(p_cam.z() > 0.0)) {
                visible = false;
                break;
            }
            px[v] = scene.cal.project(p_cam) + draw2(rng, noise, noise);
            visible = visible && px[v].x() > 10.0 && px[v].x() < kWidth - 10.0 &&
                      px[v].y() > 10.0 && px[v].y() < kHeight - 10.0;
        }
        if (!visible) continue;
        const std::uint32_t kp_extra =
            static_cast<std::uint32_t>(extra_camera.pixels.size());
        extra_camera.pixels.push_back(px[2]);
        const std::uint32_t kp0 =
            static_cast<std::uint32_t>(scene.input.cameras[0].pixels.size());
        scene.input.cameras[0].pixels.push_back(px[0]);
        const std::uint32_t kp1 =
            static_cast<std::uint32_t>(scene.input.cameras[1].pixels.size());
        scene.input.cameras[1].pixels.push_back(px[1]);
        Track track;
        track.observations.push_back(Observation{0, kp0});
        track.observations.push_back(Observation{1, kp1});
        track.observations.push_back(
            Observation{static_cast<std::int32_t>(extra), kp_extra});
        scene.input.tracks.push_back(track);
        scene.true_points.push_back(point);
        scene.track_to_point.push_back(scene.true_points.size() - 1);
        ++placed;
    }
    EXPECT_EQ(placed, n_points);
    scene.input.cameras.push_back(extra_camera);
    return scene;
}

TEST(StructureBuilder, EstimatedLensResectsFromSixCleanPoints) {
    std::size_t extra = 0;
    const GtScene scene = make_estimated_six_point_scene(42, extra);

    const BuilderResult result = build_incremental(scene.input, BuilderOptions{});
    for (std::size_t c = 0; c < extra; ++c) {
        EXPECT_TRUE(result.poses[c].has_value()) << "arc camera " << c;
    }
    ASSERT_TRUE(result.poses[extra].has_value())
        << "an estimated-lens camera with 6 clean triangulated points must register";
    const AlignmentReport report = evaluate(scene, result);
    std::printf("[structure_builder] 6-clean-point estimated resection: worst rot = %.4f deg, "
                "worst centre = %.4f\n",
                report.worst_rotation_deg, report.worst_centre);
    EXPECT_LT(report.worst_rotation_deg, 1.0);
    EXPECT_LT(report.worst_centre, 0.03 * kArcRadius);
}

// An explicit caller minimum wins for an estimated-lens sensor too: with the
// calibrated minimum left at its default (12) the sensor uses the 6-point
// estimated default, but a caller asking for 20 (or 8) keeps a 6-point camera
// out; a 5-point camera is rejected by the default 6 and registers when the
// caller explicitly asks for 5.
TEST(StructureBuilder, EstimatedLensHonoursTheCallersMinimum) {
    std::size_t extra = 0;
    const GtScene scene = make_estimated_six_point_scene(43, extra);

    BuilderOptions strict;
    strict.min_resection_points = 20;
    EXPECT_FALSE(build_incremental(scene.input, strict).poses[extra].has_value())
        << "a caller minimum of 20 must not be lowered to 6 for an estimated lens";

    BuilderOptions middle;
    middle.min_resection_points = 8;
    EXPECT_FALSE(build_incremental(scene.input, middle).poses[extra].has_value())
        << "an explicit caller minimum between the estimated default and 12 binds";

    std::size_t extra_five = 0;
    const GtScene five_scene = make_estimated_six_point_scene(44, extra_five, 5);
    EXPECT_FALSE(build_incremental(five_scene.input, BuilderOptions{}).poses[extra_five].has_value())
        << "the estimated-lens default is 6, so 5 clean points are not enough";

    BuilderOptions explicit_five;
    explicit_five.min_resection_points = 5;
    EXPECT_TRUE(build_incremental(five_scene.input, explicit_five).poses[extra_five].has_value())
        << "an explicit caller minimum of 5 wins over the estimated-lens default of 6";
}

TEST(StructureBuilder, ContinuesFromInitialPoses) {
    const GtScene scene = make_arc_scene(4, 0.5);

    const BuilderResult full = build_incremental(scene.input, BuilderOptions{});
    ASSERT_EQ(full.registered, scene.input.cameras.size());

    // Rerun with the first 6 cameras' poses and the points of the tracks those
    // cameras observe as the initial state.
    BuilderInput continued = scene.input;
    for (std::size_t c = 0; c < 6; ++c) {
        ASSERT_TRUE(full.poses[c].has_value());
        continued.cameras[c].initial_pose = full.poses[c];
    }
    for (std::size_t t = 0; t < continued.tracks.size(); ++t) {
        continued.tracks[t].point = full.points[t];
    }

    const BuilderResult restart = build_incremental(continued, BuilderOptions{});
    EXPECT_EQ(restart.registered, scene.input.cameras.size());
    for (std::size_t c = 0; c < 6; ++c) {
        EXPECT_TRUE(restart.poses[c].has_value());
    }

    // The 6 seeded cameras must barely move relative to the scene size.
    const double scale = kArcRadius;
    for (std::size_t c = 0; c < 6; ++c) {
        const Eigen::Vector3d before = camera_centre(*full.poses[c]);
        const Eigen::Vector3d after = camera_centre(*restart.poses[c]);
        EXPECT_LT((after - before).norm(), 1e-3 * scale) << "camera " << c;
    }
}

TEST(StructureBuilder, Deterministic) {
    const GtScene scene = make_arc_scene(5, 0.5);

    const BuilderResult first = build_incremental(scene.input, BuilderOptions{});
    const BuilderResult second = build_incremental(scene.input, BuilderOptions{});

    ASSERT_EQ(first.poses.size(), second.poses.size());
    ASSERT_EQ(first.points.size(), second.points.size());
    EXPECT_EQ(first.registered, second.registered);
    for (std::size_t c = 0; c < first.poses.size(); ++c) {
        ASSERT_EQ(first.poses[c].has_value(), second.poses[c].has_value());
        if (first.poses[c].has_value()) {
            EXPECT_TRUE(first.poses[c]->R == second.poses[c]->R) << "camera " << c;
            EXPECT_TRUE(first.poses[c]->t == second.poses[c]->t) << "camera " << c;
        }
    }
    for (std::size_t t = 0; t < first.points.size(); ++t) {
        ASSERT_EQ(first.points[t].has_value(), second.points[t].has_value());
        if (first.points[t].has_value()) {
            EXPECT_TRUE(*first.points[t] == *second.points[t]) << "track " << t;
        }
    }
}

TEST(StructureBuilder, Cancellation) {
    const GtScene scene = make_arc_scene(6, 0.5);

    std::size_t calls = 0;
    const auto cancelled = [&calls]() {
        ++calls;
        return calls > 3;  // true after 3 registrations
    };
    EXPECT_THROW(build_incremental(scene.input, BuilderOptions{}, cancelled), Error);
}

TEST(StructureBuilder, MalformedInputThrows) {
    const GtScene scene = make_arc_scene(7, 0.5);

    {
        BuilderInput bad = scene.input;
        bad.tracks.front().observations.front().camera_id = 9999;
        EXPECT_THROW(build_incremental(bad, BuilderOptions{}), ValueError);
    }
    {
        BuilderInput bad = scene.input;
        bad.tracks.front().observations.front().keypoint_index = 100000;
        EXPECT_THROW(build_incremental(bad, BuilderOptions{}), ValueError);
    }
}

// ---------------------------------------------------------------------------
// Self-calibration on a synthetic nadir block
// ---------------------------------------------------------------------------

/// The refined calibration the builder reported for `sensor_id`, or nullopt.
std::optional<Calibration> refined_for(const BuilderResult& result, std::int32_t sensor_id) {
    for (const auto& [id, calibration] : result.refined_calibrations) {
        if (id == sensor_id) {
            return calibration;
        }
    }
    return std::nullopt;
}

/// Fit a similarity from the reconstruction to the truth and report the worst
/// camera-centre error and the worst height (z) error. The truth cameras sit on
/// a near-planar flight surface (a small per-camera height variation about
/// kNadirFlightHeight), so a correct reconstruction maps them onto that surface;
/// a bent block scatters in z. The similarity is fitted from the reconstructed
/// POINTS (which carry ground relief, so it is well conditioned) when there are
/// enough of them, falling back to the camera centres otherwise.
struct NadirReport {
    double worst_centre = 0.0;
    double worst_height = 0.0;
    std::size_t registered = 0;
};

NadirReport evaluate_nadir(const GtScene& scene, const BuilderResult& result) {
    std::vector<Eigen::Vector3d> recon, truth;
    for (std::size_t c = 0; c < result.poses.size(); ++c) {
        if (result.poses[c].has_value()) {
            recon.push_back(camera_centre(*result.poses[c]));
            truth.push_back(scene.true_centres[c]);
        }
    }
    NadirReport report;
    report.registered = recon.size();
    if (recon.size() < 3) {
        return report;
    }

    std::vector<Eigen::Vector3d> recon_points, truth_points;
    for (std::size_t t = 0; t < result.points.size(); ++t) {
        if (!result.points[t].has_value()) {
            continue;
        }
        recon_points.push_back(*result.points[t]);
        truth_points.push_back(scene.true_points[scene.track_to_point[t]]);
    }
    const Similarity sim = recon_points.size() >= 20 ? umeyama(recon_points, truth_points)
                                                     : umeyama(recon, truth);
    for (std::size_t k = 0; k < recon.size(); ++k) {
        const Eigen::Vector3d aligned = sim.scale * sim.R * recon[k] + sim.t;
        report.worst_centre = std::max(report.worst_centre, (aligned - truth[k]).norm());
        report.worst_height =
            std::max(report.worst_height, std::abs(aligned.z() - truth[k].z()));
    }
    return report;
}

TEST(StructureBuilder, SelfCalibrationRecoversLensOnNadirBlock) {
    // A 5x5 nadir block (25 cameras, one sensor) over strongly undulating, tilted
    // terrain (a ~4x depth range) with per-camera altitude, tilt and roll
    // variation, and a true lens 5% longer than the seed with strong radial
    // distortion (k1 = -0.2, k2 = 0.05). The builder is handed the wrong seed
    // (f = 600, no distortion) on every camera.
    //
    // The schedule is set explicitly so the test does not depend on the defaults:
    // f and k1 free from 8 cameras, the full set from 10. The full set is needed
    // here because the true lens carries k2, and freeing only k1 would make it
    // absorb the unmodelled k2. Freeing early keeps the structure from bending
    // far before the lens is corrected, which is the regime the real fix targets.
    const GtScene scene = make_nadir_block(101, 0.2, /*grid=*/5, /*n_points=*/300);
    BuilderOptions options;
    options.fit_intrinsics = true;
    options.min_cameras_for_intrinsics = 8;
    options.full_intrinsics_cameras = 10;

    const BuilderResult result = build_incremental(scene.input, options);

    EXPECT_EQ(result.registered, scene.input.cameras.size());
    EXPECT_LT(result.final_rms_px, 0.5) << "RMS " << result.final_rms_px << " px";

    const std::optional<Calibration> refined = refined_for(result, 0);
    ASSERT_TRUE(refined.has_value()) << "the sensor must have been self-calibrated";
    std::printf("[structure_builder] nadir self-cal: f=%.3f (truth %.1f) k1=%.4f (truth %.2f) "
                "rms=%.4f\n",
                refined->f, kNadirTrueF, refined->k1, kNadirTrueK1, result.final_rms_px);

    // f within 0.5% of truth.
    EXPECT_NEAR(refined->f, kNadirTrueF, 0.005 * kNadirTrueF)
        << "f = " << refined->f << " (truth " << kNadirTrueF << ")";
    // k1 within 0.01 of truth.
    EXPECT_NEAR(refined->k1, kNadirTrueK1, 0.01) << "k1 = " << refined->k1;

    // The block is not bent: after a similarity fit every camera centre lands
    // near its truth position, and the heights stay on the flight surface. The
    // real bug scattered camera heights by tens of metres; a recovered lens
    // keeps them within a small fraction of the flight height.
    const NadirReport report = evaluate_nadir(scene, result);
    std::printf("[structure_builder] nadir self-cal: worst centre = %.4f, worst height = %.4f "
                "(flight height %.1f)\n",
                report.worst_centre, report.worst_height, kNadirFlightHeight);
    EXPECT_LT(report.worst_centre, 0.02 * kNadirGroundHalf)
        << "worst centre error " << report.worst_centre;
    EXPECT_LT(report.worst_height, 0.05 * kNadirFlightHeight)
        << "worst height deviation " << report.worst_height;
}

TEST(StructureBuilder, SelfCalibrationRespectsFixedParams) {
    // The sensor holds f fixed. Seed f at its TRUE value (so holding it is
    // consistent) with zero distortion, and let k1 refine: f must come back
    // exactly at the seed while k1 moves off zero toward the truth.
    GtScene scene = make_nadir_block(102, 0.2, /*grid=*/5, /*n_points=*/300);
    for (BuilderCamera& camera : scene.input.cameras) {
        camera.calibration.f = kNadirTrueF;  // the seed f is correct here
    }
    scene.input.sensors.push_back(BuilderSensor{0, {"f"}});
    BuilderOptions options;
    options.fit_intrinsics = true;
    options.min_cameras_for_intrinsics = 8;
    options.full_intrinsics_cameras = 1000;  // only f and k1 free

    const BuilderResult result = build_incremental(scene.input, options);
    EXPECT_EQ(result.registered, scene.input.cameras.size());

    const std::optional<Calibration> refined = refined_for(result, 0);
    ASSERT_TRUE(refined.has_value()) << "the sensor must have been self-calibrated";
    std::printf("[structure_builder] nadir fixed f: f=%.3f (seed %.1f) k1=%.4f (truth %.2f)\n",
                refined->f, kNadirTrueF, refined->k1, kNadirTrueK1);
    // f was held: it comes back exactly at the seed.
    EXPECT_EQ(refined->f, kNadirTrueF);
    // k1 was free: it moved off zero toward the truth.
    EXPECT_NE(refined->k1, 0.0);
}

TEST(StructureBuilder, FitIntrinsicsFalseKeepsLens) {
    // With self-calibration off the builder must reproduce the old fixed-lens
    // behaviour: no sensor is refined and every calibration stays at its seed.
    const GtScene scene = make_nadir_block(103, 0.2, /*grid=*/5, /*n_points=*/300);
    BuilderOptions options;
    options.fit_intrinsics = false;

    const BuilderResult result = build_incremental(scene.input, options);
    EXPECT_EQ(result.registered, scene.input.cameras.size());
    EXPECT_TRUE(result.refined_calibrations.empty())
        << "no sensor may be refined when fit_intrinsics is false";
}

TEST(StructureBuilder, EstimatedFocalIsRefinedWithFitIntrinsicsOff) {
    // A sensor marked as having an estimated focal (the AddPhotos fallback) is
    // refined even with the user option off: a guess must not be held fixed.
    const GtScene scene = make_nadir_block(104, 0.2, /*grid=*/5, /*n_points=*/300);
    BuilderInput input = scene.input;
    input.sensors.push_back(BuilderSensor{0, {}, true});
    BuilderOptions options;
    options.fit_intrinsics = false;
    options.min_cameras_for_intrinsics = 8;
    options.full_intrinsics_cameras = 10;

    const BuilderResult result = build_incremental(input, options);
    EXPECT_EQ(result.registered, input.cameras.size());
    const std::optional<Calibration> refined = refined_for(result, 0);
    ASSERT_TRUE(refined.has_value()) << "an estimated seed lens must be self-calibrated";
    EXPECT_NEAR(refined->f, kNadirTrueF, 0.02 * kNadirTrueF)
        << "f = " << refined->f << " (truth " << kNadirTrueF << ")";
}

TEST(StructureBuilder, WrongFocalPriorStillRegistersStraightStrip) {
    // A single straight flight line of 20 cameras with 60% forward overlap and
    // a sensor whose focal is only a guess. A seed 40% too long must not starve
    // the sequential chain: every camera registers, at least as many as with
    // the correct seed.
    constexpr double kTrueF = 630.0;
    constexpr int kCameras = 20;
    GtScene correct = make_nadir_strip(201, 0.3, kCameras, 0.6, kTrueF, kTrueF, 1500);
    GtScene wrong = make_nadir_strip(201, 0.3, kCameras, 0.6, kTrueF, 1.4 * kTrueF, 1500);
    BuilderInput correct_input = correct.input;
    BuilderInput wrong_input = wrong.input;
    correct_input.sensors.push_back(BuilderSensor{0, {}, true});
    wrong_input.sensors.push_back(BuilderSensor{0, {}, true});
    const BuilderOptions options;

    const BuilderResult correct_result = build_incremental(correct_input, options);
    const BuilderResult wrong_result = build_incremental(wrong_input, options);
    std::printf("[structure_builder] strip: correct prior %zu/%d (rms %.4f), "
                "40%% wrong prior %zu/%d (rms %.4f)\n",
                correct_result.registered, kCameras, correct_result.final_rms_px,
                wrong_result.registered, kCameras, wrong_result.final_rms_px);
    EXPECT_EQ(correct_result.registered, static_cast<std::size_t>(kCameras))
        << "the correct prior must register the whole strip";
    EXPECT_GE(wrong_result.registered, correct_result.registered)
        << "a 40% wrong focal prior must not register fewer cameras than the correct one";
}

TEST(StructureBuilder, EstimatedLensIsRefinedFromThreeCameras) {
    // A sparse 3x3 nadir block has nine cameras, fewer than the calibrated
    // ten-camera gate. An estimated lens must be freed from three cameras
    // instead of waiting for ten, which a sparse block may never reach.
    const GtScene scene = make_nadir_block(105, 0.2, /*grid=*/3, /*n_points=*/300);
    BuilderInput input = scene.input;
    input.sensors.push_back(BuilderSensor{0, {}, true});
    // Fewer than eight verified pair incidences per estimated camera makes
    // the block sparse; each pair touches two cameras.
    std::sort(input.matches.begin(), input.matches.end(),
              [](const PairMatches& a, const PairMatches& b) {
                  if (a.matches.size() != b.matches.size()) {
                      return a.matches.size() > b.matches.size();
                  }
                  if (a.camera_a != b.camera_a) return a.camera_a < b.camera_a;
                  return a.camera_b < b.camera_b;
              });
    if (input.matches.size() > 8) input.matches.resize(8);
    ASSERT_TRUE(estimated_lens_graph_is_sparse(2U * input.matches.size(),
                                               input.cameras.size()));
    BuilderOptions options;
    ASSERT_EQ(options.min_cameras_for_intrinsics, 10U);
    const BuilderResult result = build_incremental(input, options);
    EXPECT_EQ(result.registered, input.cameras.size());
    const std::optional<Calibration> refined = refined_for(result, 0);
    ASSERT_TRUE(refined.has_value())
        << "an estimated lens must be refined once three cameras are registered";
}

// The shared sparse predicate boundary: nine fully connected estimated
// cameras average exactly eight verified pair incidences per camera, which is
// dense (the ten-camera self-calibration gate stays), while one pair fewer is
// sparse and frees the estimated lens from three cameras. MatchPhotos uses the
// same predicate for its tight re-verify switch.
TEST(StructureBuilder, SharedSparseBoundaryControlsEarlySelfCalibration) {
    const GtScene scene = make_arc_scene(31, 0.5, /*n_cameras=*/9, /*arc_deg=*/60.0,
                                         /*n_points=*/600);
    BuilderInput dense = scene.input;
    for (BuilderCamera& camera : dense.cameras) {
        camera.sensor_id = 0;
        camera.calibration.f *= 1.1;  // a wrong seed the refinement must move
    }
    dense.sensors.push_back(BuilderSensor{0, {}, true});
    ASSERT_EQ(dense.matches.size(), 36U);
    ASSERT_FALSE(estimated_lens_graph_is_sparse(2U * dense.matches.size(),
                                                dense.cameras.size()));
    const BuilderOptions options;
    const BuilderResult dense_result = build_incremental(dense, options);
    EXPECT_EQ(dense_result.registered, dense.cameras.size());
    EXPECT_FALSE(refined_for(dense_result, 0).has_value())
        << "a dense block must keep the ten-camera self-calibration gate";

    BuilderInput sparse = dense;
    sparse.matches.pop_back();
    ASSERT_TRUE(estimated_lens_graph_is_sparse(2U * sparse.matches.size(),
                                               sparse.cameras.size()));
    const BuilderResult sparse_result = build_incremental(sparse, options);
    EXPECT_EQ(sparse_result.registered, sparse.cameras.size());
    EXPECT_TRUE(refined_for(sparse_result, 0).has_value())
        << "a sparse block must free the estimated lens from three cameras";
}

// A 4-camera scene for the estimated-lens outlier cleanup: cameras 0 and 1 are
// the initial pair; camera 2 sees a clean set A and a second set B through
// deliberately wrong pixels; camera 3 sees only B validly. Camera 2 registers
// first (it sees A and B). Without dropping its outlier observations, the point
// filter discards every B track because camera 2's observation is grossly
// wrong, and camera 3 is left with no triangulated point. Dropping the outliers
// keeps B and camera 3 registers.
GtScene make_outlier_resection_scene() {
    GtScene scene;
    Calibration cal;
    cal.type = CameraType::Frame;
    cal.width = kStripWidth;
    cal.height = kStripHeight;
    cal.f = 630.0;
    scene.cal = cal;
    std::mt19937 rng(207);
    const double flight_height = 30.0;
    const std::vector<Eigen::Vector3d> centres = {
        Eigen::Vector3d(0.0, 0.0, flight_height),
        Eigen::Vector3d(12.0, 0.0, flight_height + 0.5),
        Eigen::Vector3d(6.0, 0.0, flight_height - 0.5),
        Eigen::Vector3d(7.0, 0.0, flight_height + 0.8)};
    for (const Eigen::Vector3d& centre : centres) {
        scene.true_centres.push_back(centre);
        const Eigen::Vector3d target(centre.x(), centre.y(), 0.0);
        const Eigen::Vector3d forward = (target - centre).normalized();
        const Eigen::Vector3d right = forward.cross(Eigen::Vector3d::UnitY()).normalized();
        const Eigen::Vector3d up = right.cross(forward);
        Eigen::Matrix3d R_wc;  // columns: right, down, forward
        R_wc.col(0) = right;
        R_wc.col(1) = -up;
        R_wc.col(2) = forward;
        AbsolutePose pose;
        pose.R = R_wc.transpose();
        pose.t = -pose.R * centre;
        scene.true_poses.push_back(pose);
    }
    const auto relief = [](double x, double y) {
        return 1.5 * std::sin(0.15 * x) * std::cos(0.2 * y) + 0.8 * std::sin(0.25 * y);
    };
    const auto draw_points = [&](int count, std::vector<Eigen::Vector3d>& out) {
        for (int i = 0; i < count; ++i) {
            const double x = rng::uniform_real(rng, -5.0, 17.0);
            const double y = rng::uniform_real(rng, -10.0, 10.0);
            out.push_back(Eigen::Vector3d(x, y, relief(x, y)));
        }
    };
    std::vector<Eigen::Vector3d> points_a, points_b;
    draw_points(250, points_a);
    draw_points(60, points_b);
    const std::size_t na = points_a.size();
    scene.true_points.insert(scene.true_points.end(), points_a.begin(), points_a.end());
    scene.true_points.insert(scene.true_points.end(), points_b.begin(), points_b.end());

    const std::size_t total = scene.true_points.size();
    std::vector<BuilderCamera> cameras(4);
    for (int c = 0; c < 4; ++c) {
        cameras[static_cast<std::size_t>(c)].id = c;
        cameras[static_cast<std::size_t>(c)].sensor_id = 0;
        cameras[static_cast<std::size_t>(c)].calibration = scene.cal;
        cameras[static_cast<std::size_t>(c)].pixels.assign(total, Eigen::Vector2d(0.0, 0.0));
    }
    const auto project_ok = [&](int c, const Eigen::Vector3d& x, Eigen::Vector2d* px) {
        const AbsolutePose& pose = scene.true_poses[static_cast<std::size_t>(c)];
        const Eigen::Vector3d p_cam = pose.R * x + pose.t;
        if (!(p_cam.z() > 0.0)) return false;
        *px = cal.project(p_cam);
        return px->x() >= 0.0 && px->x() <= kStripWidth && px->y() >= 0.0 &&
               px->y() <= kStripHeight;
    };
    std::map<std::pair<std::int32_t, std::int32_t>, PairMatches> pairs;
    const auto add_matches = [&](int a, int b, std::uint32_t keypoint) {
        const std::pair<std::int32_t, std::int32_t> key(std::min(a, b), std::max(a, b));
        PairMatches& pair = pairs[key];
        pair.camera_a = key.first;
        pair.camera_b = key.second;
        pair.matches.push_back(KeypointMatch{keypoint, keypoint});
    };
    for (std::size_t p = 0; p < total; ++p) {
        const Eigen::Vector3d& x = scene.true_points[p];
        const bool is_a = p < na;
        const int third = is_a ? 2 : 3;
        Eigen::Vector2d px0, px1, px3;
        if (!project_ok(0, x, &px0) || !project_ok(1, x, &px1) ||
            !project_ok(third, x, &px3)) {
            continue;  // not seen by the three cameras this point belongs to
        }
        cameras[0].pixels[p] = px0;
        cameras[1].pixels[p] = px1;
        cameras[static_cast<std::size_t>(third)].pixels[p] = px3;
        Track track;
        track.observations.push_back(Observation{0, static_cast<std::uint32_t>(p)});
        track.observations.push_back(Observation{1, static_cast<std::uint32_t>(p)});
        if (is_a) {
            track.observations.push_back(Observation{2, static_cast<std::uint32_t>(p)});
            add_matches(0, 1, static_cast<std::uint32_t>(p));
            add_matches(0, 2, static_cast<std::uint32_t>(p));
            add_matches(1, 2, static_cast<std::uint32_t>(p));
        } else {
            // Camera 2 sees this point through a deliberately wrong pixel, far
            // from its true projection so it can never be a RANSAC inlier.
            Eigen::Vector2d px2_true(0.0, 0.0);
            const bool cam2_sees = project_ok(2, x, &px2_true);
            Eigen::Vector2d wrong;
            for (int attempt = 0; attempt < 20; ++attempt) {
                const double wx = rng::uniform_real(rng, 0.0, kStripWidth);
                const double wy = rng::uniform_real(rng, 0.0, kStripHeight);
                wrong = Eigen::Vector2d(wx, wy);
                if (!cam2_sees || (wrong - px2_true).norm() > 150.0) break;
            }
            cameras[2].pixels[p] = wrong;
            track.observations.push_back(Observation{2, static_cast<std::uint32_t>(p)});
            track.observations.push_back(Observation{3, static_cast<std::uint32_t>(p)});
            add_matches(0, 1, static_cast<std::uint32_t>(p));
            add_matches(0, 3, static_cast<std::uint32_t>(p));
            add_matches(1, 3, static_cast<std::uint32_t>(p));
        }
        scene.track_to_point.push_back(p);
        scene.input.tracks.push_back(track);
    }
    for (auto& entry : pairs) {
        scene.input.matches.push_back(std::move(entry.second));
    }
    scene.input.cameras = std::move(cameras);
    return scene;
}

TEST(StructureBuilder, ResectedCameraOutlierObservationsDoNotPoisonTracks) {
    GtScene scene = make_outlier_resection_scene();
    BuilderInput input = scene.input;
    input.sensors.push_back(BuilderSensor{0, {}, true});
    const BuilderOptions options;
    const BuilderResult result = build_incremental(input, options);
    std::printf("[structure_builder] outlier resection: %zu/%zu registered, rms %.4f\n",
                result.registered, input.cameras.size(), result.final_rms_px);
    EXPECT_EQ(result.registered, input.cameras.size())
        << "the camera behind the outlier-observing camera must still register";
}

// ---------------------------------------------------------------------------
// Local bundle adjustment, post-BA filters, retriangulation
// ---------------------------------------------------------------------------

/// Bit-for-bit equality of two builds (poses, points, counters).
void expect_identical(const BuilderResult& a, const BuilderResult& b) {
    ASSERT_EQ(a.poses.size(), b.poses.size());
    ASSERT_EQ(a.points.size(), b.points.size());
    EXPECT_EQ(a.registered, b.registered);
    EXPECT_EQ(a.final_rms_px, b.final_rms_px);
    for (std::size_t c = 0; c < a.poses.size(); ++c) {
        ASSERT_EQ(a.poses[c].has_value(), b.poses[c].has_value());
        if (a.poses[c].has_value()) {
            EXPECT_TRUE(a.poses[c]->R == b.poses[c]->R) << "camera " << c;
            EXPECT_TRUE(a.poses[c]->t == b.poses[c]->t) << "camera " << c;
        }
    }
    for (std::size_t t = 0; t < a.points.size(); ++t) {
        ASSERT_EQ(a.points[t].has_value(), b.points[t].has_value());
        if (a.points[t].has_value()) {
            EXPECT_TRUE(*a.points[t] == *b.points[t]) << "track " << t;
        }
    }
}

/// Reprojection error of observation (camera index == id in the arc scene).
double observation_error(const GtScene& scene, const BuilderResult& result, const Track& track,
                         const Observation& o, std::size_t t) {
    const std::size_t c = static_cast<std::size_t>(o.camera_id);
    (void)track;
    const AbsolutePose& pose = *result.poses[c];
    const Eigen::Vector3d p_cam = pose.R * *result.points[t] + pose.t;
    const Eigen::Vector2d px = scene.cal.project(p_cam);
    return (px - scene.input.cameras[c].pixels[o.keypoint_index]).norm();
}

/// Median reprojection error over every observation of every triangulated track
/// seen by a registered camera.
double median_reprojection(const GtScene& scene, const BuilderResult& result) {
    std::vector<double> errors;
    for (std::size_t t = 0; t < scene.input.tracks.size(); ++t) {
        if (!result.points[t].has_value()) {
            continue;
        }
        for (const Observation& o : scene.input.tracks[t].observations) {
            if (result.poses[static_cast<std::size_t>(o.camera_id)].has_value()) {
                errors.push_back(observation_error(scene, result, scene.input.tracks[t], o, t));
            }
        }
    }
    if (errors.empty()) {
        return 0.0;
    }
    std::sort(errors.begin(), errors.end());
    return errors[errors.size() / 2];
}

std::size_t point_total(const BuilderResult& result) {
    std::size_t n = 0;
    for (const std::optional<Eigen::Vector3d>& p : result.points) {
        n += p.has_value() ? std::size_t{1} : std::size_t{0};
    }
    return n;
}

struct CorruptedObservation {
    std::size_t track = 0;
    std::int32_t camera_id = -1;
    std::uint32_t keypoint = 0;
};

/// Displace ~`one_in` observations by 15-40 px in a random direction. Returns the
/// corrupted observations of tracks that have exactly one and at least
/// `min_obs` observations.
std::vector<CorruptedObservation> corrupt_observations(GtScene& scene, std::uint32_t seed,
                                                       std::uint32_t one_in, std::size_t min_obs) {
    std::mt19937 g(seed);
    std::vector<CorruptedObservation> single;
    for (std::size_t t = 0; t < scene.input.tracks.size(); ++t) {
        std::vector<CorruptedObservation> here;
        for (const Observation& o : scene.input.tracks[t].observations) {
            if ((g() % one_in) != 0) {
                continue;
            }
            const double magnitude = rng::uniform_real(g, 15.0, 40.0);
            const double angle = rng::uniform_real(g, 0.0, 6.283185307179586);
            BuilderCamera& cam = scene.input.cameras[static_cast<std::size_t>(o.camera_id)];
            cam.pixels[o.keypoint_index] +=
                Eigen::Vector2d(magnitude * std::cos(angle), magnitude * std::sin(angle));
            here.push_back(CorruptedObservation{t, o.camera_id, o.keypoint_index});
        }
        if (here.size() == 1 && scene.input.tracks[t].observations.size() >= min_obs) {
            single.push_back(here.front());
        }
    }
    return single;
}

TEST(StructureBuilder, LocalBaIsInertOnSmallModels) {
    // A model below global_ba_small_model keeps today's global schedule whether
    // or not local BA is enabled, even with a tiny window and point cap.
    const GtScene scene = make_arc_scene(11, 0.5);
    const BuilderOptions base;
    BuilderOptions local;
    local.local_ba = true;
    local.local_ba_window = 4;
    local.max_global_ba_points = 10;

    const BuilderResult a = build_incremental(scene.input, base);
    const BuilderResult b = build_incremental(scene.input, local);
    EXPECT_EQ(a.local_ba_runs, 0u);
    EXPECT_EQ(b.local_ba_runs, 0u);
    EXPECT_EQ(a.global_ba_runs, b.global_ba_runs);
    expect_identical(a, b);
}

TEST(StructureBuilder, FiltersOffByDefault) {
    // The post-BA filters are opt-in: the default build drops nothing.
    const GtScene scene = make_arc_scene(12, 0.5);
    const BuilderResult result = build_incremental(scene.input, BuilderOptions{});
    EXPECT_EQ(result.observations_dropped, 0u);
    EXPECT_EQ(result.tracks_pruned, 0u);
    EXPECT_EQ(result.tracks_retriangulated, 0u);
}

TEST(StructureBuilder, LocalBaMatchesGlobalOnSmall) {
    // 40 cameras: the model is "small" for the schedule only because we lower the
    // threshold, so the local-window path runs between the global solves. The
    // result must converge to the all-global schedule's error.
    const GtScene scene = make_arc_scene(13, 0.5, /*n_cameras=*/40, /*arc_deg=*/60.0,
                                         /*n_points=*/400);
    const BuilderOptions global_options;
    BuilderOptions local_options;
    local_options.local_ba = true;
    local_options.global_ba_small_model = 12;
    local_options.local_ba_window = 8;

    const BuilderResult global = build_incremental(scene.input, global_options);
    const BuilderResult local = build_incremental(scene.input, local_options);
    std::printf("[structure_builder] 40 cams: global rms=%.4f (%zu global BAs), local rms=%.4f "
                "(%zu local, %zu global BAs)\n",
                global.final_rms_px, global.global_ba_runs, local.final_rms_px,
                local.local_ba_runs, local.global_ba_runs);
    EXPECT_GT(local.local_ba_runs, 0u);
    EXPECT_LT(local.global_ba_runs, global.global_ba_runs);
    EXPECT_EQ(global.registered, scene.input.cameras.size());
    EXPECT_EQ(local.registered, scene.input.cameras.size());
    EXPECT_LE(local.final_rms_px, global.final_rms_px * 1.05 + 1e-3);

    // Geometry: the local schedule is as accurate as the global one (the dense
    // 40-camera arc is itself looser than the 12-camera one, so compare, do not
    // reuse the 12-camera bounds).
    const AlignmentReport global_report = evaluate(scene, global);
    const AlignmentReport local_report = evaluate(scene, local);
    std::printf("[structure_builder] 40 cams: worst rot global %.4f local %.4f deg, worst centre "
                "global %.4f local %.4f\n",
                global_report.worst_rotation_deg, local_report.worst_rotation_deg,
                global_report.worst_centre, local_report.worst_centre);
    EXPECT_LE(local_report.worst_rotation_deg, global_report.worst_rotation_deg * 1.05 + 0.005);
    EXPECT_LE(local_report.worst_centre, global_report.worst_centre * 1.05 + 0.002);
}

TEST(StructureBuilder, FiltersReduceError) {
    GtScene scene = make_arc_scene(14, 0.5);
    corrupt_observations(scene, 777, 33, 3);

    const BuilderOptions off;
    BuilderOptions on;
    on.post_ba_filters = true;
    const BuilderResult before = build_incremental(scene.input, off);
    const BuilderResult after = build_incremental(scene.input, on);

    const double median_before = median_reprojection(scene, before);
    const double median_after = median_reprojection(scene, after);
    std::printf("[structure_builder] median reprojection: filters off %.4f, on %.4f "
                "(dropped %zu observations)\n",
                median_before, median_after, after.observations_dropped);
    EXPECT_GT(after.observations_dropped, 0u);
    EXPECT_LE(median_after, median_before * 1.05);
    EXPECT_LE(after.final_rms_px, before.final_rms_px * 1.05 + 1e-3);
    EXPECT_EQ(after.registered, scene.input.cameras.size());
}

TEST(StructureBuilder, Retriangulates) {
    GtScene scene = make_arc_scene(15, 0.5);
    const std::vector<CorruptedObservation> single = corrupt_observations(scene, 4321, 40, 5);

    const BuilderOptions off;
    BuilderOptions on;
    on.post_ba_filters = true;
    const BuilderResult before = build_incremental(scene.input, off);
    const BuilderResult after = build_incremental(scene.input, on);

    // Tracks that failed without the filters (one bad observation among >= 5)
    // and how many the retriangulation brought back.
    std::vector<CorruptedObservation> failed;
    for (const CorruptedObservation& c : single) {
        if (!before.points[c.track].has_value()) {
            failed.push_back(c);
        }
    }
    std::size_t recovered = 0;
    double clean_error_sum = 0.0;
    std::size_t clean_error_count = 0;
    for (const CorruptedObservation& c : failed) {
        if (!after.points[c.track].has_value()) {
            continue;
        }
        ++recovered;
        for (const Observation& o : scene.input.tracks[c.track].observations) {
            if (o.camera_id == c.camera_id && o.keypoint_index == c.keypoint) {
                continue;
            }
            clean_error_sum += observation_error(scene, after, scene.input.tracks[c.track], o,
                                                 c.track);
            ++clean_error_count;
        }
    }
    std::printf("[structure_builder] retriangulation: %zu of %zu failed tracks recovered "
                "(%zu retriangulated in total)\n",
                recovered, failed.size(), after.tracks_retriangulated);
    ASSERT_GE(failed.size(), 10u);
    EXPECT_GE(recovered * 10, failed.size() * 9);
    ASSERT_GT(clean_error_count, 0u);
    EXPECT_LT(clean_error_sum / static_cast<double>(clean_error_count), 2.0);

    // With retriangulation off the same corrupted tracks are only pruned.
    BuilderOptions no_retri = on;
    no_retri.retriangulate = false;
    const BuilderResult pruned = build_incremental(scene.input, no_retri);
    EXPECT_EQ(pruned.tracks_retriangulated, 0u);
    EXPECT_LT(point_total(pruned), point_total(after));
}

TEST(StructureBuilder, ArcWithinM10Bounds) {
    // Every new option on: the arc keeps the bounds RecoversArcScene holds.
    const GtScene scene = make_arc_scene(1, 0.5);
    BuilderOptions options;
    options.local_ba = true;
    options.post_ba_filters = true;

    const BuilderResult result = build_incremental(scene.input, options);
    EXPECT_EQ(result.registered, scene.input.cameras.size());
    EXPECT_LT(result.final_rms_px, 0.8);

    const AlignmentReport report = evaluate(scene, result);
    std::printf("[structure_builder] arc with local BA + filters: worst rot = %.4f deg, "
                "worst centre = %.4f rms=%.4f\n",
                report.worst_rotation_deg, report.worst_centre, result.final_rms_px);
    EXPECT_LT(report.worst_rotation_deg, 0.1);
    EXPECT_LT(report.worst_centre, 0.005 * kArcRadius);
    const std::size_t total = scene.input.tracks.size();
    EXPECT_GE(report.aligned_points, total * 9 / 10) << report.aligned_points << " / " << total;
}

// TESTS

}  // namespace
}  // namespace alphashape::sfm
