// structure_builder.cpp -- incremental structure-from-motion.
//
// Technique (clean-room, from the literature only):
//   * N. Snavely, S. Seitz, R. Szeliski, "Photo Tourism: Exploring Photo
//     Collections in 3D" (SIGGRAPH 2006): pick an initial image pair, seed the
//     reconstruction with its relative pose and the triangulated shared points,
//     then repeatedly resect the next-best camera, triangulate the tracks it
//     extends, and refine with bundle adjustment.
//   * J. L. Schonberger & J.-M. Frahm, "Structure-from-Motion Revisited"
//     (CVPR 2016): the same loop stated modernly -- rank initial pairs and
//     require real parallax, register by number of visible triangulated points,
//     and filter observations by reprojection error and parallax between rounds.
//
// Pipeline (four stages):
//   0. Precompute one bearing per keypoint with Calibration::unproject.
//   1. If >= 2 cameras carry an initial_pose, continue: adopt those poses and
//      the tracks' initial points, then go straight to registration.
//   2. Otherwise choose the initial pair: rank verified pairs by match count,
//      keep the top `init_pair_candidates`, and for each run a two-view
//      essential-matrix RANSAC, triangulate its inliers and measure the median
//      parallax. Prefer the parallax-qualifying pair with the most inliers,
//      else the pair with the largest median parallax. Camera a becomes the
//      world origin (identity); camera b gets the relative pose.
//   3. Register cameras: resect the camera that sees the most triangulated
//      points, triangulate every newly-eligible track, run a global BA on the
//      documented schedule, then clear points with a bad observation.
//   4. Final global BA, final filter, report the RMS.
//
// Determinism. The same input yields the same output: Ceres runs with
// num_threads = 1 (TODO: revisit once throughput matters more than bit-stable
// results) and every iteration over a std container walks it in index order.
//
// Engineering constants, all OURS (none copied from any reference code): the
// thresholds and schedules live in BuilderOptions (structure_builder.hpp) with
// the defaults documented there. Local to this file:
//   * kBehindCameraErrorPx: the reprojection error charged when a Frame camera
//     sees a point at z <= 0 (the model cannot project it); large enough to be
//     filtered, matching the convention bundle_adjustment.cpp uses.
//   * kDegToRad / kRadToDeg: plain pi/180 conversions.

#include "common/algorithm/sfm/structure_builder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/sfm/bundle_adjustment.hpp"
#include "common/algorithm/sfm/essential.hpp"
#include "common/algorithm/sfm/estimated_lens_graph.hpp"
#include "common/algorithm/sfm/fundamental.hpp"
#include "common/algorithm/sfm/triangulation.hpp"

namespace alphashape::sfm {
namespace {

constexpr std::size_t kNoIndex = static_cast<std::size_t>(-1);
constexpr double kPi = 3.14159265358979323846;
constexpr double kBehindCameraErrorPx = 1.0e9;
/// Ours: the validated inlier reprojection RMS must stay within the per-observation
/// resection tolerance (resection_threshold_px); a pose whose inliers only
/// barely pass individually is not trusted as a camera registration.
constexpr double kMaxResectionRmsPx = 4.0;
/// Angular epipolar threshold for the fundamental-matrix check of a pair on an
/// estimated lens, the same model MatchPhotos uses for such a sensor (0.004 rad,
/// about 2 px at a 500 px focal).
constexpr double kFundamentalEpipolarThresholdRad = 0.004;
/// Ours: a bridged camera must reproduce at least this many matches (or half of
/// bridge_min_matches when that is larger) on each of at least two registered
/// pair geometries before it is accepted.
constexpr std::size_t kMinBridgeVerifiedMatches = 3;
/// Ours: a sensor needs at least this many triangulated observations over its
/// registered cameras before any intrinsic is freed, so a thin network cannot
/// trade structure against a lens it cannot observe.
constexpr std::size_t kMinIntrinsicObservations = 100;

double deg2rad(double d) { return d * kPi / 180.0; }

/// The working state of one build. Inputs are borrowed; everything else is
/// owned. Camera and track indices are positions in the input vectors.
struct Scene {
    const BuilderInput* in = nullptr;
    const BuilderOptions* opt = nullptr;

    std::size_t ncams = 0;
    std::size_t ntracks = 0;

    std::vector<std::int32_t> camera_id;                        ///< cam -> id
    std::vector<std::vector<Eigen::Vector3d>> bearings;         ///< cam -> kp bearings
    std::vector<std::vector<std::size_t>> cam_tracks;           ///< cam -> track indices
    std::vector<std::vector<std::pair<std::size_t, std::uint32_t>>> track_obs;  ///< track -> (cam, kp)

    // Self-calibration state. Cameras are grouped into sensor slots; every
    // camera of one slot shares one working calibration in bundle adjustment.
    std::vector<std::size_t> cam_sensor;   ///< cam -> sensor slot
    std::vector<std::int32_t> sensor_id;   ///< slot -> input sensor id (>= 0) or -1 (own sensor)
    std::vector<Calibration> sensor_cal;   ///< slot -> working calibration
    std::vector<Calibration> sensor_initial;  ///< slot -> input calibration (guard reference)
    std::vector<std::array<bool, kCalibrationParamCount>> sensor_fixed;  ///< slot -> held terms
    std::vector<std::uint8_t> sensor_estimated;  ///< slot -> seed focal was a guess

    std::vector<std::uint8_t> registered;
    std::vector<std::uint8_t> failed;  ///< failed this round
    std::vector<AbsolutePose> pose;
    std::vector<std::optional<Eigen::Vector3d>> point;

    std::size_t index_a = kNoIndex, index_b = kNoIndex;  ///< gauge cameras

    /// Bridge registration: verified pairs by camera, and the relative pose found for
    /// each pair on first use (nullopt = no consistent geometry), keyed by (low, high).
    std::vector<std::vector<std::pair<std::size_t, const PairMatches*>>> pair_links;
    std::map<std::pair<std::size_t, std::size_t>, std::optional<std::pair<RelativePose, std::size_t>>>
        link_pose;
    std::vector<std::size_t> bridge_rejected_at;  ///< cam -> registered count at its last rejection

    std::vector<std::size_t> order;     ///< cameras in registration order (after the seed)
    std::vector<std::size_t> retri_at;  ///< track -> registered count at its last retriangulation try

    // Diagnostics copied into BuilderResult.
    std::size_t global_ba_runs = 0;
    std::size_t local_ba_runs = 0;
    std::size_t observations_dropped = 0;
    std::size_t tracks_pruned = 0;
    std::size_t tracks_retriangulated = 0;
    std::size_t filter_dropped_reproj = 0;    ///< cleared by filter_points: reprojection
    std::size_t filter_dropped_parallax = 0;  ///< cleared by filter_points: low parallax
    std::size_t resection_fail_logs = 0;      ///< cap on rejected-resection diagnostic lines
    std::vector<std::uint8_t> track_fail;     ///< diagnostics: last failure code per track
    /// True when the verified view graph around estimated-lens cameras is
    /// sparse, by the shared predicate in estimated_lens_graph.hpp: fewer than
    /// eight verified pair incidences per estimated camera on average (each
    /// pair touches two cameras). A sparse block cannot tolerate weak
    /// observations or a guessed lens held until ten cameras: the estimated-lens
    /// protections apply there, while a dense block keeps the calibrated
    /// schedule and track policy. MatchPhotos calls the same predicate.
    bool sparse_graph = false;
};

// --- helpers (definitions below) ---
std::map<std::int32_t, std::size_t> validate_input(const BuilderInput& in);
void init_scene(Scene& s, const std::map<std::int32_t, std::size_t>& id_to_index);
std::size_t registered_count(const Scene& s);
const Calibration& camera_calibration(const Scene& s, std::size_t cam);
double camera_f(const Scene& s, std::size_t cam);
void refresh_camera_bearings(Scene& s, std::size_t cam);
double reprojection_error_px(const Scene& s, std::size_t cam, std::uint32_t kp,
                             const Eigen::Vector3d& x);
void triangulate_track(Scene& s, std::size_t ti);
void triangulate_new_tracks(Scene& s);
void filter_points(Scene& s);
std::uint64_t mix_seed(std::uint64_t base, std::int32_t id_a, std::int32_t id_b);

struct BAIndex {
    BAProblem problem;
    std::vector<std::size_t> cam_ba;    ///< cam index -> ba index (kNoIndex if unregistered)
    std::vector<std::size_t> track_ba;  ///< track index -> ba index (kNoIndex if no point)
    std::vector<std::size_t> ba_to_cam;
    std::vector<std::size_t> ba_to_track;
    std::vector<std::size_t> ba_sensor;  ///< ba calibration index -> sensor slot
    std::vector<std::array<bool, kCalibrationParamCount>> ba_fit;  ///< per ba calibration
};
BAIndex build_ba(Scene& s);
void run_global_ba(Scene& s);
bool run_local_ba(Scene& s);
void apply_post_ba_filters(Scene& s);
std::size_t point_count(const Scene& s);
bool choose_initial_pair(Scene& s);
std::size_t resection_point_count(const Scene& s, std::size_t cam);
bool resect_camera(Scene& s, std::size_t cam);

// --- input validation and indexing ---

/// Map each camera id to its index in BuilderInput::cameras. Throws ValueError
/// on a duplicate or invalid id.
std::map<std::int32_t, std::size_t> validate_input(const BuilderInput& in) {
    std::map<std::int32_t, std::size_t> id_to_index;
    for (std::size_t i = 0; i < in.cameras.size(); ++i) {
        const std::int32_t id = in.cameras[i].id;
        if (id < 0) {
            throw ValueError("structure_builder: camera has a negative id");
        }
        if (!id_to_index.emplace(id, i).second) {
            throw ValueError("structure_builder: duplicate camera id '" + std::to_string(id) + "'");
        }
    }
    auto require_camera = [&](std::int32_t id) -> std::size_t {
        const auto it = id_to_index.find(id);
        if (it == id_to_index.end()) {
            throw ValueError("structure_builder: unknown camera id '" + std::to_string(id) + "'");
        }
        return it->second;
    };
    auto require_keypoint = [&](std::size_t cam_index, std::uint32_t kp) {
        if (static_cast<std::size_t>(kp) >= in.cameras[cam_index].pixels.size()) {
            throw ValueError("structure_builder: keypoint index " + std::to_string(kp) +
                             " out of range in camera '" +
                             std::to_string(in.cameras[cam_index].id) + "'");
        }
    };

    for (const PairMatches& pair : in.matches) {
        const std::size_t ia = require_camera(pair.camera_a);
        const std::size_t ib = require_camera(pair.camera_b);
        if (pair.camera_a >= pair.camera_b) {
            throw ValueError("structure_builder: pair matches require camera_a < camera_b");
        }
        for (const KeypointMatch& m : pair.matches) {
            require_keypoint(ia, m.index_a);
            require_keypoint(ib, m.index_b);
        }
    }
    for (const Track& track : in.tracks) {
        if (track.observations.size() < 2) {
            throw ValueError("structure_builder: a track has fewer than two observations");
        }
        for (const Observation& obs : track.observations) {
            const std::size_t cam_index = require_camera(obs.camera_id);
            require_keypoint(cam_index, obs.keypoint_index);
        }
    }
    return id_to_index;
}

/// Fill the Scene's index structures and bearings from validated input.
void init_scene(Scene& s, const std::map<std::int32_t, std::size_t>& id_to_index) {
    const BuilderInput& in = *s.in;
    s.ncams = in.cameras.size();
    s.ntracks = in.tracks.size();

    s.camera_id.resize(s.ncams);
    s.bearings.resize(s.ncams);
    s.cam_tracks.resize(s.ncams);

    // Group cameras into sensor slots. A camera with a non-negative sensor_id
    // shares its slot with every other camera of that sensor; a camera with a
    // negative id is its own slot (so its intrinsics stay fixed under the
    // minimum-camera gate). Slots are created in first-seen camera order, which
    // keeps the mapping deterministic.
    s.cam_sensor.assign(s.ncams, kNoIndex);
    std::map<std::int32_t, std::size_t> sensor_slot;
    for (std::size_t c = 0; c < s.ncams; ++c) {
        const BuilderCamera& cam = in.cameras[c];
        s.camera_id[c] = cam.id;
        if (cam.sensor_id >= 0) {
            const auto it = sensor_slot.find(cam.sensor_id);
            if (it != sensor_slot.end()) {
                s.cam_sensor[c] = it->second;
            } else {
                const std::size_t slot = s.sensor_id.size();
                sensor_slot.emplace(cam.sensor_id, slot);
                s.sensor_id.push_back(cam.sensor_id);
                s.sensor_cal.push_back(cam.calibration);
                s.sensor_initial.push_back(cam.calibration);
                s.sensor_fixed.emplace_back();
                s.sensor_estimated.push_back(0);
                s.cam_sensor[c] = slot;
            }
        } else {
            const std::size_t slot = s.sensor_id.size();
            s.sensor_id.push_back(-1);
            s.sensor_cal.push_back(cam.calibration);
            s.sensor_initial.push_back(cam.calibration);
            s.sensor_fixed.emplace_back();
            s.sensor_estimated.push_back(0);
            s.cam_sensor[c] = slot;
        }
        s.bearings[c].reserve(cam.pixels.size());
        for (const Eigen::Vector2d& px : cam.pixels) {
            s.bearings[c].push_back(cam.calibration.unproject(px));
        }
    }

    // Held coefficients per sensor, from the optional BuilderSensor metadata.
    for (const BuilderSensor& sensor : in.sensors) {
        const auto it = sensor_slot.find(sensor.id);
        if (it == sensor_slot.end()) {
            continue;  // a sensor no camera uses
        }
        std::array<bool, kCalibrationParamCount>& fixed = s.sensor_fixed[it->second];
        if (sensor.estimated_focal) {
            s.sensor_estimated[it->second] = 1;
        }
        for (const std::string& name : sensor.fixed_params) {
            for (int k = 0; k < kCalibrationParamCount; ++k) {
                if (name == kCalibrationParamNames[static_cast<std::size_t>(k)]) {
                    fixed[static_cast<std::size_t>(k)] = true;
                }
            }
        }
    }

    s.track_obs.resize(s.ntracks);
    for (std::size_t t = 0; t < s.ntracks; ++t) {
        for (const Observation& obs : in.tracks[t].observations) {
            const std::size_t c = id_to_index.at(obs.camera_id);
            s.track_obs[t].emplace_back(c, obs.keypoint_index);
            s.cam_tracks[c].push_back(t);
        }
    }
    // Deterministic iteration: sort each camera's track list by track index.
    for (std::vector<std::size_t>& list : s.cam_tracks) {
        std::sort(list.begin(), list.end());
    }

    s.registered.assign(s.ncams, 0);
    s.failed.assign(s.ncams, 0);
    s.pose.assign(s.ncams, AbsolutePose{});
    s.point.assign(s.ntracks, std::nullopt);
    s.track_fail.assign(s.ntracks, 0);
    // Sparsity is the same shared predicate MatchPhotos uses: verified pair
    // incidences on estimated-lens cameras, each pair contributing one per
    // estimated endpoint.
    std::vector<std::uint8_t> estimated_camera(s.ncams, 0);
    std::size_t estimated_cameras = 0;
    for (std::size_t c = 0; c < s.ncams; ++c) {
        if (s.cam_sensor[c] < s.sensor_estimated.size() &&
            s.sensor_estimated[s.cam_sensor[c]] != 0) {
            estimated_camera[c] = 1;
            ++estimated_cameras;
        }
    }
    std::size_t estimated_incidences = 0;
    for (const PairMatches& pair : in.matches) {
        const std::size_t ia = id_to_index.at(pair.camera_a);
        const std::size_t ib = id_to_index.at(pair.camera_b);
        estimated_incidences += estimated_camera[ia] != 0 ? 1U : 0U;
        estimated_incidences += estimated_camera[ib] != 0 ? 1U : 0U;
    }
    s.sparse_graph = estimated_lens_graph_is_sparse(estimated_incidences, estimated_cameras);
    for (std::size_t t = 0; t < s.ntracks; ++t) {
        s.point[t] = in.tracks[t].point;  // initial point if continuing
    }
}

std::size_t registered_count(const Scene& s) {
    std::size_t n = 0;
    for (std::uint8_t r : s.registered) {
        n += r != 0 ? 1 : 0;
    }
    return n;
}

/// The working calibration of a camera's sensor slot.
const Calibration& camera_calibration(const Scene& s, std::size_t cam) {
    return s.sensor_cal[s.cam_sensor[cam]];
}

double camera_f(const Scene& s, std::size_t cam) {
    const double f = camera_calibration(s, cam).f;
    return f > 0.0 ? f : 1.0;
}

/// Recompute one camera's keypoint bearings from its sensor's current working
/// calibration. Called after a self-calibration step changes the calibration,
/// so resection and triangulation never use bearings from a stale lens.
void refresh_camera_bearings(Scene& s, std::size_t cam) {
    const Calibration& cal = camera_calibration(s, cam);
    const std::vector<Eigen::Vector2d>& pixels = s.in->cameras[cam].pixels;
    std::vector<Eigen::Vector3d>& bearings = s.bearings[cam];
    bearings.resize(pixels.size());
    for (std::size_t k = 0; k < pixels.size(); ++k) {
        bearings[k] = cal.unproject(pixels[k]);
    }
}

/// Reprojection error in pixels of point x as seen by camera cam at keypoint kp.
double reprojection_error_px(const Scene& s, std::size_t cam, std::uint32_t kp,
                             const Eigen::Vector3d& x) {
    const Calibration& cal = camera_calibration(s, cam);
    const Eigen::Vector3d p_cam = s.pose[cam].R * x + s.pose[cam].t;
    if (cal.type == CameraType::Frame && !(p_cam.z() > 0.0)) {
        return kBehindCameraErrorPx;  // behind the image plane: unprojectable
    }
    Eigen::Vector2d px;
    if (!cal.try_project(p_cam, &px)) {
        return kBehindCameraErrorPx;  // e.g. a spherical point on the polar axis
    }
    return (px - s.in->cameras[cam].pixels[kp]).norm();
}

std::uint64_t mix_seed(std::uint64_t base, std::int32_t id_a, std::int32_t id_b) {
    std::uint64_t h = base;
    h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(id_a)) + 0x9e3779b97f4a7c15ULL +
         (h << 6) + (h >> 2);
    h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(id_b)) + 0x9e3779b97f4a7c15ULL +
         (h << 6) + (h >> 2);
    return h;
}

// --- triangulation ---

/// Triangulate track ti from its registered observations (>= 2). Writes
/// s.point[ti]; leaves it nullopt on failure. Uses min parallax from the
/// options and the max reprojection angle = max_reprojection_px / f (f = the
/// first registered observing camera's focal length).
void triangulate_track(Scene& s, std::size_t ti) {
    std::vector<AbsolutePose> poses;
    std::vector<Eigen::Vector3d> obs_bearings;
    double f = 0.0;
    for (const auto& [cam, kp] : s.track_obs[ti]) {
        if (s.registered[cam] == 0) {
            continue;
        }
        if (f == 0.0) {
            f = camera_f(s, cam);
        }
        poses.push_back(s.pose[cam]);
        obs_bearings.push_back(s.bearings[cam][kp]);
    }
    if (poses.size() < 2) {
        s.track_fail[ti] = 7;
        return;
    }
    TriangulationOptions options;
    options.min_parallax_rad = deg2rad(s.opt->triangulation_min_parallax_deg);
    options.max_angle_error_rad = s.opt->max_reprojection_px / f;
    TriangulationFailure failure = TriangulationFailure::None;
    s.point[ti] = triangulate_multiview(poses, obs_bearings, options, &failure);
    s.track_fail[ti] = s.point[ti].has_value()
                           ? std::uint8_t{0}
                           : static_cast<std::uint8_t>(static_cast<std::uint8_t>(failure) + 1);
}

/// Triangulate every track with >= 2 registered observations and no point yet.
void triangulate_new_tracks(Scene& s) {
    for (std::size_t ti = 0; ti < s.ntracks; ++ti) {
        if (s.point[ti].has_value()) {
            continue;
        }
        std::size_t registered_obs = 0;
        for (const auto& [cam, kp] : s.track_obs[ti]) {
            (void)kp;
            // Both arms are size_t: g++ rejects the int 1/0 mix with
            // -Wsign-conversion where clang accepts the usual arithmetic.
            registered_obs += s.registered[cam] != 0 ? std::size_t{1} : std::size_t{0};
        }
        if (registered_obs >= 2) {
            triangulate_track(s, ti);
        } else {
            s.track_fail[ti] = 7;
        }
    }
}

/// Drop any point that has a registered observation with reprojection error >
/// max_reprojection_px, or whose max parallax among registered cameras is below
/// the triangulation minimum. Clearing makes it eligible for retriangulation.
void filter_points(Scene& s) {
    const double min_parallax = deg2rad(s.opt->triangulation_min_parallax_deg);
    for (std::size_t ti = 0; ti < s.ntracks; ++ti) {
        if (!s.point[ti].has_value()) {
            continue;
        }
        const Eigen::Vector3d x = *s.point[ti];
        bool bad_reproj = false;
        std::vector<AbsolutePose> poses;
        for (const auto& [cam, kp] : s.track_obs[ti]) {
            if (s.registered[cam] == 0) {
                continue;
            }
            poses.push_back(s.pose[cam]);
            if (reprojection_error_px(s, cam, kp, x) > s.opt->max_reprojection_px) {
                bad_reproj = true;
            }
        }
        const bool bad_parallax = !bad_reproj && max_parallax(poses, x) < min_parallax;
        if (bad_reproj) {
            s.point[ti] = std::nullopt;
            s.track_fail[ti] = 5;
            ++s.filter_dropped_reproj;
        } else if (bad_parallax) {
            s.point[ti] = std::nullopt;
            s.track_fail[ti] = 6;
            ++s.filter_dropped_parallax;
        }
    }
}

// --- bundle adjustment ---

/// The free-coefficient mask for one sensor slot at the current reconstruction
/// size, or all-false when the sensor is not yet eligible. The schedule (ours,
/// from the incremental-SfM literature's practice of holding intrinsics until
/// the network is large enough):
///   * fewer than min_cameras_for_intrinsics registered cameras of the sensor,
///     or fewer than kMinIntrinsicObservations observations over them: nothing
///     free (the lens stays at its input value);
///   * from there up to full_intrinsics_cameras: only f and k1, the two
///     best-conditioned terms;
///   * at or above full_intrinsics_cameras: f, cx, cy, k1, k2, k3, p1, p2.
/// A coefficient the sensor holds in fixed_params is never freed.
std::array<bool, kCalibrationParamCount> intrinsic_free_mask(const Scene& s,
                                                             std::size_t slot) {
    std::array<bool, kCalibrationParamCount> mask = {};
    if (!s.opt->fit_intrinsics && s.sensor_estimated[slot] == 0) {
        return mask;
    }
    std::size_t cameras = 0;
    std::size_t observations = 0;
    for (std::size_t c = 0; c < s.ncams; ++c) {
        if (s.cam_sensor[c] != slot || s.registered[c] == 0) {
            continue;
        }
        ++cameras;
        for (std::size_t ti : s.cam_tracks[c]) {
            if (s.point[ti].has_value()) {
                ++observations;
            }
        }
    }
    const std::size_t min_cameras =
        s.sensor_estimated[slot] != 0 && s.sparse_graph
            ? s.opt->min_cameras_for_intrinsics_estimated
            : s.opt->min_cameras_for_intrinsics;
    if (cameras < min_cameras || observations < kMinIntrinsicObservations) {
        return mask;
    }
    // Packed order: f, cx, cy, b1, b2, k1, k2, k3, k4, p1, p2, p3, p4.
    constexpr std::size_t kF = 0, kCx = 1, kCy = 2, kK1 = 5, kK2 = 6, kK3 = 7, kP1 = 9,
                          kP2 = 10;
    mask[kF] = true;
    mask[kK1] = true;
    if (cameras >= s.opt->full_intrinsics_cameras) {
        mask[kCx] = true;
        mask[kCy] = true;
        mask[kK2] = true;
        mask[kK3] = true;
        mask[kP1] = true;
        mask[kP2] = true;
    }
    const std::array<bool, kCalibrationParamCount>& fixed = s.sensor_fixed[slot];
    for (int k = 0; k < kCalibrationParamCount; ++k) {
        const std::size_t kk = static_cast<std::size_t>(k);
        mask[kk] = mask[kk] && !fixed[kk];
    }
    return mask;
}

/// Populate a BAProblem from the registered cameras and triangulated tracks.
/// Index maps let the caller write results back. One calibration is created per
/// sensor slot that has a registered camera, shared by every camera of that
/// sensor, with the free mask from intrinsic_free_mask.
BAIndex build_ba(Scene& s) {
    BAIndex idx;
    idx.cam_ba.assign(s.ncams, kNoIndex);
    idx.track_ba.assign(s.ntracks, kNoIndex);

    std::vector<std::size_t> slot_ba(s.sensor_id.size(), kNoIndex);
    for (std::size_t c = 0; c < s.ncams; ++c) {
        if (s.registered[c] == 0) {
            continue;
        }
        const std::size_t slot = s.cam_sensor[c];
        if (slot_ba[slot] == kNoIndex) {
            slot_ba[slot] = idx.problem.calibrations.size();
            idx.problem.calibrations.push_back(s.sensor_cal[slot]);
            idx.ba_sensor.push_back(slot);
            idx.ba_fit.push_back(intrinsic_free_mask(s, slot));
        }
        idx.cam_ba[c] = idx.problem.poses.size();
        idx.ba_to_cam.push_back(c);
        idx.problem.camera_sensor.push_back(slot_ba[slot]);
        BAPose pose;
        pose.R = s.pose[c].R;
        pose.t = s.pose[c].t;
        idx.problem.poses.push_back(pose);
    }
    idx.problem.fit_intrinsics = idx.ba_fit;
    for (std::size_t t = 0; t < s.ntracks; ++t) {
        if (!s.point[t].has_value()) {
            continue;
        }
        idx.track_ba[t] = idx.problem.points.size();
        idx.ba_to_track.push_back(t);
        idx.problem.points.push_back(*s.point[t]);
    }
    for (std::size_t t = 0; t < s.ntracks; ++t) {
        const std::size_t p = idx.track_ba[t];
        if (p == kNoIndex) {
            continue;
        }
        for (const auto& [cam, kp] : s.track_obs[t]) {
            const std::size_t c = idx.cam_ba[cam];
            if (c == kNoIndex) {
                continue;
            }
            BAObservation obs;
            obs.camera = c;
            obs.point = p;
            obs.pixel = s.in->cameras[cam].pixels[kp];
            idx.problem.observations.push_back(obs);
        }
    }

    // Gauge: the first initial camera (index_a) fixed (6 DoF), with a second
    // registered camera pinning the scale on choose_scale_anchor_axis's axis.
    idx.problem.fixed_pose.assign(idx.problem.poses.size(), 0);
    if (s.index_a != kNoIndex && idx.cam_ba[s.index_a] != kNoIndex) {
        idx.problem.fixed_pose[idx.cam_ba[s.index_a]] = 1;
        // The scale anchor is the second gauge camera (index_b: the second
        // camera of the initial pair, or the second seeded camera when
        // continuing) when it is registered. It is the natural partner of the
        // fixed camera -- the pair the gauge was actually built from -- whereas
        // the first registered camera by index may have a near-zero baseline to
        // index_a, which makes the anchored axis ill-conditioned. Fall back to
        // scanning for the first registered camera when index_b is unavailable.
        std::size_t anchor_cam = kNoIndex;
        if (s.index_b != kNoIndex && s.index_b != s.index_a && s.registered[s.index_b] != 0 &&
            idx.cam_ba[s.index_b] != kNoIndex) {
            anchor_cam = s.index_b;
        } else {
            for (std::size_t c = 0; c < s.ncams; ++c) {
                if (c != s.index_a && s.registered[c] != 0 && idx.cam_ba[c] != kNoIndex) {
                    anchor_cam = c;
                    break;
                }
            }
        }
        if (anchor_cam != kNoIndex) {
            const BAPose pose0 = idx.problem.poses[idx.cam_ba[s.index_a]];
            const BAPose pose1 = idx.problem.poses[idx.cam_ba[anchor_cam]];
            idx.problem.scale_anchor_camera = static_cast<int>(idx.cam_ba[anchor_cam]);
            idx.problem.scale_anchor_axis = choose_scale_anchor_axis(pose0, pose1);
        }
    }
    // Held cameras (an incremental add) are constants too. Two or more of them
    // fix the whole similarity gauge, so the scale anchor is dropped: it would
    // otherwise freeze one translation component of a camera that should move.
    bool any_held = false;
    for (std::size_t c = 0; c < s.ncams; ++c) {
        if (idx.cam_ba[c] != kNoIndex && s.in->cameras[c].hold_pose) {
            idx.problem.fixed_pose[idx.cam_ba[c]] = 1;
            any_held = true;
        }
    }
    if (any_held) {
        idx.problem.scale_anchor_camera = -1;
    }
    return idx;
}

/// True when a refined calibration is implausible and must be reverted: a
/// non-finite coefficient, a focal length that moved by more than
/// `max_focal_change_fraction` from the sensor's initial value, or |k1| beyond
/// max_abs_k1. `initial` is the sensor's input calibration.
bool calibration_diverged(const Calibration& refined, const Calibration& initial,
                          const BuilderOptions& opt, double max_focal_change_fraction) {
    if (!std::isfinite(refined.f) || !std::isfinite(refined.cx) || !std::isfinite(refined.cy) ||
        !std::isfinite(refined.k1) || !std::isfinite(refined.k2) || !std::isfinite(refined.k3) ||
        !std::isfinite(refined.p1) || !std::isfinite(refined.p2)) {
        return true;
    }
    if (!(refined.f > 0.0)) {
        return true;
    }
    if (initial.f > 0.0 &&
        std::abs(refined.f - initial.f) > max_focal_change_fraction * initial.f) {
        return true;
    }
    if (std::abs(refined.k1) > opt.max_abs_k1) {
        return true;
    }
    return false;
}

/// Run a global bundle adjustment over all registered cameras and points, then
/// write the refined poses / points / calibrations back into the Scene.
///
/// Self-calibration. Each sensor slot's working calibration is refined per the
/// schedule in intrinsic_free_mask. After the solve every freed sensor is
/// checked against the divergence guards: a sensor whose refined calibration is
/// implausible, or whose solve made the reprojection RMS worse than before the
/// solve, is reverted to its pre-solve value and logged. When any sensor is
/// reverted the poses and points are re-solved once with every intrinsic held
/// fixed, so the geometry is not left at a state fitted to a rejected lens.
/// Bearings of every camera whose calibration changed are refreshed afterwards.
void run_global_ba(Scene& s) {
    if (s.index_a == kNoIndex) {
        return;
    }
    BAIndex idx = build_ba(s);
    if (idx.problem.poses.empty() || idx.problem.points.empty()) {
        return;
    }
    BAOptions options;
    options.loss_scale_px = s.opt->ba_loss_scale_px;
    options.num_threads = 1;  // TODO: determinism over speed; revisit later.

    // The pre-solve calibration of every sensor slot, for the guards.
    const std::vector<Calibration> before = s.sensor_cal;
    const double rms_before = reprojection_rms_px(idx.problem);

    bundle_adjust(idx.problem, options);

    // Accept or revert each freed sensor. A sensor is "freed" when its mask has
    // any true entry; only those can have moved.
    bool any_reverted = false;
    for (std::size_t b = 0; b < idx.ba_sensor.size(); ++b) {
        const std::size_t slot = idx.ba_sensor[b];
        bool freed = false;
        for (bool f : idx.ba_fit[b]) {
            freed = freed || f;
        }
        if (!freed) {
            continue;
        }
        const Calibration& refined = idx.problem.calibrations[b];
        const double focal_change_limit = s.sensor_estimated[slot] != 0
                                              ? s.opt->max_focal_change_fraction_estimated
                                              : s.opt->max_focal_change_fraction;
        if (calibration_diverged(refined, s.sensor_initial[slot], *s.opt, focal_change_limit)) {
            any_reverted = true;
            if (Log::enabled(LogLevel::Warn)) {
                log(LogLevel::Warn) << "structure_builder: sensor " << s.sensor_id[slot]
                                    << " self-calibration diverged (f " << refined.f << ", k1 "
                                    << refined.k1 << "); reverting to the previous calibration";
            }
            continue;
        }
        s.sensor_cal[slot] = refined;
    }

    // A global RMS much worse than before the solve means the refinement did
    // not pay for itself: revert every sensor that moved and re-solve with fixed
    // intrinsics so the geometry matches the reverted lens. Calibrated sensors
    // keep the original 5% tolerance. A guessed focal is allowed the wider 25%
    // tolerance because the robust (Cauchy) loss trades a few large residuals
    // for many small ones, so the plain RMS rises while the robust objective
    // falls; on an 18 MP block with an estimated lens the rise reached about 9%
    // on a sound solve and a tighter toll reverted useful focal corrections.
    const double rms_after = reprojection_rms_px(idx.problem);
    bool moved_estimated = false;
    bool moved_calibrated = false;
    for (std::size_t slot = 0; slot < s.sensor_cal.size(); ++slot) {
        if (!(s.sensor_cal[slot].same_model(before[slot]))) {
            if (s.sensor_estimated[slot] != 0) {
                moved_estimated = true;
            } else {
                moved_calibrated = true;
            }
        }
    }
    const double rms_rise_factor = moved_calibrated ? s.opt->max_rms_rise_factor
                                                    : s.opt->max_rms_rise_factor_estimated;
    if (!any_reverted && (moved_estimated || moved_calibrated) &&
        rms_after > rms_before * rms_rise_factor) {
        any_reverted = true;
        if (Log::enabled(LogLevel::Warn)) {
            log(LogLevel::Warn) << "structure_builder: self-calibration raised the RMS ("
                                << rms_before << " -> " << rms_after
                                << " px); reverting to the previous calibration";
        }
        s.sensor_cal = before;
    }

    if (any_reverted) {
        // Write the solved geometry back first, so the fixed re-solve starts
        // from the refined poses and points rather than the pre-solve state.
        for (std::size_t i = 0; i < idx.ba_to_cam.size(); ++i) {
            s.pose[idx.ba_to_cam[i]].R = idx.problem.poses[i].R;
            s.pose[idx.ba_to_cam[i]].t = idx.problem.poses[i].t;
        }
        for (std::size_t i = 0; i < idx.ba_to_track.size(); ++i) {
            s.point[idx.ba_to_track[i]] = idx.problem.points[i];
        }
        // Re-solve the geometry with every intrinsic held fixed at the reverted
        // values, so poses and points are consistent with the accepted lens.
        BAIndex fixed = build_ba(s);
        for (std::array<bool, kCalibrationParamCount>& mask : fixed.problem.fit_intrinsics) {
            mask.fill(false);
        }
        if (!fixed.problem.poses.empty() && !fixed.problem.points.empty()) {
            bundle_adjust(fixed.problem, options);
            idx = std::move(fixed);
        }
    }

    for (std::size_t i = 0; i < idx.ba_to_cam.size(); ++i) {
        s.pose[idx.ba_to_cam[i]].R = idx.problem.poses[i].R;
        s.pose[idx.ba_to_cam[i]].t = idx.problem.poses[i].t;
    }
    for (std::size_t i = 0; i < idx.ba_to_track.size(); ++i) {
        s.point[idx.ba_to_track[i]] = idx.problem.points[i];
    }

    // Refresh the bearings of every camera whose sensor calibration changed, so
    // resection and triangulation use the refined lens rather than the input one.
    // Cached pair geometries were computed from the old bearings and focal, so
    // drop them too; the next bridge placement recomputes them.
    bool bearings_refreshed = false;
    for (std::size_t c = 0; c < s.ncams; ++c) {
        const std::size_t slot = s.cam_sensor[c];
        if (!s.sensor_cal[slot].same_model(before[slot])) {
            refresh_camera_bearings(s, c);
            bearings_refreshed = true;
        }
    }
    if (bearings_refreshed) {
        s.link_pose.clear();
    }
    if (Log::enabled(LogLevel::Info) && registered_count(s) <= 15) {
        log(LogLevel::Info) << "AlignCameras: BA at " << registered_count(s) << " camera(s): RMS "
                            << rms_before << " -> " << rms_after << " -> "
                            << reprojection_rms_px(idx.problem) << " px, f "
                            << s.sensor_cal[s.cam_sensor[s.index_a]].f
                            << (any_reverted ? " (reverted)" : "");
    }
}

/// Number of tracks that currently have a triangulated point.
std::size_t point_count(const Scene& s) {
    std::size_t n = 0;
    for (const std::optional<Eigen::Vector3d>& p : s.point) {
        n += p.has_value() ? std::size_t{1} : std::size_t{0};
    }
    return n;
}

/// Remove observation `d` of track ti (and the camera's back-reference).
void drop_observation(Scene& s, std::size_t ti, const std::pair<std::size_t, std::uint32_t>& d) {
    auto& list = s.track_obs[ti];
    const auto it = std::find(list.begin(), list.end(), d);
    if (it != list.end()) {
        list.erase(it);
    }
    auto& ct = s.cam_tracks[d.first];
    const auto at = std::find(ct.begin(), ct.end(), ti);
    if (at != ct.end()) {
        ct.erase(at);
    }
}

/// Local bundle adjustment: refine the `local_ba_window` most recently
/// registered cameras and every point they observe, with all other cameras that
/// see those points held fixed (they supply the gauge, so no scale anchor is
/// needed). Intrinsics stay fixed. Returns false, leaving the scene untouched,
/// when there is nothing to solve or no camera outside the window to hold fixed.
bool run_local_ba(Scene& s) {
    std::vector<std::uint8_t> in_window(s.ncams, 0);
    std::size_t taken = 0;
    for (auto it = s.order.rbegin(); it != s.order.rend() && taken < s.opt->local_ba_window;
         ++it) {
        if (s.registered[*it] == 0 || *it == s.index_a) {
            continue;
        }
        in_window[*it] = 1;
        ++taken;
    }
    if (taken == 0) {
        return false;
    }

    // Points seen by a window camera, and every registered camera that sees one.
    std::vector<std::uint8_t> track_in(s.ntracks, 0);
    std::vector<std::uint8_t> cam_in = in_window;
    for (std::size_t c = 0; c < s.ncams; ++c) {
        if (in_window[c] == 0) {
            continue;
        }
        for (std::size_t ti : s.cam_tracks[c]) {
            if (s.point[ti].has_value()) {
                track_in[ti] = 1;
            }
        }
    }
    for (std::size_t ti = 0; ti < s.ntracks; ++ti) {
        if (track_in[ti] == 0) {
            continue;
        }
        for (const auto& [cam, kp] : s.track_obs[ti]) {
            (void)kp;
            if (s.registered[cam] != 0) {
                cam_in[cam] = 1;
            }
        }
    }

    BAProblem problem;
    std::vector<std::size_t> cam_ba(s.ncams, kNoIndex);
    std::vector<std::size_t> ba_to_cam;
    std::vector<std::size_t> slot_ba(s.sensor_id.size(), kNoIndex);
    bool any_fixed = false;
    for (std::size_t c = 0; c < s.ncams; ++c) {
        if (cam_in[c] == 0) {
            continue;
        }
        const std::size_t slot = s.cam_sensor[c];
        if (slot_ba[slot] == kNoIndex) {
            slot_ba[slot] = problem.calibrations.size();
            problem.calibrations.push_back(s.sensor_cal[slot]);
        }
        cam_ba[c] = problem.poses.size();
        ba_to_cam.push_back(c);
        problem.camera_sensor.push_back(slot_ba[slot]);
        BAPose pose;
        pose.R = s.pose[c].R;
        pose.t = s.pose[c].t;
        problem.poses.push_back(pose);
        const bool fixed = in_window[c] == 0;
        problem.fixed_pose.push_back(fixed ? std::uint8_t{1} : std::uint8_t{0});
        any_fixed = any_fixed || fixed;
    }
    if (!any_fixed) {
        return false;  // the window is the whole model: that is the global BA's job
    }
    std::vector<std::size_t> ba_to_track;
    for (std::size_t ti = 0; ti < s.ntracks; ++ti) {
        if (track_in[ti] == 0) {
            continue;
        }
        const std::size_t p = problem.points.size();
        ba_to_track.push_back(ti);
        problem.points.push_back(*s.point[ti]);
        for (const auto& [cam, kp] : s.track_obs[ti]) {
            if (cam_ba[cam] == kNoIndex) {
                continue;
            }
            BAObservation obs;
            obs.camera = cam_ba[cam];
            obs.point = p;
            obs.pixel = s.in->cameras[cam].pixels[kp];
            problem.observations.push_back(obs);
        }
    }
    if (problem.points.empty()) {
        return false;
    }

    BAOptions options;
    options.loss_scale_px = s.opt->ba_loss_scale_px;
    options.num_threads = 1;
    bundle_adjust(problem, options);

    for (std::size_t i = 0; i < ba_to_cam.size(); ++i) {
        if (in_window[ba_to_cam[i]] != 0) {
            s.pose[ba_to_cam[i]].R = problem.poses[i].R;
            s.pose[ba_to_cam[i]].t = problem.poses[i].t;
        }
    }
    for (std::size_t i = 0; i < ba_to_track.size(); ++i) {
        s.point[ba_to_track[i]] = problem.points[i];
    }
    ++s.local_ba_runs;
    return true;
}

/// Re-triangulate track ti, which has no point, from its registered
/// observations, dropping the worst reprojecting one while any exceeds
/// max_reprojection_px (at most a quarter of the observations, and never below
/// two remaining). On success the point is set and the dropped observations are
/// removed from the track; on failure the track is left exactly as it was.
bool refit_track(Scene& s, std::size_t ti) {
    std::vector<std::pair<std::size_t, std::uint32_t>> obs;
    for (const auto& o : s.track_obs[ti]) {
        if (s.registered[o.first] != 0) {
            obs.push_back(o);
        }
    }
    if (obs.size() < 3) {
        return false;  // two views give no redundancy to reject against
    }
    const std::size_t max_drops = std::max<std::size_t>(1, obs.size() / 4);
    std::vector<std::pair<std::size_t, std::uint32_t>> dropped;
    TriangulationOptions topt;
    topt.min_parallax_rad = deg2rad(s.opt->triangulation_min_parallax_deg);
    while (obs.size() >= 2) {
        std::vector<AbsolutePose> poses;
        std::vector<Eigen::Vector3d> bearings;
        for (const auto& [cam, kp] : obs) {
            poses.push_back(s.pose[cam]);
            bearings.push_back(s.bearings[cam][kp]);
        }
        const std::optional<Eigen::Vector3d> x = triangulate_multiview(poses, bearings, topt);
        if (!x.has_value()) {
            return false;
        }
        std::size_t worst = 0;
        double worst_err = -1.0;
        for (std::size_t k = 0; k < obs.size(); ++k) {
            const double e = reprojection_error_px(s, obs[k].first, obs[k].second, *x);
            if (e > worst_err) {
                worst_err = e;
                worst = k;
            }
        }
        if (worst_err <= s.opt->max_reprojection_px) {
            s.point[ti] = *x;
            for (const auto& d : dropped) {
                drop_observation(s, ti, d);
            }
            s.observations_dropped += dropped.size();
            return true;
        }
        if (dropped.size() >= max_drops || obs.size() <= 2) {
            return false;
        }
        dropped.push_back(obs[worst]);
        obs.erase(obs.begin() + static_cast<std::ptrdiff_t>(worst));
    }
    return false;
}

/// Post-BA filtering (the SfM Revisited loop), opt-in via post_ba_filters:
///   1. observations of a point that reproject worse than observation_filter_px
///      are dropped from the track; with `retriangulate` the point is re-fitted
///      from the remaining observations, otherwise it is dropped;
///   2. points whose largest triangulation angle is below track_angle_filter_deg
///      are dropped;
///   3. with `retriangulate`, tracks without a point are re-triangulated by
///      refit_track, once per registered-camera count.
void apply_post_ba_filters(Scene& s) {
    const double min_angle = deg2rad(s.opt->track_angle_filter_deg);
    for (std::size_t ti = 0; ti < s.ntracks; ++ti) {
        if (!s.point[ti].has_value()) {
            continue;
        }
        const Eigen::Vector3d x = *s.point[ti];
        std::vector<std::pair<std::size_t, std::uint32_t>> bad;
        std::vector<AbsolutePose> poses;
        for (const auto& [cam, kp] : s.track_obs[ti]) {
            if (s.registered[cam] == 0) {
                continue;
            }
            poses.push_back(s.pose[cam]);
            if (reprojection_error_px(s, cam, kp, x) > s.opt->observation_filter_px) {
                bad.emplace_back(cam, kp);
            }
        }
        if (!bad.empty()) {
            for (const auto& d : bad) {
                drop_observation(s, ti, d);
            }
            s.observations_dropped += bad.size();
            s.point[ti] = std::nullopt;
            if (s.opt->retriangulate) {
                triangulate_track(s, ti);
                if (s.point[ti].has_value()) {
                    ++s.tracks_retriangulated;
                    continue;
                }
            }
            ++s.tracks_pruned;
            continue;
        }
        if (max_parallax(poses, x) < min_angle) {
            s.point[ti] = std::nullopt;
            ++s.tracks_pruned;
        }
    }
    if (!s.opt->retriangulate) {
        return;
    }
    const std::size_t now = registered_count(s);
    for (std::size_t ti = 0; ti < s.ntracks; ++ti) {
        if (s.point[ti].has_value() || s.retri_at[ti] >= now) {
            continue;
        }
        s.retri_at[ti] = now;
        if (refit_track(s, ti)) {
            ++s.tracks_retriangulated;
        }
    }
}

// --- initial pair and resection ---

/// Rank the verified pairs by match count, evaluate the top candidates, and
/// seed the reconstruction from the best one. Pairs are inspected in
/// (match count desc, camera id asc) order for determinism.
bool choose_initial_pair(Scene& s) {
    struct Candidate {
        std::size_t match_count;
        std::int32_t id_a, id_b;
        const PairMatches* pair;
    };
    std::vector<Candidate> candidates;
    for (const PairMatches& pair : s.in->matches) {
        if (pair.matches.size() < s.opt->min_pair_inliers) {
            continue;
        }
        candidates.push_back({pair.matches.size(), pair.camera_a, pair.camera_b, &pair});
    }
    if (candidates.empty()) {
        return false;
    }

    // Registration only ever grows from the initial pair, so it can only reach the
    // cameras connected to that pair. Seed from the connected set with the most cameras
    // (ties: the one holding the lowest camera id), not from whichever set happens to
    // hold the pair with the most matches: a small, tightly matched cluster must not
    // win over the block it is not part of.
    {
        std::map<std::int32_t, std::int32_t> parent;
        const auto find = [&parent](std::int32_t x) {
            while (parent[x] != x) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        };
        for (const Candidate& c : candidates) {
            parent.emplace(c.id_a, c.id_a);
            parent.emplace(c.id_b, c.id_b);
        }
        for (const Candidate& c : candidates) {
            const std::int32_t ra = find(c.id_a);
            const std::int32_t rb = find(c.id_b);
            if (ra != rb) {
                parent[std::max(ra, rb)] = std::min(ra, rb);  // the root is the lowest id
            }
        }
        std::map<std::int32_t, std::size_t> size;
        for (const auto& entry : parent) {
            ++size[find(entry.first)];
        }
        std::int32_t best_root = parent.begin()->first;
        std::size_t best_size = 0;
        for (const auto& entry : size) {  // ascending root id, so a tie keeps the lowest
            if (entry.second > best_size) {
                best_size = entry.second;
                best_root = entry.first;
            }
        }
        candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                        [&](const Candidate& c) { return find(c.id_a) != best_root; }),
                         candidates.end());
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& l, const Candidate& r) {
        if (l.match_count != r.match_count) {
            return l.match_count > r.match_count;
        }
        if (l.id_a != r.id_a) {
            return l.id_a < r.id_a;
        }
        return l.id_b < r.id_b;
    });
    if (candidates.size() > s.opt->init_pair_candidates) {
        candidates.resize(s.opt->init_pair_candidates);
    }

    const auto index_of = [&](std::int32_t id) -> std::size_t {
        for (std::size_t c = 0; c < s.ncams; ++c) {
            if (s.camera_id[c] == id) {
                return c;
            }
        }
        return kNoIndex;
    };

    const double min_parallax = deg2rad(s.opt->min_init_parallax_deg);
    bool have_parallax_best = false, have_any_best = false;
    std::size_t par_a = kNoIndex, par_b = kNoIndex, any_a = kNoIndex, any_b = kNoIndex;
    std::size_t par_inliers = 0;
    double any_parallax = -1.0;
    double par_median = 0.0, any_median = 0.0;
    std::int32_t par_id_a = -1, par_id_b = -1, any_id_a = -1, any_id_b = -1;
    std::size_t par_matches = 0, any_matches = 0;
    RelativePose par_pose, any_pose;

    for (const Candidate& cand : candidates) {
        const std::size_t ca = index_of(cand.id_a);
        const std::size_t cb = index_of(cand.id_b);
        if (ca == kNoIndex || cb == kNoIndex) {
            continue;
        }
        std::vector<Eigen::Vector3d> b1, b2;
        b1.reserve(cand.match_count);
        b2.reserve(cand.match_count);
        for (const KeypointMatch& m : cand.pair->matches) {
            b1.push_back(s.bearings[ca][m.index_a]);
            b2.push_back(s.bearings[cb][m.index_b]);
        }
        RansacOptions options;
        options.threshold_rad =
            s.opt->resection_threshold_px / std::sqrt(camera_f(s, ca) * camera_f(s, cb));
        options.seed = mix_seed(s.opt->seed, cand.id_a, cand.id_b);
        const EssentialResult essential = estimate_essential_ransac(b1, b2, options);
        if (!essential.success || essential.inlier_count == 0) {
            continue;
        }

        // Median parallax over the inliers: the angle between the two viewing
        // rays, the max parallax of each triangulated inlier point.
        const AbsolutePose pose_a;  // identity: camera a is the world origin
        AbsolutePose pose_b;
        pose_b.R = essential.pose.R;
        pose_b.t = essential.pose.t;
        std::vector<double> parallaxes;
        for (std::size_t i = 0; i < b1.size(); ++i) {
            if (essential.inliers[i] == 0) {
                continue;
            }
            const std::optional<Eigen::Vector3d> x = triangulate(essential.pose, b1[i], b2[i]);
            if (!x.has_value()) {
                continue;
            }
            parallaxes.push_back(max_parallax({pose_a, pose_b}, *x));
        }
        if (parallaxes.empty()) {
            continue;
        }
        std::sort(parallaxes.begin(), parallaxes.end());
        const double median = parallaxes[parallaxes.size() / 2];

        if (!have_any_best || median > any_parallax) {
            have_any_best = true;
            any_parallax = median;
            any_median = median;
            any_a = ca;
            any_b = cb;
            any_id_a = cand.id_a;
            any_id_b = cand.id_b;
            any_matches = cand.match_count;
            any_pose = essential.pose;
        }
        if (median >= min_parallax && (!have_parallax_best || essential.inlier_count > par_inliers)) {
            have_parallax_best = true;
            par_inliers = essential.inlier_count;
            par_median = median;
            par_a = ca;
            par_b = cb;
            par_id_a = cand.id_a;
            par_id_b = cand.id_b;
            par_matches = cand.match_count;
            par_pose = essential.pose;
        }
    }

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "AlignCameras: initial pair search over " << candidates.size()
                            << " candidate pair(s), "
                            << (have_parallax_best ? "chose a pair with parallax"
                                                   : (have_any_best ? "no pair reached the parallax floor"
                                                                    : "no pair verified"))
                            << ", median parallax " << (have_any_best ? any_parallax * 180.0 / kPi : 0.0)
                            << " deg (best), inliers " << par_inliers;
        if (have_parallax_best || have_any_best) {
            log(LogLevel::Info) << "AlignCameras: initial pair "
                                << (have_parallax_best ? par_id_a : any_id_a) << " - "
                                << (have_parallax_best ? par_id_b : any_id_b) << " ("
                                << (have_parallax_best ? par_matches : any_matches)
                                << " matches, median parallax "
                                << (have_parallax_best ? par_median : any_median) * 180.0 / kPi
                                << " deg)";
        }
    }
    if (have_parallax_best) {
        s.index_a = par_a;
        s.index_b = par_b;
        s.pose[s.index_b].R = par_pose.R;
        s.pose[s.index_b].t = par_pose.t;
    } else if (have_any_best) {
        s.index_a = any_a;
        s.index_b = any_b;
        s.pose[s.index_b].R = any_pose.R;
        s.pose[s.index_b].t = any_pose.t;
    } else {
        return false;
    }
    s.registered[s.index_a] = 1;
    s.registered[s.index_b] = 1;
    s.pose[s.index_a] = AbsolutePose{};  // identity: world origin
    return true;
}

/// Number of triangulated tracks camera `cam` observes (its resection support).
std::size_t resection_point_count(const Scene& s, std::size_t cam) {
    std::size_t n = 0;
    for (std::size_t ti : s.cam_tracks[cam]) {
        if (s.point[ti].has_value()) {
            ++n;
        }
    }
    return n;
}

std::size_t min_resection_points_for(const Scene& s, std::size_t cam) {
    const BuilderOptions& opt = *s.opt;
    const bool estimated = s.cam_sensor[cam] < s.sensor_estimated.size() &&
                           s.sensor_estimated[s.cam_sensor[cam]] != 0;
    if (!estimated) {
        return opt.min_resection_points;
    }
    // An estimated lens gets the lower 6-point default only when the caller
    // left the calibrated minimum at its built-in value. An explicit caller
    // minimum (stricter or looser) is a deliberate choice and applies to every
    // camera, estimated lenses included.
    if (opt.min_resection_points == kDefaultMinResectionPoints) {
        return opt.min_resection_points_estimated;
    }
    return opt.min_resection_points;
}

/// Resect camera `cam` against the triangulated tracks it observes. Returns true
/// on success and writes its pose. A calibrated sensor keeps the historical
/// acceptance: min_resection_points observations available and a successful
/// RANSAC. A sensor whose focal is a guess is held to its lower observation
/// minimum but additionally validated: enough inliers, positive depth, clean
/// pixel projection and a bounded inlier RMS, so a small or outlier-supported
/// fit is rejected.
bool resect_camera(Scene& s, std::size_t cam) {
    std::vector<Eigen::Vector3d> world, obs_bearings;
    std::vector<std::uint32_t> obs_keypoints;
    std::vector<std::size_t> obs_tracks;
    for (std::size_t ti : s.cam_tracks[cam]) {
        if (!s.point[ti].has_value()) {
            continue;
        }
        // The bearing of this camera's observation in the track.
        for (const auto& [obs_cam, kp] : s.track_obs[ti]) {
            if (obs_cam != cam) {
                continue;
            }
            world.push_back(*s.point[ti]);
            obs_bearings.push_back(s.bearings[cam][kp]);
            obs_keypoints.push_back(kp);
            obs_tracks.push_back(ti);
        }
    }
    const bool estimated_lens =
        s.cam_sensor[cam] < s.sensor_estimated.size() &&
        s.sensor_estimated[s.cam_sensor[cam]] != 0;
    const std::size_t min_points = min_resection_points_for(s, cam);
    const auto fail = [&](const char* reason, std::size_t inliers, std::size_t verified,
                          double rms) {
        if (s.resection_fail_logs < 12) {
            ++s.resection_fail_logs;
            log(LogLevel::Info) << "AlignCameras: resection of camera " << s.camera_id[cam]
                                << " from " << world.size() << " point(s) rejected: " << reason
                                << " (inliers " << inliers << ", verified " << verified << ", rms "
                                << rms << ")";
        }
        return false;
    };
    if (world.size() < min_points) {
        return false;
    }
    RansacOptions options;
    options.threshold_rad = s.opt->resection_threshold_px / camera_f(s, cam);
    options.seed = mix_seed(s.opt->seed, s.camera_id[cam], 0);
    const AbsolutePoseResult result =
        estimate_absolute_pose_ransac(world, obs_bearings, options);
    if (!result.success) {
        return fail("RANSAC found no pose", result.inlier_count, 0, 0.0);
    }
    if (!estimated_lens) {
        s.pose[cam] = result.pose;
        s.registered[cam] = 1;
        return true;
    }
    if (result.inlier_count < min_points) {
        return fail("too few inliers", result.inlier_count, 0, 0.0);
    }
    const Calibration& cal = camera_calibration(s, cam);
    std::size_t verified = 0;
    double sum_squared = 0.0;
    std::vector<std::uint8_t> outlier(world.size(), 0);
    for (std::size_t i = 0; i < world.size(); ++i) {
        if (result.inliers[i] == 0) {
            outlier[i] = 1;
            continue;
        }
        const Eigen::Vector3d p_cam = result.pose.R * world[i] + result.pose.t;
        // Every inlier must lie in front of the camera (shared convention:
        // positive depth means p_cam . bearing > 0) and project cleanly.
        if (!(p_cam.dot(obs_bearings[i]) > 0.0)) {
            return fail("inlier behind the camera", result.inlier_count, verified, 0.0);
        }
        Eigen::Vector2d px;
        if (!cal.try_project(p_cam, &px)) {
            return fail("inlier does not project", result.inlier_count, verified, 0.0);
        }
        const double error = (px - s.in->cameras[cam].pixels[obs_keypoints[i]]).norm();
        if (error > s.opt->resection_threshold_px) {
            outlier[i] = 1;
            continue;  // the pixel-space check disagrees with the angle inlier
        }
        sum_squared += error * error;
        ++verified;
    }
    const double rms = verified > 0 ? std::sqrt(sum_squared / static_cast<double>(verified)) : 0.0;
    if (verified < min_points) {
        return fail("too few verified inliers", result.inlier_count, verified, rms);
    }
    if (rms > kMaxResectionRmsPx) {
        return fail("inlier RMS above the cap", result.inlier_count, verified, rms);
    }
    // On a sparse block the camera's outlier observations must not stay in the
    // tracks: a single bad observation makes filter_points drop the whole
    // track, and the track is what the next camera needs. Drop them now,
    // before the point filter. A dense block has enough redundancy to keep the
    // historical track policy.
    //
    // This exclusion is deliberately per-run: only the in-memory Scene
    // track_obs is edited, while the chunk's tie-point track observations keep
    // the outlier. That is acceptable because the drop exists solely to keep
    // this incremental run's point filter from discarding a track the next
    // camera still needs; the track's stored point is triangulated from the
    // remaining clean observations, and later bundle adjustment refines poses
    // and points with robust loss. Persisting the edit would mutate the
    // user's tie points as a side effect of an alignment run, which is a larger
    // change than the alignment fix needs.
    if (s.sparse_graph) {
        for (std::size_t i = 0; i < world.size(); ++i) {
            if (outlier[i] != 0) {
                drop_observation(s, obs_tracks[i], std::make_pair(cam, obs_keypoints[i]));
            }
        }
    }
    s.pose[cam] = result.pose;
    s.registered[cam] = 1;
    return true;
}

}  // namespace

// --- bridge registration (see BuilderOptions::bridge_registration) ---

/// Relative pose (camera `lo` -> camera `hi`, unit baseline) and consistent-match count
/// of one verified pair, found on first use. A calibrated sensor uses the
/// essential-matrix check; a sensor whose focal is a guess uses the same
/// fundamental-matrix check MatchPhotos uses, then decomposes the resulting
/// essential matrix for the pose, so a wrong focal seed does not reject an
/// otherwise valid pair. That check runs on the normalized coordinates the
/// working calibration unprojects each pixel to (distortion and principal point
/// removed), not on raw pixels converted with a pinhole K: an estimated lens is
/// self-calibrated, so its k1 changes during the build and a pinhole conversion
/// would bias the pair pose by the unmodelled distortion.
const std::optional<std::pair<RelativePose, std::size_t>>& pair_geometry(
    Scene& s, std::size_t lo, std::size_t hi, const PairMatches& pair) {
    const auto key = std::make_pair(lo, hi);
    const auto found = s.link_pose.find(key);
    if (found != s.link_pose.end()) {
        return found->second;
    }
    std::optional<std::pair<RelativePose, std::size_t>> result;
    // PairMatches names camera_a / camera_b; index_a belongs to camera_a.
    const bool a_is_lo = s.camera_id[lo] == pair.camera_a;
    const bool estimated_lens =
        s.sensor_estimated[s.cam_sensor[lo]] != 0 || s.sensor_estimated[s.cam_sensor[hi]] != 0;
    if (estimated_lens) {
        std::vector<Eigen::Vector2d> n_lo_px, n_hi_px;
        std::vector<Eigen::Vector3d> b_lo, b_hi;
        n_lo_px.reserve(pair.matches.size());
        n_hi_px.reserve(pair.matches.size());
        b_lo.reserve(pair.matches.size());
        b_hi.reserve(pair.matches.size());
        for (const KeypointMatch& m : pair.matches) {
            const Eigen::Vector3d& ray_lo =
                s.bearings[lo][a_is_lo ? m.index_a : m.index_b];
            const Eigen::Vector3d& ray_hi =
                s.bearings[hi][a_is_lo ? m.index_b : m.index_a];
            // Frame cameras unproject to a ray with positive z; the normalized
            // plane divides that out into pinhole-normalized coordinates.
            n_lo_px.emplace_back(ray_lo.x() / ray_lo.z(), ray_lo.y() / ray_lo.z());
            n_hi_px.emplace_back(ray_hi.x() / ray_hi.z(), ray_hi.y() / ray_hi.z());
            b_lo.push_back(ray_lo);
            b_hi.push_back(ray_hi);
        }
        FundamentalOptions foptions;
        // The input is normalized-plane coordinates, where an epipolar
        // residual is an angle (radians): the same angular bound MatchPhotos
        // applies to a guessed-lens pair.
        foptions.threshold_px = kFundamentalEpipolarThresholdRad;
        foptions.seed = mix_seed(s.opt->seed, s.camera_id[lo], s.camera_id[hi]);
        const FundamentalResult fundamental =
            estimate_fundamental_ransac(n_lo_px, n_hi_px, foptions);
        if (fundamental.success && fundamental.inlier_count >= s.opt->bridge_min_matches) {
            // In pinhole-normalized coordinates K is the identity, so the
            // fundamental matrix is the essential matrix directly.
            const std::optional<RelativePose> pose =
                decompose_essential(fundamental.F, b_lo, b_hi, &fundamental.inliers);
            if (pose.has_value()) {
                result = std::make_pair(*pose, fundamental.inlier_count);
            }
        }
        return s.link_pose.emplace(key, std::move(result)).first->second;
    }
    std::vector<Eigen::Vector3d> b_lo, b_hi;
    b_lo.reserve(pair.matches.size());
    b_hi.reserve(pair.matches.size());
    for (const KeypointMatch& m : pair.matches) {
        b_lo.push_back(s.bearings[lo][a_is_lo ? m.index_a : m.index_b]);
        b_hi.push_back(s.bearings[hi][a_is_lo ? m.index_b : m.index_a]);
    }
    RansacOptions options;
    options.threshold_rad =
        s.opt->resection_threshold_px / std::sqrt(camera_f(s, lo) * camera_f(s, hi));
    options.seed = mix_seed(s.opt->seed, s.camera_id[lo], s.camera_id[hi]);
    const EssentialResult essential = estimate_essential_ransac(b_lo, b_hi, options);
    if (essential.success && essential.inlier_count >= s.opt->bridge_min_matches) {
        result = std::make_pair(essential.pose, essential.inlier_count);
    }
    return s.link_pose.emplace(key, std::move(result)).first->second;
}

/// Place one unregistered camera from its verified pairs with registered cameras.
/// Returns its index, or kNoIndex when no camera qualifies.
std::size_t bridge_register(Scene& s) {
    if (s.pair_links.empty()) {
        s.pair_links.resize(s.ncams);
        std::map<std::int32_t, std::size_t> index;
        for (std::size_t c = 0; c < s.ncams; ++c) {
            index.emplace(s.camera_id[c], c);
        }
        for (const PairMatches& pair : s.in->matches) {
            if (pair.matches.size() < s.opt->bridge_min_matches) {
                continue;
            }
            const auto a = index.find(pair.camera_a);
            const auto b = index.find(pair.camera_b);
            if (a == index.end() || b == index.end() || a->second == b->second) {
                continue;
            }
            s.pair_links[a->second].emplace_back(b->second, &pair);
            s.pair_links[b->second].emplace_back(a->second, &pair);
        }
        s.bridge_rejected_at.assign(s.ncams, kNoIndex);
    }
    const std::size_t registered_now = registered_count(s);
    const double min_angle = deg2rad(s.opt->bridge_min_angle_deg);

    // Candidates: unregistered cameras with at least two registered neighbours, the
    // best-supported first (most matches summed over the registered neighbours).
    std::vector<std::pair<std::size_t, std::size_t>> ranked;  // (support, camera)
    for (std::size_t c = 0; c < s.ncams; ++c) {
        if (s.registered[c] != 0 || s.bridge_rejected_at[c] == registered_now) {
            continue;
        }
        std::size_t neighbours = 0, support = 0;
        for (const auto& link : s.pair_links[c]) {
            if (s.registered[link.first] != 0) {
                ++neighbours;
                support += link.second->matches.size();
            }
        }
        if (neighbours >= 2) {
            ranked.emplace_back(support, c);
        }
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const auto& x, const auto& y) { return x.first != y.first ? x.first > y.first : x.second < y.second; });

    for (const auto& candidate : ranked) {
        const std::size_t c = candidate.second;
        struct Line {
            Eigen::Vector3d origin, direction;
            Eigen::Matrix3d rotation;  ///< orientation of c implied by this pair
            std::size_t inliers;
            std::size_t neighbor;
            const PairMatches* pair;
        };
        std::vector<Line> lines;
        for (const auto& link : s.pair_links[c]) {
            const std::size_t r = link.first;
            if (s.registered[r] == 0) {
                continue;
            }
            const std::size_t lo = std::min(r, c), hi = std::max(r, c);
            const auto& geometry = pair_geometry(s, lo, hi, *link.second);
            if (!geometry.has_value()) {
                continue;
            }
            // Pose of c relative to r: X_c = R_rc X_r + t_rc.
            RelativePose rc = geometry->first;
            if (r != lo) {  // the stored pose maps c -> r: invert it
                rc.R = geometry->first.R.transpose();
                rc.t = -geometry->first.R.transpose() * geometry->first.t;
                rc.t.normalize();
            }
            // c's centre in r's frame is -R_rc^T t_rc; its direction in the world frame:
            const Eigen::Vector3d in_r = -rc.R.transpose() * rc.t;
            Line line;
            line.origin = -s.pose[r].R.transpose() * s.pose[r].t;
            line.direction = (s.pose[r].R.transpose() * in_r).normalized();
            line.rotation = rc.R * s.pose[r].R;
            line.inliers = geometry->second;
            line.neighbor = r;
            line.pair = link.second;
            lines.push_back(line);
        }
        if (lines.size() < 2) {
            s.bridge_rejected_at[c] = registered_now;
            continue;
        }
        // Closest point to the lines, weighted by pair strength; drop a line that
        // disagrees with the rest and solve once more.
        Eigen::Vector3d position = Eigen::Vector3d::Zero();
        std::vector<char> used(lines.size(), 1);
        bool solved = false;
        for (int pass = 0; pass < 2; ++pass) {
            Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
            Eigen::Vector3d b = Eigen::Vector3d::Zero();
            double total = 0.0;
            std::size_t count = 0;
            for (std::size_t k = 0; k < lines.size(); ++k) {
                if (used[k] == 0) continue;
                const double w = static_cast<double>(lines[k].inliers);
                const Eigen::Matrix3d P =
                    Eigen::Matrix3d::Identity() - lines[k].direction * lines[k].direction.transpose();
                A += w * P;
                b += w * P * lines[k].origin;
                total += w;
                ++count;
            }
            if (count < 2) break;
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(A / total);
            // The smallest eigenvalue is sin^2 of the narrowest angle between baselines.
            if (eigen.eigenvalues()(0) < std::sin(min_angle) * std::sin(min_angle)) break;
            position = A.ldlt().solve(b);
            bool agree = true;
            for (std::size_t k = 0; k < lines.size(); ++k) {
                if (used[k] == 0) continue;
                const Eigen::Vector3d d = position - lines[k].origin;
                const double along = d.dot(lines[k].direction);
                const double miss = (d - along * lines[k].direction).norm();
                if (!(along > 0.0) || miss > 0.25 * along) {
                    used[k] = 0;
                    agree = false;
                }
            }
            if (agree) {
                solved = true;
                break;
            }
        }
        if (!solved) {
            s.bridge_rejected_at[c] = registered_now;
            continue;
        }
        std::size_t strongest = kNoIndex;
        for (std::size_t k = 0; k < lines.size(); ++k) {
            if (used[k] != 0 && (strongest == kNoIndex || lines[k].inliers > lines[strongest].inliers)) {
                strongest = k;
            }
        }
        if (strongest == kNoIndex) {
            s.bridge_rejected_at[c] = registered_now;
            continue;
        }
        // Require every registered pair geometry to agree on c's orientation,
        // not only the strongest one: a single bad pair must not select a pose
        // that the other pairs contradict.
        const double max_rotation = deg2rad(s.opt->bridge_max_rotation_deg);
        bool rotation_consistent = true;
        for (const Line& line : lines) {
            const Eigen::Matrix3d relative = lines[strongest].rotation.transpose() * line.rotation;
            const double cos_angle = (relative.trace() - 1.0) * 0.5;
            const double angle = std::acos(std::min(1.0, std::max(-1.0, cos_angle)));
            if (angle > max_rotation) {
                rotation_consistent = false;
                break;
            }
        }
        if (!rotation_consistent) {
            s.bridge_rejected_at[c] = registered_now;
            continue;
        }
        AbsolutePose pose;
        pose.R = lines[strongest].rotation;
        pose.t = -pose.R * position;
        // Reprojection check before registering: matches with at least two of
        // the registered neighbours must triangulate in front of both cameras
        // and reproject within the resection pixel bound under the candidate
        // pose. The line consensus alone checked directions, not the actual
        // correspondences.
        const std::size_t min_verified =
            std::max<std::size_t>(kMinBridgeVerifiedMatches, s.opt->bridge_min_matches / 2);
        std::size_t verified_pairs = 0;
        for (std::size_t k = 0; k < lines.size(); ++k) {
            if (used[k] == 0) continue;
            const Line& line = lines[k];
            const std::size_t r = line.neighbor;
            const PairMatches& pair = *line.pair;
            const bool c_is_a = pair.camera_a == s.camera_id[c];
            std::size_t consistent = 0;
            for (const KeypointMatch& m : pair.matches) {
                const std::uint32_t kp_c = c_is_a ? m.index_a : m.index_b;
                const std::uint32_t kp_r = c_is_a ? m.index_b : m.index_a;
                const Eigen::Vector3d& b_c = s.bearings[c][kp_c];
                const Eigen::Vector3d& b_r = s.bearings[r][kp_r];
                const std::vector<AbsolutePose> poses = {pose, s.pose[r]};
                const std::vector<Eigen::Vector3d> rays = {b_c, b_r};
                TriangulationOptions tri;
                tri.min_parallax_rad = 0.0;  // the depth and pixel checks below gate the point
                const std::optional<Eigen::Vector3d> x =
                    triangulate_multiview(poses, rays, tri);
                if (!x.has_value()) continue;
                const Eigen::Vector3d p_c = pose.R * *x + pose.t;
                const Eigen::Vector3d p_r = s.pose[r].R * *x + s.pose[r].t;
                if (!(p_c.dot(b_c) > 0.0) || !(p_r.dot(b_r) > 0.0)) continue;
                const double e_c =
                    reprojection_angle_error(pose, *x, b_c) * camera_f(s, c);
                const double e_r =
                    reprojection_angle_error(s.pose[r], *x, b_r) * camera_f(s, r);
                if (e_c <= s.opt->resection_threshold_px &&
                    e_r <= s.opt->resection_threshold_px) {
                    ++consistent;
                }
            }
            if (consistent >= min_verified) {
                ++verified_pairs;
            }
        }
        if (verified_pairs < 2) {
            s.bridge_rejected_at[c] = registered_now;
            continue;
        }
        s.pose[c] = pose;
        s.registered[c] = 1;
        return c;
    }
    return kNoIndex;
}

BuilderResult build_incremental(const BuilderInput& input, const BuilderOptions& options,
                                const std::function<bool()>& cancelled) {
    const std::map<std::int32_t, std::size_t> id_to_index = validate_input(input);

    Scene s;
    s.in = &input;
    s.opt = &options;
    init_scene(s, id_to_index);
    s.retri_at.assign(s.ntracks, 0);

    BuilderResult result;
    result.poses.assign(s.ncams, std::nullopt);
    result.points.assign(s.ntracks, std::nullopt);

    // Step 1: continuing an alignment from supplied poses.
    std::vector<std::size_t> seeded;
    for (std::size_t c = 0; c < s.ncams; ++c) {
        if (input.cameras[c].initial_pose.has_value()) {
            seeded.push_back(c);
        }
    }
    const bool continuing = seeded.size() >= 2;
    if (continuing) {
        for (std::size_t c : seeded) {
            s.registered[c] = 1;
            s.pose[c] = *input.cameras[c].initial_pose;
        }
        s.index_a = seeded[0];
        s.index_b = seeded[1];
        triangulate_new_tracks(s);
    } else {
        // Step 2: choose and seed the initial pair.
        if (!choose_initial_pair(s)) {
            return result;  // registered = 0
        }
        triangulate_new_tracks(s);
        run_global_ba(s);  // two-camera BA, camera a fixed, scale anchored on b
        ++s.global_ba_runs;
        if (options.post_ba_filters) {
            apply_post_ba_filters(s);
        }
    }
    result.initial_camera_a = s.camera_id[s.index_a];
    result.initial_camera_b = s.camera_id[s.index_b];

    // Step 3: register cameras.
    std::size_t since_ba = 0;
    std::size_t points_filtered = 0;     // points cleared by filter_points, summed
    std::size_t resection_failures = 0;  // resections attempted and rejected, summed
    std::size_t bridged = 0;             // cameras placed from pair geometries, summed
    const std::size_t seed_registered = registered_count(s);
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "AlignCameras: " << s.ncams << " camera(s), " << s.ntracks
                            << " track(s), " << input.matches.size() << " pair(s); started with "
                            << seed_registered << " registered, " << point_count(s)
                            << " point(s)";
        std::size_t len2 = 0, len3 = 0, len4 = 0, len5 = 0;
        for (const Track& track : input.tracks) {
            const std::size_t n = track.observations.size();
            if (n == 2) ++len2;
            else if (n == 3) ++len3;
            else if (n == 4) ++len4;
            else if (n >= 5) ++len5;
        }
        log(LogLevel::Info) << "AlignCameras: track lengths: 2: " << len2 << ", 3: " << len3
                            << ", 4: " << len4 << ", 5+: " << len5;
    }
    while (true) {
        if (cancelled && cancelled()) {
            throw CancelledError("cancelled");
        }
        // Best candidate: most triangulated-point views, ties by lower index.
        std::size_t best = kNoIndex, best_count = 0;
        for (std::size_t c = 0; c < s.ncams; ++c) {
            if (s.registered[c] != 0 || s.failed[c] != 0) {
                continue;
            }
            const std::size_t count = resection_point_count(s, c);
            if (count < min_resection_points_for(s, c)) {
                continue;
            }
            if (count > best_count) {
                best_count = count;
                best = c;
            }
        }
        if (best == kNoIndex) {
            // Nothing can be resected: try to place a camera from its pair geometries.
            best = options.bridge_registration ? bridge_register(s) : kNoIndex;
            if (best == kNoIndex) {
                break;  // nothing left that can be registered
            }
            ++bridged;
        } else if (!resect_camera(s, best)) {
            s.failed[best] = 1;  // failed for this round; try the next camera
            ++resection_failures;
            continue;
        }
        // A successful registration starts a new round: cameras that could not
        // be resected earlier may now see more triangulated points.
        std::fill(s.failed.begin(), s.failed.end(), 0);
        s.order.push_back(best);

        const std::size_t points_before_triangulate = point_count(s);
        triangulate_new_tracks(s);
        const std::size_t points_after_triangulate = point_count(s);

        const std::size_t registered_now = registered_count(s);
        const bool small_model = registered_now < options.global_ba_small_model;
        const std::size_t interval = small_model
                                         ? std::max<std::size_t>(1, options.global_ba_every)
                                         : std::max<std::size_t>(1, registered_now / 10);
        ++since_ba;
        bool ran_ba = false;
        if (since_ba >= interval) {
            // Above max_global_ba_points the global solve is too costly: keep
            // refining locally instead (only when local BA is enabled).
            if (options.local_ba && !small_model &&
                point_count(s) > options.max_global_ba_points) {
                ran_ba = run_local_ba(s);
            } else {
                run_global_ba(s);
                ++s.global_ba_runs;
                ran_ba = true;
            }
            since_ba = 0;
        } else if (options.local_ba && !small_model) {
            ran_ba = run_local_ba(s);
        }
        if (ran_ba && options.post_ba_filters) {
            apply_post_ba_filters(s);
        }
        const std::size_t points_before = point_count(s);
        filter_points(s);
        points_filtered += points_before - point_count(s);
        if (Log::enabled(LogLevel::Info) &&
            (registered_now <= 15 || registered_now % 25 == 0)) {
            log(LogLevel::Info) << "AlignCameras: " << registered_now << " registered, "
                                << point_count(s) << " point(s), " << resection_failures
                                << " failed resection(s), " << points_filtered
                                << " point(s) filtered so far";
            log(LogLevel::Info) << "AlignCameras: round " << registered_now << ": camera "
                                << s.camera_id[best] << " added from " << best_count
                                << " point(s), triangulated "
                                << (points_after_triangulate - points_before_triangulate)
                                << " new, filtered " << (points_before - point_count(s))
                                << " (reprojection " << s.filter_dropped_reproj
                                << ", parallax " << s.filter_dropped_parallax
                                << " so far), " << point_count(s) << " point(s) left, f "
                                << camera_calibration(s, best).f;
        }
    }
    if (Log::enabled(LogLevel::Info)) {
        // Why the cameras left over were not registered: too few triangulated
        // points seen (and how many saw none) or a rejected resection.
        std::size_t no_points = 0, few_points = 0, rejected = 0, no_tracks = 0;
        std::size_t elig_any = 0, elig_min = 0, max_elig = 0;
        std::string few_details;
        std::string elig_details;
        for (std::size_t c = 0; c < s.ncams; ++c) {
            if (s.registered[c] != 0) {
                continue;
            }
            if (s.cam_tracks[c].empty()) {
                ++no_tracks;
            }
            const std::size_t count = resection_point_count(s, c);
            std::size_t eligible = 0;
            for (std::size_t ti : s.cam_tracks[c]) {
                std::size_t registered_obs = 0;
                for (const auto& [obs_cam, kp] : s.track_obs[ti]) {
                    (void)kp;
                    registered_obs += s.registered[obs_cam] != 0 ? std::size_t{1} : std::size_t{0};
                }
                eligible += registered_obs >= 2 ? std::size_t{1} : std::size_t{0};
            }
            elig_any += eligible > 0 ? std::size_t{1} : std::size_t{0};
            elig_min += eligible >= min_resection_points_for(s, c) ? std::size_t{1} : std::size_t{0};
            max_elig = std::max(max_elig, eligible);
            if (eligible > 0 && (s.failed[c] != 0 || count < min_resection_points_for(s, c)) &&
                elig_details.size() < 220) {
                std::size_t hist[8] = {};
                for (std::size_t ti : s.cam_tracks[c]) {
                    std::size_t registered_obs = 0;
                    for (const auto& [obs_cam, kp] : s.track_obs[ti]) {
                        (void)kp;
                        registered_obs +=
                            s.registered[obs_cam] != 0 ? std::size_t{1} : std::size_t{0};
                    }
                    if (registered_obs >= 2 && !s.point[ti].has_value()) {
                        hist[s.track_fail[ti] & 7] += 1;
                    }
                }
                if (!elig_details.empty()) elig_details += ", ";
                elig_details += std::to_string(s.camera_id[c]) + ":" + std::to_string(count) +
                                "/" + std::to_string(eligible) + " [";
                for (int k = 0; k < 8; ++k) {
                    if (k > 0) elig_details += ",";
                    elig_details += std::to_string(hist[k]);
                }
                elig_details += "]";
            }
            if (s.failed[c] != 0) {
                ++rejected;
            } else if (count == 0) {
                ++no_points;
            } else {
                ++few_points;
                if (few_details.size() < 160) {
                    if (!few_details.empty()) few_details += ", ";
                    few_details += std::to_string(s.camera_id[c]) + ":" +
                                   std::to_string(count) + "/" + std::to_string(eligible);
                }
            }
        }
        log(LogLevel::Info) << "AlignCameras: unregistered cameras with tracks spanning two or "
                               "more registered cameras: "
                            << elig_any << " (at least the resection minimum: " << elig_min
                            << ", max eligible tracks " << max_elig << ")"
                            << (few_details.empty() ? std::string{} : "; below minimum (camera:points/eligible) " + few_details);
        if (!elig_details.empty()) {
            log(LogLevel::Info)
                << "AlignCameras: eligible tracks without a point (camera:points/eligible "
                   "[none,degenerate,behind,parallax,angle,filter_reproj,filter_parallax,few_obs]): "
                << elig_details;
        }
        log(LogLevel::Info) << "AlignCameras: registration stopped at " << registered_count(s)
                            << "/" << s.ncams << " (" << (registered_count(s) - seed_registered)
                            << " added, " << bridged << " of them from pair geometries, "
                            << resection_failures
                            << " resection(s) rejected, " << points_filtered
                            << " point(s) filtered (reprojection " << s.filter_dropped_reproj
                            << ", parallax " << s.filter_dropped_parallax
                            << ")); unregistered: " << no_tracks
                            << " without tracks, " << no_points << " seeing no triangulated point, "
                            << few_points << " seeing fewer than the resection minimum, "
                            << rejected << " failing resection";
    }

    // Step 4: final BA, final filter, RMS.
    if (options.local_ba && registered_count(s) >= options.global_ba_small_model &&
        point_count(s) > options.max_global_ba_points) {
        run_local_ba(s);
    } else {
        run_global_ba(s);
        ++s.global_ba_runs;
    }
    if (options.post_ba_filters) {
        apply_post_ba_filters(s);
    }
    filter_points(s);

    BAIndex final_index = build_ba(s);
    result.final_rms_px = final_index.problem.observations.empty()
                              ? 0.0
                              : reprojection_rms_px(final_index.problem);

    for (std::size_t c = 0; c < s.ncams; ++c) {
        if (s.registered[c] != 0) {
            result.poses[c] = s.pose[c];
        }
    }
    for (std::size_t t = 0; t < s.ntracks; ++t) {
        result.points[t] = s.point[t];
    }
    // Report every sensor whose working calibration differs from its input, so
    // the caller writes the refined lens back to the sensor. A sensor that was
    // never freed, or reverted by a guard, is absent and keeps its input value.
    for (std::size_t slot = 0; slot < s.sensor_id.size(); ++slot) {
        if (s.sensor_id[slot] >= 0 && !s.sensor_cal[slot].same_model(s.sensor_initial[slot])) {
            result.refined_calibrations.emplace_back(s.sensor_id[slot], s.sensor_cal[slot]);
        }
    }
    result.registered = registered_count(s);
    result.global_ba_runs = s.global_ba_runs;
    result.local_ba_runs = s.local_ba_runs;
    result.observations_dropped = s.observations_dropped;
    result.tracks_pruned = s.tracks_pruned;
    result.tracks_retriangulated = s.tracks_retriangulated;
    return result;
}

}  // namespace alphashape::sfm
