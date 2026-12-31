// AlignCameras: incremental structure-from-motion over the chunk's tie points.
//
// The adapter between the chunk's data model and build_incremental
// (sfm/structure_builder.hpp):
//
//   * chunk -> BuilderInput: one BuilderCamera per camera that has a keypoint
//     set, in camera-id order, carrying its sensor's Calibration, its keypoints
//     converted to the Calibration pixel convention (keypoint_to_pixel), and --
//     when continuing rather than resetting -- its current pose. The tracks and
//     their existing points are passed straight through.
//   * BuilderResult -> chunk: each registered camera's pose, each track's point,
//     and the chunk's bounding region.
//
// Conventions:
//   * Camera::pose is the 4x4 world -> camera transform and AbsolutePose is
//     (R, t) with X_cam = R X_world + t, so the 4x4 is exactly [R t; 0 1].
//   * A commit gives EVERY camera a value: registered ones are enabled with
//     their pose, unregistered ones are disabled with the identity pose, so an
//     impossible alignment never leaves a stale pose behind.
//   * After the builder, the staged result is georeferenced (georeference.hpp):
//     if the cameras carry GNSS references the whole reconstruction is placed
//     into a metric ENU frame and the chunk transform becomes enu_to_ecef(origin);
//     otherwise the chunk is left in the arbitrary similarity frame the builder
//     produced (identity transform, unset CRS).

#include "common/algorithm/sfm/align_cameras_task.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <sstream>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/feature/detect_features_task.hpp"  // keypoint_to_pixel
#include "common/algorithm/photos/add_photos_task.hpp"
#include "common/algorithm/sfm/absolute_pose.hpp"
#include "common/algorithm/sfm/components.hpp"
#include "common/algorithm/sfm/georeference.hpp"
#include "model/crs/height_reference.hpp"
#include "common/algorithm/sfm/initial_poses.hpp"
#include "common/algorithm/sfm/pose_outliers.hpp"
#include "common/algorithm/sfm/similarity.hpp"
#include "common/algorithm/sfm/structure_builder.hpp"
#include "common/io/camera_image.hpp"

namespace alphashape {
namespace {

/// Fraction of the aligned cameras that must carry a usable reference for a
/// by-reference start.
constexpr double kMinReferencedFraction = 0.8;

/// A by-reference start is accepted when the aligned block's centres stay within
/// this fraction of the references' own extent (RMS radius about their mean),
/// measured as the RMS distance between solved centre and reference. The seed
/// frame is metric, so a sound solution stays close to it. A start from a nadir
/// guess on a block that is not nadir, or from a bad GNSS set, can converge to
/// a low-residual but displaced solution; this rejects it.
constexpr double kMaxCentreRmsFraction = 0.1;

/// The camera a `cameras` entry names: a label first, else a numeric id.
const Camera& resolve_camera(const Chunk& chunk, const std::string& text) {
    for (const Camera& camera : chunk.cameras()) {
        if (camera.label == text) {
            return camera;
        }
    }
    try {
        std::size_t used = 0;
        const long value = std::stol(text, &used);
        if (used == text.size()) {
            for (const Camera& camera : chunk.cameras()) {
                if (camera.id == value) {
                    return camera;
                }
            }
        }
    } catch (const std::exception&) {
        // fall through to the error below
    }
    throw ValueError("AlignCameras: no camera '" + text + "'");
}

/// True when the by-reference result stayed near the references it started from.
bool matches_references(const sfm::BuilderInput& input, const sfm::BuilderResult& result,
                        const std::vector<std::optional<Eigen::Vector3d>>& centre_by_builder_index,
                        double max_rms_px) {
    if (result.registered < 2 || result.final_rms_px > max_rms_px) {
        return false;
    }
    std::vector<Eigen::Vector3d> reference_centres;
    std::vector<double> errors;
    for (std::size_t k = 0; k < input.cameras.size(); ++k) {
        if (!centre_by_builder_index[k].has_value() || !result.poses[k].has_value()) {
            continue;
        }
        const Eigen::Vector3d solved = -result.poses[k]->R.transpose() * result.poses[k]->t;
        reference_centres.push_back(*centre_by_builder_index[k]);
        errors.push_back((solved - *centre_by_builder_index[k]).norm());
    }
    if (errors.size() < 2) {
        return false;
    }
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (const Eigen::Vector3d& c : reference_centres) {
        mean += c;
    }
    mean /= static_cast<double>(reference_centres.size());
    double extent2 = 0.0;
    for (const Eigen::Vector3d& c : reference_centres) {
        extent2 += (c - mean).squaredNorm();
    }
    const double extent = std::sqrt(extent2 / static_cast<double>(reference_centres.size()));
    if (!(extent > 0.0)) {
        return true;  // coincident references carry no geometry to check against
    }
    double sum2 = 0.0;
    for (const double e : errors) {
        sum2 += e * e;
    }
    const double rms = std::sqrt(sum2 / static_cast<double>(errors.size()));
    return rms <= kMaxCentreRmsFraction * extent;
}

/// The 4x4 [R t; 0 1] form of an absolute pose (X_cam = R X_world + t).
Transform pose_to_transform(const sfm::AbsolutePose& pose) {
    Transform transform = Transform::Identity();
    transform.block<3, 3>(0, 0) = pose.R;
    transform.block<3, 1>(0, 3) = pose.t;
    return transform;
}

/// The (R, t) form of a 4x4 world->camera transform. Exact inverse of the above.
sfm::AbsolutePose transform_to_pose(const Transform& transform) {
    sfm::AbsolutePose pose;
    pose.R = transform.block<3, 3>(0, 0);
    pose.t = transform.block<3, 1>(0, 3);
    return pose;
}

}  // namespace

void AlignCamerasTask::declare_params(Params& params) const {
    params.declare({"cameras", ParamType::StringList, std::vector<std::string>{},
                    "Labels (or numeric ids) of the cameras to align. Empty aligns every "
                    "camera. A non-empty list is an incremental add: the listed cameras are "
                    "resected against the existing tie points and every other aligned camera "
                    "keeps its pose exactly; unaligned cameras that are not listed are left "
                    "alone."});
    params.declare({"by_reference", ParamType::Bool, false,
                    "Start from the cameras' reference positions (and attitudes where "
                    "present) instead of choosing an initial image pair. Needs references "
                    "on at least 80% of the cameras; falls back to ordinary alignment, with "
                    "a warning, when the referenced start does not reproject."});
    params.declare({"reset_alignment", ParamType::Bool, false,
                    "Discard the existing alignment and realign every camera from scratch. "
                    "Derived products (depth maps, point clouds, models) are marked stale, "
                    "not deleted."});
    params.declare({"fit_intrinsics", ParamType::Bool, false,
                    "Refine each sensor's focal length, principal point and lens distortion "
                    "during alignment (self-calibration). Use it when the input calibration "
                    "is known to be wrong, e.g. a strong-distortion lens seeded from EXIF "
                    "with zero distortion; otherwise keep it off and refine with Optimize "
                    "Cameras after alignment."});
    params.declare({"bridge_registration", ParamType::Bool, false,
                    "When no camera can be resected (a block with little overlap, where no "
                    "point is seen by three views), place a camera that is verified against "
                    "two or more registered cameras from those pair geometries, then refine "
                    "by bundle adjustment. Off by default: it changes which cameras register."});
    params.declare({"fix_pose_outliers", ParamType::Bool, false,
                    "After alignment, find cameras with a grossly wrong pose (a large "
                    "reference residual, or a reprojection error far above the block's "
                    "median) and re-resect them against the rest of the block, keeping the "
                    "new pose only when it clearly fits better. Off by default."});
    params.declare({"disable_pose_outliers", ParamType::Bool, false,
                    "Disable the pose outliers that were not repaired (all of them when "
                    "fix_pose_outliers is off), so they are left out of depth maps, the "
                    "dense cloud, the mesh and the ortho. Off by default."});
    ParamSpec group_size{"group_size", ParamType::Int, std::int64_t{0},
                         "Hierarchical alignment: 0 (default) aligns incrementally. A value of "
                         "3 or more cuts the camera graph into groups of at most this many "
                         "cameras, aligns each group, merges the groups through the tracks "
                         "they share and records any camera sets that cannot be merged as "
                         "chunk components."};
    group_size.minimum = std::int64_t{0};
    params.declare(group_size);
}

std::vector<Stage> AlignCamerasTask::stages() const {
    return {Stage{"prepare", 0}, Stage{"align", 0}};
}

void AlignCamerasTask::apply(Document& document, Params& params, const Progress& progress) {
    const bool reset_alignment = params.get_bool("reset_alignment");
    const bool fit_intrinsics = params.get_bool("fit_intrinsics");
    const bool by_reference = params.get_bool("by_reference");
    const bool bridge_registration = params.get_bool("bridge_registration");
    const std::vector<std::string> selection = params.get_string_list("cameras");
    const bool subset = !selection.empty();
    const bool fix_pose_outliers = params.get_bool("fix_pose_outliers");
    const bool disable_pose_outliers = params.get_bool("disable_pose_outliers");
    const std::int64_t group_size = params.get_int("group_size");
    if (group_size != 0 && group_size < 3) {
        throw ValueError("AlignCameras: group_size must be 0 (incremental) or at least 3");
    }

    // -- validate everything before touching the chunk -----------------------
    progress.update("prepare", 0.0);
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("AlignCameras needs an active chunk");
    }
    const TiePoints& tie_points = chunk->tie_points();
    if (tie_points.matches.empty() || tie_points.tracks.empty()) {
        throw ValueError("AlignCameras: no tie points \u2014 run MatchPhotos first");
    }
    // A slave sensor shares its master's calibration; an invalid link is a hard
    // error before any work is done (the same check OptimizeCameras makes).
    validate_sensor_masters(chunk->sensors());

    std::unordered_map<std::int32_t, const Camera*> camera_by_id;
    for (const Camera& camera : chunk->cameras()) {
        camera_by_id[camera.id] = &camera;
    }
    std::unordered_map<std::int32_t, const KeypointSet*> set_by_id;
    for (const KeypointSet& set : tie_points.keypoint_sets) {
        set_by_id[set.camera_id] = &set;
    }

    // An incremental add (`cameras` given) works on the selected cameras plus the
    // cameras that are already aligned; every other camera is out of the solve.
    // The selected ones are re-resected, so they never keep a pose of their own.
    std::unordered_set<std::int32_t> selected_ids;
    for (const std::string& text : selection) {
        selected_ids.insert(resolve_camera(*chunk, text).id);
    }
    const auto in_solve = [&](std::int32_t id) {
        if (!subset) {
            return true;
        }
        const auto camera = camera_by_id.find(id);
        return selected_ids.count(id) != 0 ||
               (camera != camera_by_id.end() && camera->second->enabled);
    };
    // Matches and tracks restricted to the cameras in the solve. A track left
    // with fewer than two views is dropped from the solve; subset_track_index
    // maps the remaining ones back to the chunk's tracks.
    std::vector<PairMatches> subset_matches;
    std::vector<Track> subset_tracks;
    std::vector<std::size_t> subset_track_index;  ///< subset track -> chunk track
    if (subset) {
        for (const PairMatches& pair : tie_points.matches) {
            if (in_solve(pair.camera_a) && in_solve(pair.camera_b)) {
                subset_matches.push_back(pair);
            }
        }
        for (std::size_t t = 0; t < tie_points.tracks.size(); ++t) {
            Track track = tie_points.tracks[t];
            track.observations.erase(
                std::remove_if(track.observations.begin(), track.observations.end(),
                               [&](const Observation& o) { return !in_solve(o.camera_id); }),
                track.observations.end());
            if (track.observations.size() < 2) {
                continue;  // the builder rejects a track with fewer than two views
            }
            subset_tracks.push_back(std::move(track));
            subset_track_index.push_back(t);
        }
    }
    const std::vector<PairMatches>& solve_matches = subset ? subset_matches : tie_points.matches;
    const std::vector<Track>& solve_tracks = subset ? subset_tracks : tie_points.tracks;

    // Every camera a match or a track references must be ready to align.
    const auto require_ready = [&](std::int32_t id) {
        const auto camera = camera_by_id.find(id);
        if (camera == camera_by_id.end()) {
            throw ValueError("AlignCameras: tie points reference unknown camera " +
                             std::to_string(id));
        }
        if (camera->second->sensor_id < 0 ||
            camera->second->sensor_id >= static_cast<std::int32_t>(chunk->sensors().size())) {
            throw ValueError("AlignCameras: camera " + std::to_string(id) + " has no sensor");
        }
        if (set_by_id.find(id) == set_by_id.end()) {
            throw ValueError("AlignCameras: camera " + std::to_string(id) +
                             " has no keypoint set");
        }
    };
    for (const PairMatches& pair : solve_matches) {
        require_ready(pair.camera_a);
        require_ready(pair.camera_b);
    }
    for (const Track& track : solve_tracks) {
        for (const Observation& observation : track.observations) {
            require_ready(observation.camera_id);
        }
    }
    for (const std::int32_t id : selected_ids) {
        require_ready(id);  // a selected camera must be alignable, even with no matches
    }

    // -- build the builder input --------------------------------------------
    // One BuilderCamera per camera that has a keypoint set, in camera-id order.
    std::vector<std::int32_t> input_ids;
    for (const Camera& camera : chunk->cameras()) {
        if (set_by_id.find(camera.id) != set_by_id.end() && in_solve(camera.id)) {
            input_ids.push_back(camera.id);
        }
    }
    std::sort(input_ids.begin(), input_ids.end());

    // An incremental add keeps the already-aligned unselected cameras exactly. It
    // needs two of them to hold the gauge; with fewer, the selected cameras are
    // simply aligned together with whatever is there.
    std::unordered_set<std::int32_t> held_ids;
    if (subset) {
        for (const std::int32_t id : input_ids) {
            if (selected_ids.count(id) == 0 && camera_by_id.at(id)->enabled) {
                held_ids.insert(id);
            }
        }
        if (held_ids.size() < 2) {
            held_ids.clear();
        }
    }

    sfm::BuilderInput input;
    input.cameras.reserve(input_ids.size());
    // One BuilderSensor per effective sensor, so the builder can honour each
    // sensor's held coefficients and group its cameras into one calibration.
    // `used_sensors` keeps every raw sensor id a camera names, so a slave can
    // receive its master's refined calibration on commit.
    std::vector<std::int32_t> sensor_ids;
    std::vector<std::int32_t> used_sensors;
    for (const std::int32_t id : input_ids) {
        const Camera& camera = *camera_by_id.at(id);
        const KeypointSet& set = *set_by_id.at(id);
        require_ready(id);  // a camera with keypoints but no sensor cannot be aligned

        const std::int32_t effective = effective_sensor_id(chunk->sensors(), camera.sensor_id);
        sfm::BuilderCamera builder_camera;
        builder_camera.id = id;
        builder_camera.sensor_id = effective;
        builder_camera.calibration =
            sensor_pipeline_calibration(chunk->sensors()[static_cast<std::size_t>(effective)]);
        builder_camera.pixels.reserve(set.keypoints.size());
        for (const Keypoint& keypoint : set.keypoints) {
            builder_camera.pixels.push_back(keypoint_to_pixel(keypoint));
        }
        // Continue from the existing alignment unless explicitly resetting. An
        // incremental add holds its aligned unselected cameras exactly.
        if (subset) {
            if (held_ids.count(id) != 0) {
                builder_camera.initial_pose = transform_to_pose(camera.pose);
                builder_camera.hold_pose = true;
            }
        } else if (!reset_alignment && camera.enabled) {
            builder_camera.initial_pose = transform_to_pose(camera.pose);
        }
        input.cameras.push_back(std::move(builder_camera));
        if (std::find(sensor_ids.begin(), sensor_ids.end(), effective) == sensor_ids.end()) {
            sensor_ids.push_back(effective);
        }
        if (std::find(used_sensors.begin(), used_sensors.end(), camera.sensor_id) ==
            used_sensors.end()) {
            used_sensors.push_back(camera.sensor_id);
        }
    }
    // Sensors whose seed focal came from the AddPhotos fallback (no metric focal
    // in EXIF or XMP) are refined automatically by the builder.
    std::unordered_set<std::int32_t> estimated_sensors;
    for (const Camera& camera : chunk->cameras()) {
        const std::string* flagged = camera.meta.find(kMetaFocalEstimated);
        if (flagged != nullptr && *flagged == "1" && camera.sensor_id >= 0) {
            estimated_sensors.insert(effective_sensor_id(chunk->sensors(), camera.sensor_id));
        }
    }
    for (const std::int32_t effective : sensor_ids) {
        sfm::BuilderSensor sensor;
        sensor.id = effective;
        sensor.fixed_params =
            chunk->sensors()[static_cast<std::size_t>(effective)].fixed_params;
        sensor.estimated_focal = estimated_sensors.count(effective) != 0;
        input.sensors.push_back(std::move(sensor));
    }
    input.matches = solve_matches;
    input.tracks = solve_tracks;
    // A reset recomputes every point; so does an incremental add with too few
    // held cameras to anchor the existing points.
    if (reset_alignment || (subset && held_ids.empty())) {
        for (Track& track : input.tracks) {
            track.point = std::nullopt;
        }
    }

    // -- by-reference start --------------------------------------------------
    // Seed the cameras that have no pose yet from their references. `input` stays
    // the plain input: if the seeded run does not reproject, it is run as is.
    std::optional<sfm::BuilderInput> seeded_input;
    std::vector<std::optional<Eigen::Vector3d>> seed_centres;
    bool relative_start = false;
    if (by_reference) {
        std::unordered_map<std::int32_t, std::size_t> chunk_index;
        for (std::size_t i = 0; i < chunk->cameras().size(); ++i) {
            chunk_index[chunk->cameras()[i].id] = i;
        }
        std::vector<std::size_t> wanted;
        wanted.reserve(input_ids.size());
        for (const std::int32_t id : input_ids) {
            wanted.push_back(chunk_index.at(id));
        }
        sfm::ReferenceSeeds seeds;
        try {
            seeds = sfm::seed_poses_from_references(*chunk, wanted);
        } catch (const Error& error) {
            throw ValueError(std::string("AlignCameras: ") + error.what());
        }
        if (static_cast<double>(seeds.seeded) <
            kMinReferencedFraction * static_cast<double>(input_ids.size())) {
            throw ValueError(
                "by-reference alignment needs references on at least 80% of cameras");
        }
        const bool any_posed =
            std::any_of(input.cameras.begin(), input.cameras.end(),
                        [](const sfm::BuilderCamera& c) { return c.initial_pose.has_value(); });
        if (any_posed && !seeds.existing_frame) {
            // Existing poses live in an arbitrary SfM frame the references cannot
            // be placed in; keep them and continue normally.
            log(LogLevel::Warn)
                << "AlignCameras: by_reference ignored: existing alignment is not georeferenced";
        } else {
            sfm::BuilderInput candidate = input;
            seed_centres.assign(candidate.cameras.size(), std::nullopt);
            std::size_t added = 0;
            for (std::size_t k = 0; k < candidate.cameras.size(); ++k) {
                const std::size_t index = chunk_index.at(candidate.cameras[k].id);
                if (candidate.cameras[k].initial_pose.has_value() ||
                    !seeds.poses[index].has_value() || seeds.from_attitude[index] == 0) {
                    continue;  // a nadir guess is not a usable start: let it resect
                }
                candidate.cameras[k].initial_pose = *seeds.poses[index];
                seed_centres[k] = seeds.centres[index];
                ++added;
            }
            if (!any_posed) {
                // Every reference centre is kept for the check, seeded or not.
                for (std::size_t k = 0; k < candidate.cameras.size(); ++k) {
                    const std::size_t index = chunk_index.at(candidate.cameras[k].id);
                    seed_centres[k] = seeds.centres[index];
                }
            }
            // Without a measured attitude on every camera a block cannot be
            // started from the references alone: the rotations are derived from
            // the relative geometry of an ordinary solve instead (below).
            relative_start = !any_posed && seeds.with_orientation < seeds.seeded;
            if (added >= 2 && !relative_start) {
                if (!any_posed) {
                    for (Track& track : candidate.tracks) {
                        track.point = std::nullopt;  // points of an old frame
                    }
                }
                seeded_input = std::move(candidate);
            }
        }
    }
    progress.update("prepare", 1.0);

    // -- run incremental SfM -------------------------------------------------
    // The cancelled callback is polled between registrations, outside any
    // OpenMP region, so it may safely call back into the host.
    progress.update("align", 0.0);
    sfm::BuilderOptions builder_options;
    builder_options.fit_intrinsics = fit_intrinsics;
    builder_options.bridge_registration = bridge_registration;
    const auto cancelled = [&progress]() { return progress.is_cancelled(); };
    std::vector<std::vector<std::int32_t>> component_cameras;
    sfm::BuilderResult result;
    bool used_references = false;
    bool have_result = false;
    const auto run_plain = [&]() {
        if (group_size > 0) {
            sfm::HierarchyOptions hierarchy;
            hierarchy.group_size = static_cast<std::size_t>(group_size);
            sfm::HierarchyResult grouped =
                sfm::build_hierarchical(input, builder_options, hierarchy, cancelled);
            result = std::move(grouped.build);
            component_cameras = std::move(grouped.component_cameras);
        } else {
            result = sfm::build_incremental(input, builder_options, cancelled);
        }
        have_result = true;
    };
    if (seeded_input.has_value()) {
        result = sfm::build_incremental(*seeded_input, builder_options, cancelled);
        used_references = matches_references(*seeded_input, result, seed_centres,
                                              builder_options.max_reprojection_px);
        have_result = used_references;  // a rejected start is solved again, plainly
        if (!used_references) {
            log(LogLevel::Warn)
                << "AlignCameras: referenced start did not reproject (registered "
                << result.registered << ", RMS " << result.final_rms_px
                << " px); falling back to incremental alignment";
        }
    } else if (relative_start) {
        // No measured attitude: solve the block in its own frame first, fit that
        // frame to the reference centres with a similarity, and start the metric
        // solve from the poses carried into the reference frame. The rotations
        // come from the image geometry, so any viewing direction works.
        run_plain();
        std::vector<Eigen::Vector3d> solved;
        std::vector<Eigen::Vector3d> wanted_centres;
        for (std::size_t k = 0; k < input.cameras.size(); ++k) {
            if (result.poses[k].has_value() && seed_centres[k].has_value()) {
                solved.push_back(-result.poses[k]->R.transpose() * result.poses[k]->t);
                wanted_centres.push_back(*seed_centres[k]);
            }
        }
        const std::optional<sfm::Similarity> fit =
            sfm::estimate_similarity(solved, wanted_centres);
        if (fit.has_value() && fit->scale > 0.0 && std::isfinite(fit->scale)) {
            sfm::BuilderInput candidate = input;
            std::size_t placed = 0;
            for (std::size_t k = 0; k < candidate.cameras.size(); ++k) {
                if (!result.poses[k].has_value()) {
                    continue;
                }
                // X_cam = R X + t becomes, for X = Q^T (X' - u) / s:
                // R' = R Q^T, t' = s t - R' u (camera coordinates scaled by s).
                sfm::AbsolutePose pose;
                pose.R = result.poses[k]->R * fit->R.transpose();
                pose.t = fit->scale * result.poses[k]->t - pose.R * fit->t;
                candidate.cameras[k].initial_pose = pose;
                ++placed;
            }
            for (Track& track : candidate.tracks) {
                track.point = std::nullopt;
            }
            if (placed >= 2) {
                sfm::BuilderResult seeded_result =
                    sfm::build_incremental(candidate, builder_options, cancelled);
                if (matches_references(candidate, seeded_result, seed_centres,
                                       builder_options.max_reprojection_px)) {
                    result = std::move(seeded_result);
                    used_references = true;
                }
            }
        }
        if (!used_references) {
            log(LogLevel::Warn)
                << "AlignCameras: referenced start did not reproject; "
                   "using the plain incremental alignment";
        }
    }
    if (!have_result) {
        run_plain();
    }
    progress.update("align", 1.0);

    // -- compute the new chunk contents into locals --------------------------
    // Everything below is pure computation; the chunk is replaced only once all
    // of it has succeeded, so an exception or a cancellation anywhere above
    // leaves the chunk exactly as it was.
    std::vector<Camera> new_cameras = chunk->cameras();
    std::unordered_map<std::int32_t, std::size_t> camera_position;
    for (std::size_t i = 0; i < new_cameras.size(); ++i) {
        camera_position[new_cameras[i].id] = i;
    }
    for (std::size_t k = 0; k < input_ids.size(); ++k) {
        Camera& camera = new_cameras[camera_position.at(input_ids[k])];
        if (held_ids.count(input_ids[k]) != 0) {
            continue;  // an incremental add keeps a held camera's pose and covariance
        }
        if (result.poses[k].has_value()) {
            camera.pose = pose_to_transform(*result.poses[k]);
            camera.enabled = true;
        } else {
            camera.pose = Transform::Identity();
            camera.enabled = false;
        }
        // Alignment rewrites every input pose; any posterior covariance from an
        // earlier solve describes the old pose and is dropped.
        camera.location_covariance.setZero();
        camera.rotation_covariance.setZero();
    }

    std::vector<Track> new_tracks = tie_points.tracks;
    if (subset) {
        // Only the tracks the solve saw (two or more views among its cameras) get
        // a new point; the rest keep theirs.
        for (std::size_t i = 0; i < subset_track_index.size(); ++i) {
            Track& track = new_tracks[subset_track_index[i]];
            track.point = result.points[i];
            track.covariance.reset();
        }
    } else {
        for (std::size_t t = 0; t < new_tracks.size(); ++t) {
            new_tracks[t].point = result.points[t];
            // A re-triangulated point invalidates the covariance of the old one.
            new_tracks[t].covariance.reset();
        }
    }

    // The chunk region: ours. Fitted to the triangulated points; fewer than
    // four is not enough to define one, so the existing region is left alone.
    std::vector<Eigen::Vector3d> points;
    points.reserve(new_tracks.size());
    for (const Track& track : new_tracks) {
        if (track.point.has_value()) {
            points.push_back(*track.point);
        }
    }
    const Region new_region = region_from_points(points, chunk->region());

    // -- stage the result on a copy and georeference it ----------------------
    // Everything below is pure computation on a copy of the chunk; the real
    // chunk is replaced only once georeferencing has succeeded, so an exception
    // or a cancellation anywhere above leaves the chunk exactly as it was.
    Chunk staged = *chunk;
    staged.cameras() = std::move(new_cameras);
    staged.tie_points().tracks = std::move(new_tracks);
    staged.region() = new_region;
    // Write each self-calibrated sensor's refined lens back to its ADJUSTED
    // calibration (the field OptimizeCameras writes). A sensor the builder did
    // not refine keeps its input calibration untouched.
    for (const auto& [sensor_id, calibration] : result.refined_calibrations) {
        if (sensor_id < 0 ||
            sensor_id >= static_cast<std::int32_t>(staged.sensors().size())) {
            continue;
        }
        if (Log::enabled(LogLevel::Info)) {
            const Sensor& before = staged.sensors()[static_cast<std::size_t>(sensor_id)];
            log(LogLevel::Info) << "AlignCameras: self-calibrated sensor " << sensor_id << " ('"
                                << before.label << "'): f " << before.calibration.f << " -> "
                                << calibration.f << " px, k1 " << before.calibration.k1 << " -> "
                                << calibration.k1;
        }
        staged.sensors()[static_cast<std::size_t>(sensor_id)].calibration = calibration;
    }
    // A slave sensor shares its master's calibration, so it receives the same
    // refined value (the builder refines the effective/master sensor).
    for (const std::int32_t sensor_id : used_sensors) {
        const std::int32_t master =
            staged.sensors()[static_cast<std::size_t>(sensor_id)].master_sensor_id;
        if (master >= 0) {
            staged.sensors()[static_cast<std::size_t>(sensor_id)].calibration =
                staged.sensors()[static_cast<std::size_t>(master)].calibration;
        }
    }
    // Place the reconstruction into a metric ENU frame when the cameras carry
    // GNSS references; otherwise it stays in the builder's arbitrary frame. An
    // incremental add to an already-georeferenced chunk keeps that frame: a
    // refit would nudge every held camera.
    sfm::GeoreferenceReport geo_report;
    const bool keep_frame =
        subset && (staged.transform() - Transform::Identity()).cwiseAbs().maxCoeff() > 1e-12;
    if (keep_frame) {
        geo_report.reason = "incremental add keeps the existing georeferenced frame";
    } else {
        geo_report = sfm::georeference_chunk(staged);
    }
    // Which heights the placed chunk holds (always ellipsoidal once georeferenced; a
    // vertical datum on the camera references is converted away by the fit).
    const std::string heights_text = crs::chunk_heights_text(
        (staged.transform() - Transform::Identity()).cwiseAbs().maxCoeff() > 1e-12,
        staged.camera_crs().vertical);

    // Opt-in: re-resect or disable cameras whose pose is an outlier. A camera an
    // incremental add holds is never touched.
    if (fix_pose_outliers || disable_pose_outliers) {
        sfm::PoseOutlierOptions outlier_options;
        outlier_options.re_resect = fix_pose_outliers;
        outlier_options.disable = disable_pose_outliers;
        if (subset) {
            outlier_options.only_cameras.assign(selected_ids.begin(), selected_ids.end());
            std::sort(outlier_options.only_cameras.begin(), outlier_options.only_cameras.end());
        }
        const sfm::PoseOutlierReport outlier_report =
            sfm::fix_pose_outliers(staged, geo_report.rejected_cameras, outlier_options);
        std::size_t acted = 0;
        for (const sfm::PoseOutlierAction& action : outlier_report.actions) {
            using Kind = sfm::PoseOutlierAction::Kind;
            const char* what = action.kind == Kind::Resected   ? "re-resected"
                               : action.kind == Kind::Disabled ? "disabled"
                                                               : "left unchanged";
            std::ostringstream detail;
            detail << what << ": " << action.reason;
            if (std::isfinite(action.error_before_px)) {
                detail << "; error " << action.error_before_px << " px";
                if (action.kind == Kind::Resected) {
                    detail << " -> " << action.error_after_px << " px, inliers "
                           << action.inliers_before << " -> " << action.inliers_after
                           << ", moved " << action.moved_m << " m";
                }
            }
            log(LogLevel::Warn) << "AlignCameras: pose outlier, camera " << action.label << " "
                                << detail.str();
            staged.meta().set("align/pose_outlier/" + action.label, detail.str());
            acted += action.kind != Kind::Unchanged ? 1U : 0U;
        }
        for (const auto& [label, residual] : outlier_report.consistent_references) {
            log(LogLevel::Info) << "AlignCameras: camera " << label
                                << " reference excluded (residual " << residual
                                << " m) but its pose is consistent with the block; kept as is";
        }
        if (!outlier_report.actions.empty()) {
            staged.meta().set("align/pose_outliers", std::to_string(acted));
        }
    }

    // -- staleness ------------------------------------------------------------
    // Derived products built from a pose that changed no longer match the
    // geometry: mark them (never delete). A reset of the whole alignment marks
    // everything.
    std::vector<std::int32_t> changed_cameras;
    for (std::size_t i = 0; i < staged.cameras().size(); ++i) {
        const Camera& before = chunk->cameras()[i];
        const Camera& after = staged.cameras()[i];
        if (before.enabled != after.enabled || before.pose != after.pose) {
            changed_cameras.push_back(after.id);
        }
    }
    const StaleReport stale =
        mark_derived_stale(staged, changed_cameras, reset_alignment && !subset);

    if (by_reference) {
        // Whether the referenced start was kept or the plain solve was used.
        staged.meta().set("align/by_reference_start", used_references ? "used" : "fallback");
    }

    if (group_size > 0) {
        sfm::store_components(staged, component_cameras);
    } else {
        staged.components().clear();  // a plain alignment supersedes earlier components
    }

    // -- commit atomically ---------------------------------------------------
    *chunk = std::move(staged);

    for (const auto& rejected : geo_report.rejected_cameras) {
        log(LogLevel::Warn) << "AlignCameras: camera " << rejected.first
                            << " reference excluded from the georeference fit (residual "
                            << rejected.second << " m); the camera stays registered";
    }
    if (geo_report.references_unreadable) {
        // Never fall back to reading the references as ellipsoidal: the chunk
        // stays in its local frame until the reference CRS can be converted.
        log(LogLevel::Warn) << "AlignCameras: not georeferenced, the camera references cannot "
                               "be converted: " << geo_report.reason;
    }
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "AlignCameras: registered " << result.registered << "/"
                            << input_ids.size() << " cameras, RMS " << result.final_rms_px << " px";
        if (geo_report.applied) {
            log(LogLevel::Info) << "AlignCameras: georeferenced from "
                                << geo_report.references_used << "/" << geo_report.references_total
                                << " references, RMS " << geo_report.rms_error_m << " m";
            log(LogLevel::Info) << "AlignCameras: " << heights_text;
        } else if (!geo_report.references_unreadable) {
            log(LogLevel::Info) << "AlignCameras: not georeferenced (" << geo_report.reason << ")";
        }
        if (stale.any()) {
            log(LogLevel::Info) << "AlignCameras: marked stale " << stale.depth_map_sets
                                << " depth-map set(s), " << stale.point_clouds
                                << " point cloud(s), " << stale.models << " model(s)";
        }
    }
}

}  // namespace alphashape
