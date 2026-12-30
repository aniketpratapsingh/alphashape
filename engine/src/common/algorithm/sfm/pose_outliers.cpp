#include "common/algorithm/sfm/pose_outliers.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "base/utils/log.hpp"
#include "common/algorithm/feature/detect_features_task.hpp"  // keypoint_to_pixel
#include "common/algorithm/sfm/absolute_pose.hpp"
#include "common/algorithm/sfm/triangulation.hpp"
#include "common/io/camera_image.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::sfm {
namespace {

constexpr double kMadToSigma = 1.4826;
constexpr double kBehindCameraErrorPx = 1.0e6;
/// An improvement must clear these to replace a pose: the new median error at
/// most this fraction of the old one's, and this much more inlier support.
constexpr double kMaxErrorRatio = 0.5;
constexpr double kMinInlierGain = 1.25;
/// More outliers than this fraction of the scored cameras means the block is
/// bad as a whole (a wrong lens, say), not that single cameras are: no
/// reprojection-based action is taken.
constexpr double kMaxOutlierFraction = 0.25;

double median_of(std::vector<double> values) {
    if (values.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const std::size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid),
                     values.end());
    const double upper = values[mid];
    if (values.size() % 2 == 1) {
        return upper;
    }
    const double lower = *std::max_element(values.begin(),
                                           values.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (lower + upper);
}

Eigen::Vector3d centre_of(const Transform& pose) {
    const Eigen::Matrix3d r = pose.block<3, 3>(0, 0);
    return -r.transpose() * pose.block<3, 1>(0, 3);
}

AbsolutePose to_pose(const Transform& transform) {
    AbsolutePose pose;
    pose.R = transform.block<3, 3>(0, 0);
    pose.t = transform.block<3, 1>(0, 3);
    return pose;
}

Transform to_transform(const AbsolutePose& pose) {
    Transform transform = Transform::Identity();
    transform.block<3, 3>(0, 0) = pose.R;
    transform.block<3, 1>(0, 3) = pose.t;
    return transform;
}

double reprojection_px(const Calibration& cal, const AbsolutePose& pose,
                       const Eigen::Vector3d& x, const Eigen::Vector2d& pixel) {
    const Eigen::Vector3d p_cam = pose.R * x + pose.t;
    if (cal.type == CameraType::Frame && !(p_cam.z() > 0.0)) {
        return kBehindCameraErrorPx;
    }
    Eigen::Vector2d projected;
    if (!cal.try_project(p_cam, &projected)) {
        return kBehindCameraErrorPx;
    }
    return (projected - pixel).norm();
}

/// One observation of a camera: its track and its pixel.
struct CameraObservation {
    std::size_t track = 0;
    Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
};

/// Everything the step needs about one camera.
struct CameraData {
    Calibration calibration;
    std::vector<CameraObservation> observations;
    bool usable = false;  ///< enabled, with a sensor and a keypoint set
};

struct Score {
    double median_px = std::numeric_limits<double>::quiet_NaN();
    std::size_t inliers = 0;
};

Score score_pose(const Calibration& cal, const AbsolutePose& pose,
                 const std::vector<Eigen::Vector3d>& world,
                 const std::vector<Eigen::Vector2d>& pixels, double inlier_px) {
    Score score;
    std::vector<double> errors;
    errors.reserve(world.size());
    for (std::size_t i = 0; i < world.size(); ++i) {
        const double e = reprojection_px(cal, pose, world[i], pixels[i]);
        errors.push_back(e);
        score.inliers += e <= inlier_px ? 1U : 0U;
    }
    score.median_px = median_of(std::move(errors));
    return score;
}

std::string describe(double value, const char* unit) {
    std::ostringstream out;
    out.precision(3);
    out << value << ' ' << unit;
    return out.str();
}

}  // namespace

PoseOutlierReport fix_pose_outliers(
    Chunk& chunk, const std::vector<std::pair<std::string, double>>& georef_rejected,
    const PoseOutlierOptions& options) {
    PoseOutlierReport report;
    if (!options.re_resect && !options.disable) {
        return report;
    }
    std::vector<Camera>& cameras = chunk.cameras();
    std::vector<Track>& tracks = chunk.tie_points().tracks;

    std::unordered_map<std::int32_t, const KeypointSet*> set_by_id;
    for (const KeypointSet& set : chunk.tie_points().keypoint_sets) {
        set_by_id[set.camera_id] = &set;
    }
    std::unordered_map<std::int32_t, std::size_t> position;  // camera id -> slot
    std::vector<CameraData> data(cameras.size());
    for (std::size_t i = 0; i < cameras.size(); ++i) {
        const Camera& camera = cameras[i];
        position[camera.id] = i;
        const auto set = set_by_id.find(camera.id);
        if (!camera.enabled || set == set_by_id.end() || camera.sensor_id < 0 ||
            camera.sensor_id >= static_cast<std::int32_t>(chunk.sensors().size())) {
            continue;
        }
        const std::int32_t effective = effective_sensor_id(chunk.sensors(), camera.sensor_id);
        data[i].calibration = sensor_pipeline_calibration(
            chunk.sensors()[static_cast<std::size_t>(effective)]);
        data[i].usable = true;
    }
    for (std::size_t t = 0; t < tracks.size(); ++t) {
        if (!tracks[t].point.has_value()) {
            continue;
        }
        for (const Observation& o : tracks[t].observations) {
            const auto slot = position.find(o.camera_id);
            if (slot == position.end() || !data[slot->second].usable) {
                continue;
            }
            const KeypointSet& set = *set_by_id.at(o.camera_id);
            if (o.keypoint_index >= set.keypoints.size()) {
                continue;
            }
            data[slot->second].observations.push_back(
                {t, keypoint_to_pixel(set.keypoints[o.keypoint_index])});
        }
    }

    // -- score every enabled camera against the block's own tie points ---------
    std::vector<double> camera_error(cameras.size(), std::numeric_limits<double>::quiet_NaN());
    std::vector<double> scored;
    for (std::size_t i = 0; i < cameras.size(); ++i) {
        if (!data[i].usable || data[i].observations.size() < options.min_observations) {
            continue;
        }
        const AbsolutePose pose = to_pose(cameras[i].pose);
        std::vector<double> errors;
        errors.reserve(data[i].observations.size());
        for (const CameraObservation& o : data[i].observations) {
            errors.push_back(
                reprojection_px(data[i].calibration, pose, *tracks[o.track].point, o.pixel));
        }
        camera_error[i] = median_of(std::move(errors));
        scored.push_back(camera_error[i]);
    }
    report.cameras_scored = scored.size();
    double bound = options.min_bound_px;
    if (!scored.empty()) {
        report.median_error_px = median_of(scored);
        if (scored.size() >= options.min_scored) {
            std::vector<double> deviation;
            for (const double e : scored) {
                deviation.push_back(std::abs(e - report.median_error_px));
            }
            bound = std::max(bound, report.median_error_px +
                                        options.mad_k * kMadToSigma * median_of(deviation));
        }
    }
    report.bound_px = bound;

    // -- candidates ----------------------------------------------------------
    std::unordered_map<std::string, double> georef_residual;
    for (const auto& [label, residual] : georef_rejected) {
        georef_residual[label] = residual;
    }
    const std::unordered_set<std::int32_t> allowed(options.only_cameras.begin(),
                                                   options.only_cameras.end());
    struct Candidate {
        std::size_t index = 0;
        std::string reason;
        double residual_m = 0.0;
        /// Flagged only by its reference, with a pose that reprojects within
        /// the bound: a bad tag, not a bad pose.
        bool pose_consistent = false;
    };
    std::vector<Candidate> from_reprojection;
    std::vector<Candidate> candidates;
    for (std::size_t i = 0; i < cameras.size(); ++i) {
        const Camera& camera = cameras[i];
        if (!data[i].usable || (!allowed.empty() && allowed.count(camera.id) == 0)) {
            continue;
        }
        std::string reason;
        const auto geo = georef_residual.find(camera.label);
        if (geo != georef_residual.end()) {
            reason = "georeference residual " + describe(geo->second, "m");
        }
        const bool over_bound = std::isfinite(camera_error[i]) && camera_error[i] > bound;
        if (over_bound) {
            if (!reason.empty()) {
                reason += " and ";
            }
            reason += "reprojection error " + describe(camera_error[i], "px") + " (bound " +
                      describe(bound, "px") + ")";
            if (geo == georef_residual.end()) {
                from_reprojection.push_back({i, reason, 0.0, false});
                continue;
            }
        }
        if (!reason.empty()) {
            const bool consistent = geo != georef_residual.end() &&
                                    std::isfinite(camera_error[i]) && !over_bound;
            candidates.push_back(
                {i, reason, geo != georef_residual.end() ? geo->second : 0.0, consistent});
        }
    }
    const std::size_t systemic_limit = std::max<std::size_t>(
        1, static_cast<std::size_t>(kMaxOutlierFraction * static_cast<double>(scored.size())));
    if (from_reprojection.size() > systemic_limit) {
        log(LogLevel::Warn) << "AlignCameras: " << from_reprojection.size() << " of "
                            << scored.size()
                            << " cameras reproject above the outlier bound; the block is bad as a "
                               "whole, so no pose is changed for reprojection error";
        from_reprojection.clear();
    }
    for (Candidate& c : from_reprojection) {
        candidates.push_back(std::move(c));
    }
    if (candidates.empty()) {
        return report;
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.index < b.index; });

    // Cameras still waiting to be judged never contribute to another's repair.
    std::unordered_set<std::size_t> pending;
    for (const Candidate& c : candidates) {
        pending.insert(c.index);
    }
    // Tracks seen by a changed camera, to triangulate again at the end.
    std::unordered_set<std::size_t> touched_tracks;

    for (const Candidate& candidate : candidates) {
        const std::size_t ci = candidate.index;
        Camera& camera = cameras[ci];
        const CameraData& own = data[ci];
        PoseOutlierAction action;
        action.label = camera.label;
        action.reason = candidate.reason;
        action.error_before_px = camera_error[ci];
        action.error_after_px = camera_error[ci];
        pending.erase(ci);

        bool resected = false;
        if (options.re_resect && own.observations.size() >= options.min_observations) {
            // Points triangulated from the other cameras only.
            std::vector<Eigen::Vector3d> world;
            std::vector<Eigen::Vector3d> bearings;
            std::vector<Eigen::Vector2d> pixels;
            for (const CameraObservation& o : own.observations) {
                std::vector<AbsolutePose> poses;
                std::vector<Eigen::Vector3d> rays;
                for (const Observation& other : tracks[o.track].observations) {
                    const auto slot = position.find(other.camera_id);
                    if (slot == position.end() || slot->second == ci ||
                        pending.count(slot->second) != 0 || !data[slot->second].usable ||
                        !cameras[slot->second].enabled) {
                        continue;
                    }
                    const KeypointSet& set = *set_by_id.at(other.camera_id);
                    if (other.keypoint_index >= set.keypoints.size()) {
                        continue;
                    }
                    poses.push_back(to_pose(cameras[slot->second].pose));
                    rays.push_back(data[slot->second].calibration.unproject(
                        keypoint_to_pixel(set.keypoints[other.keypoint_index])));
                }
                if (poses.size() < 2) {
                    continue;
                }
                const std::optional<Eigen::Vector3d> x =
                    triangulate_multiview(poses, rays, TriangulationOptions{});
                if (!x.has_value()) {
                    continue;
                }
                world.push_back(*x);
                bearings.push_back(own.calibration.unproject(o.pixel));
                pixels.push_back(o.pixel);
            }
            if (world.size() >= options.min_observations) {
                const double f = own.calibration.f > 0.0 ? own.calibration.f : 1.0;
                RansacOptions ransac;
                ransac.threshold_rad = options.inlier_px / f;
                ransac.seed = 0x5eedU ^ (static_cast<std::uint64_t>(camera.id) << 20);
                const AbsolutePoseResult fit =
                    estimate_absolute_pose_ransac(world, bearings, ransac);
                if (fit.success) {
                    // Local refinement: re-pick the inliers by pixel error and
                    // refine on them; keep the polish only if it holds the support.
                    AbsolutePose refined = fit.pose;
                    for (int pass = 0; pass < 2; ++pass) {
                        std::vector<Eigen::Vector3d> in_world;
                        std::vector<Eigen::Vector3d> in_bearings;
                        for (std::size_t i = 0; i < world.size(); ++i) {
                            if (reprojection_px(own.calibration, refined, world[i], pixels[i]) <=
                                options.inlier_px) {
                                in_world.push_back(world[i]);
                                in_bearings.push_back(bearings[i]);
                            }
                        }
                        if (in_world.size() < 4) {
                            break;
                        }
                        const AbsolutePose next =
                            refine_absolute_pose(refined, in_world, in_bearings);
                        const Score current =
                            score_pose(own.calibration, refined, world, pixels, options.inlier_px);
                        const Score polished =
                            score_pose(own.calibration, next, world, pixels, options.inlier_px);
                        if (polished.inliers < current.inliers) {
                            break;
                        }
                        refined = next;
                    }
                    const Score old_score = score_pose(own.calibration, to_pose(camera.pose),
                                                       world, pixels, options.inlier_px);
                    const Score new_score =
                        score_pose(own.calibration, refined, world, pixels, options.inlier_px);
                    action.error_before_px = old_score.median_px;
                    action.error_after_px = old_score.median_px;
                    action.inliers_before = old_score.inliers;
                    action.inliers_after = old_score.inliers;
                    const bool better =
                        new_score.inliers >= options.min_observations &&
                        new_score.inliers > old_score.inliers &&
                        static_cast<double>(new_score.inliers) >=
                            kMinInlierGain * static_cast<double>(old_score.inliers) &&
                        new_score.median_px <= options.inlier_px &&
                        new_score.median_px <= kMaxErrorRatio * old_score.median_px;
                    if (better) {
                        const Eigen::Vector3d old_centre = centre_of(camera.pose);
                        camera.pose = to_transform(refined);
                        action.kind = PoseOutlierAction::Kind::Resected;
                        action.error_after_px = new_score.median_px;
                        action.inliers_after = new_score.inliers;
                        action.moved_m = (centre_of(camera.pose) - old_centre).norm();
                        camera.location_covariance.setZero();
                        camera.rotation_covariance.setZero();
                        resected = true;
                    }
                }
            }
        }
        if (!resected && candidate.pose_consistent) {
            // Only the reference is off; the pose fits the block. Leave the camera.
            report.consistent_references.emplace_back(camera.label, candidate.residual_m);
            continue;
        }
        if (!resected && options.disable) {
            action.kind = PoseOutlierAction::Kind::Disabled;
            camera.enabled = false;
            camera.pose = Transform::Identity();
            camera.location_covariance.setZero();
            camera.rotation_covariance.setZero();
        }
        if (action.kind != PoseOutlierAction::Kind::Unchanged) {
            for (const CameraObservation& o : own.observations) {
                touched_tracks.insert(o.track);
            }
        }
        report.actions.push_back(std::move(action));
    }

    // -- triangulate again the tracks a changed camera sees ---------------------
    // The old points were solved with the outlier's pose. A point still seen by
    // two or more enabled cameras is recomputed from them; one that is not is
    // dropped (no valid point), as for any track with fewer than two views.
    std::vector<std::size_t> ordered(touched_tracks.begin(), touched_tracks.end());
    std::sort(ordered.begin(), ordered.end());
    for (const std::size_t t : ordered) {
        std::vector<AbsolutePose> poses;
        std::vector<Eigen::Vector3d> rays;
        for (const Observation& o : tracks[t].observations) {
            const auto slot = position.find(o.camera_id);
            if (slot == position.end() || !data[slot->second].usable ||
                !cameras[slot->second].enabled) {
                continue;
            }
            const KeypointSet& set = *set_by_id.at(o.camera_id);
            if (o.keypoint_index >= set.keypoints.size()) {
                continue;
            }
            poses.push_back(to_pose(cameras[slot->second].pose));
            rays.push_back(data[slot->second].calibration.unproject(
                keypoint_to_pixel(set.keypoints[o.keypoint_index])));
        }
        if (poses.size() < 2) {
            tracks[t].point.reset();
            tracks[t].covariance.reset();
            continue;
        }
        // A track whose geometry is too weak to triangulate again keeps its point.
        const std::optional<Eigen::Vector3d> x =
            triangulate_multiview(poses, rays, TriangulationOptions{});
        if (x.has_value()) {
            tracks[t].point = x;
            tracks[t].covariance.reset();
        }
    }
    return report;
}

}  // namespace alphashape::sfm
