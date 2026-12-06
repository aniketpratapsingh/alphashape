#include "common/algorithm/sfm/tiepoint_ops.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>

#include "base/utils/error.hpp"
#include "common/algorithm/sfm/absolute_pose.hpp"
#include "common/algorithm/sfm/triangulation.hpp"
#include "common/commands/model_commands.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::sfm {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// Floor on the robust sigma of the reprojection errors (pixels). A synthetic or
/// very clean block can have a median absolute deviation of ~0; without a floor
/// the outlier rule would then cut at the median and drop half the good points.
constexpr double kMinRobustSigmaPx = 0.1;
/// MAD -> sigma for normally distributed data.
constexpr double kMadToSigma = 1.4826;
/// Automatic duplicate distance, as a fraction of the median nearest-neighbour
/// spacing. A distance of one or two spacings would call most of a uniformly
/// spread cloud "duplicate"; a tenth only catches points that are the same
/// physical point reconstructed twice.
constexpr double kAutoDuplicateSpacingFraction = 0.1;
/// Points sampled when estimating the median point spacing.
constexpr std::size_t kSpacingSamples = 2000;

/// What the criteria need to know about one enabled camera.
struct CameraView {
    const Calibration* calibration = nullptr;
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    const KeypointSet* keypoints = nullptr;
};

class CameraViews {
public:
    explicit CameraViews(const Chunk& chunk) {
        const TiePoints& tie_points = chunk.tie_points();
        // A slave sensor borrows its master's calibration, so a broken link is
        // a hard error before any observation is read.
        validate_sensor_masters(chunk.sensors());
        views_.reserve(chunk.cameras().size());
        for (const Camera& camera : chunk.cameras()) {
            const KeypointSet* set = tie_points.find_by_camera(camera.id);
            if (!camera.enabled || set == nullptr || camera.sensor_id < 0 ||
                camera.sensor_id >= static_cast<std::int32_t>(chunk.sensors().size())) {
                continue;
            }
            CameraView view;
            view.calibration =
                &chunk.sensors()[static_cast<std::size_t>(
                                     effective_sensor_id(chunk.sensors(), camera.sensor_id))]
                     .calibration;
            view.rotation = camera.pose.block<3, 3>(0, 0);
            view.translation = camera.pose.block<3, 1>(0, 3);
            view.keypoints = set;
            views_.emplace(camera.id, view);
        }
    }

    const CameraView* find(std::int32_t camera_id) const {
        const auto it = views_.find(camera_id);
        return it == views_.end() ? nullptr : &it->second;
    }

private:
    std::unordered_map<std::int32_t, CameraView> views_;
};

/// The keypoint an observation refers to, or null when it does not resolve.
const Keypoint* observed_keypoint(const CameraView& view, const Observation& observation) {
    if (static_cast<std::size_t>(observation.keypoint_index) >= view.keypoints->keypoints.size()) {
        return nullptr;
    }
    return &view.keypoints->keypoints[observation.keypoint_index];
}

/// Pixel distance between the keypoint and the projection of `point`; +inf when
/// the point is behind the camera or the model cannot project it.
double observation_error(const CameraView& view, const Keypoint& keypoint,
                         const Eigen::Vector3d& point) {
    const Eigen::Vector3d x_cam = view.rotation * point + view.translation;
    if (!(x_cam.z() > 0.0)) {
        return kInf;
    }
    try {
        const Eigen::Vector2d pixel(static_cast<double>(keypoint.x) + 0.5,
                                    static_cast<double>(keypoint.y) + 0.5);
        const double error = (view.calibration->project(x_cam) - pixel).norm();
        return std::isfinite(error) ? error : kInf;
    } catch (const std::exception&) {
        return kInf;
    }
}

double reprojection_value(const CameraViews& views, const Track& track) {
    if (!track.point.has_value()) {
        return kNaN;
    }
    double worst = kNaN;
    for (const Observation& observation : track.observations) {
        const CameraView* view = views.find(observation.camera_id);
        if (view == nullptr) {
            continue;
        }
        const Keypoint* keypoint = observed_keypoint(*view, observation);
        if (keypoint == nullptr) {
            continue;
        }
        const double error = observation_error(*view, *keypoint, *track.point);
        if (std::isnan(worst) || error > worst) {
            worst = error;
        }
    }
    return worst;
}

double uncertainty_value(const CameraViews& views, const Track& track) {
    if (!track.point.has_value()) {
        return kNaN;
    }
    // Information matrix of the point from the viewing rays: each ray constrains
    // the two directions across it, with weight 1 / distance^2 (pixel noise is
    // proportional to the angular error). Its eigenvalue spread is the squared
    // axis ratio of the error ellipsoid.
    Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
    std::size_t resolved = 0;
    for (const Observation& observation : track.observations) {
        const CameraView* view = views.find(observation.camera_id);
        if (view == nullptr) {
            continue;
        }
        const Eigen::Vector3d centre = -(view->rotation.transpose() * view->translation);
        const Eigen::Vector3d ray = *track.point - centre;
        const double distance = ray.norm();
        if (!(distance > 0.0) || !std::isfinite(distance)) {
            return kInf;
        }
        const Eigen::Vector3d direction = ray / distance;
        information += (Eigen::Matrix3d::Identity() - direction * direction.transpose()) /
                       (distance * distance);
        ++resolved;
    }
    if (resolved < 2U) {
        return kNaN;
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(information,
                                                                 Eigen::EigenvaluesOnly);
    const double smallest = solver.eigenvalues()(0);
    const double largest = solver.eigenvalues()(2);
    if (!(largest > 0.0) || !std::isfinite(largest)) {
        return kNaN;
    }
    if (smallest <= largest * 1e-12) {
        return kInf;
    }
    return std::sqrt(largest / smallest);
}

double accuracy_value(const CameraViews& views, const Track& track) {
    if (!track.point.has_value()) {
        return kNaN;
    }
    double sum = 0.0;
    std::size_t count = 0;
    for (const Observation& observation : track.observations) {
        const CameraView* view = views.find(observation.camera_id);
        if (view == nullptr) {
            continue;
        }
        const Keypoint* keypoint = observed_keypoint(*view, observation);
        if (keypoint == nullptr) {
            continue;
        }
        sum += static_cast<double>(keypoint->scale);
        ++count;
    }
    return count == 0 ? kNaN : sum / static_cast<double>(count);
}

/// Median of a copy (mean of the two middle values for an even count).
double median_of(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    const std::size_t middle = values.size() / 2U;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle),
                     values.end());
    const double upper = values[middle];
    if (values.size() % 2U == 1U) {
        return upper;
    }
    const double lower =
        *std::max_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle));
    return 0.5 * (lower + upper);
}

// --- spatial hash -------------------------------------------------------------

std::int64_t cell_coordinate(double value, double cell) {
    const double scaled = std::floor(value / cell);
    return static_cast<std::int64_t>(std::clamp(scaled, -1e18, 1e18));
}

std::uint64_t cell_hash(std::int64_t x, std::int64_t y, std::int64_t z) {
    std::uint64_t h = static_cast<std::uint64_t>(x) * 0x9E3779B185EBCA87ULL;
    h ^= static_cast<std::uint64_t>(y) * 0xC2B2AE3D27D4EB4FULL + (h << 6) + (h >> 2);
    h ^= static_cast<std::uint64_t>(z) * 0x165667B19E3779F9ULL + (h << 6) + (h >> 2);
    return h;
}

/// Points bucketed into cubic cells. A hash collision only adds candidates, and
/// every caller checks the distance, so collisions cost time, never correctness.
class PointGrid {
public:
    explicit PointGrid(double cell) : cell_(cell) {}

    void insert(std::size_t id, const Eigen::Vector3d& p) {
        cells_[key_of(p)].push_back(id);
    }

    /// Calls `visit(id)` for every stored id in the 27 cells around `p`; stops
    /// when `visit` returns true. Returns whether it stopped early.
    template <typename Visit>
    bool any_near(const Eigen::Vector3d& p, Visit&& visit) const {
        const std::int64_t cx = cell_coordinate(p.x(), cell_);
        const std::int64_t cy = cell_coordinate(p.y(), cell_);
        const std::int64_t cz = cell_coordinate(p.z(), cell_);
        for (std::int64_t dx = -1; dx <= 1; ++dx) {
            for (std::int64_t dy = -1; dy <= 1; ++dy) {
                for (std::int64_t dz = -1; dz <= 1; ++dz) {
                    const auto it = cells_.find(cell_hash(cx + dx, cy + dy, cz + dz));
                    if (it == cells_.end()) {
                        continue;
                    }
                    for (const std::size_t id : it->second) {
                        if (visit(id)) {
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }

private:
    std::uint64_t key_of(const Eigen::Vector3d& p) const {
        return cell_hash(cell_coordinate(p.x(), cell_), cell_coordinate(p.y(), cell_),
                         cell_coordinate(p.z(), cell_));
    }

    double cell_;
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> cells_;
};

/// Median nearest-neighbour distance of a point set, estimated on a sample of
/// at most kSpacingSamples points. 0 when it cannot be estimated.
double median_point_spacing(const std::vector<Eigen::Vector3d>& points) {
    const std::size_t count = points.size();
    if (count < 2U) {
        return 0.0;
    }
    Eigen::Vector3d low = points.front();
    Eigen::Vector3d high = points.front();
    for (const Eigen::Vector3d& p : points) {
        low = low.cwiseMin(p);
        high = high.cwiseMax(p);
    }
    const double extent = (high - low).maxCoeff();
    // About one point per cell on a volumetric spread; a flat or linear spread
    // gets denser cells, which only costs a few more candidates per query.
    const double cell = extent / std::max(1.0, std::cbrt(static_cast<double>(count)));
    if (!(cell > 0.0) || !std::isfinite(cell)) {
        return 0.0;
    }
    PointGrid grid(cell);
    for (std::size_t i = 0; i < count; ++i) {
        grid.insert(i, points[i]);
    }
    const std::size_t step = std::max<std::size_t>(1U, count / kSpacingSamples);
    std::vector<double> nearest;
    for (std::size_t i = 0; i < count; i += step) {
        double best = kInf;
        grid.any_near(points[i], [&](std::size_t other) {
            if (other != i) {
                best = std::min(best, (points[other] - points[i]).norm());
            }
            return false;
        });
        if (std::isfinite(best)) {
            nearest.push_back(best);
        }
    }
    return nearest.empty() ? 0.0 : median_of(std::move(nearest));
}

/// Scale of the chunk transform (local length -> world length).
double chunk_scale(const Chunk& chunk) {
    const double det = chunk.transform().block<3, 3>(0, 0).determinant();
    const double scale = std::cbrt(std::abs(det));
    return (std::isfinite(scale) && scale > 0.0) ? scale : 1.0;
}

}  // namespace

const char* tie_point_criterion_name(TiePointCriterion criterion) {
    switch (criterion) {
        case TiePointCriterion::ReprojectionError:
            return "ReprojectionError";
        case TiePointCriterion::ReconstructionUncertainty:
            return "ReconstructionUncertainty";
        case TiePointCriterion::ImageCount:
            return "ImageCount";
        case TiePointCriterion::ProjectionAccuracy:
            return "ProjectionAccuracy";
    }
    return "ReprojectionError";
}

std::optional<TiePointCriterion> parse_tie_point_criterion(const std::string& text) {
    std::string key;
    for (const char c : text) {
        if (std::isalnum(static_cast<unsigned char>(c)) != 0) {
            key.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
    }
    if (key == "reprojectionerror") {
        return TiePointCriterion::ReprojectionError;
    }
    if (key == "reconstructionuncertainty") {
        return TiePointCriterion::ReconstructionUncertainty;
    }
    if (key == "imagecount") {
        return TiePointCriterion::ImageCount;
    }
    if (key == "projectionaccuracy") {
        return TiePointCriterion::ProjectionAccuracy;
    }
    return std::nullopt;
}

std::vector<double> tie_point_criterion_values(const Chunk& chunk, TiePointCriterion criterion) {
    const std::vector<Track>& tracks = chunk.tie_points().tracks;
    std::vector<double> values(tracks.size(), kNaN);
    if (criterion == TiePointCriterion::ImageCount) {
        for (std::size_t i = 0; i < tracks.size(); ++i) {
            values[i] = static_cast<double>(tracks[i].observations.size());
        }
        return values;
    }
    const CameraViews views(chunk);
    for (std::size_t i = 0; i < tracks.size(); ++i) {
        switch (criterion) {
            case TiePointCriterion::ReprojectionError:
                values[i] = reprojection_value(views, tracks[i]);
                break;
            case TiePointCriterion::ReconstructionUncertainty:
                values[i] = uncertainty_value(views, tracks[i]);
                break;
            case TiePointCriterion::ProjectionAccuracy:
                values[i] = accuracy_value(views, tracks[i]);
                break;
            case TiePointCriterion::ImageCount:
                break;
        }
    }
    return values;
}

std::vector<std::size_t> tracks_above_threshold(const std::vector<double>& values,
                                                double threshold) {
    std::vector<std::size_t> picked;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (values[i] > threshold) {  // false for NaN
            picked.push_back(i);
        }
    }
    return picked;
}

std::vector<bool> select_tracks_to_clean(const Chunk& chunk, const CleanTiePointsOptions& options,
                                         CleanTiePointsReport* report) {
    if (!std::isfinite(options.max_reprojection_px)) {
        throw ValueError("CleanTiePoints: max_reprojection_px must be finite");
    }
    if (options.min_track_length < 0 || options.max_track_length < 0) {
        throw ValueError("CleanTiePoints: track length limits must be >= 0");
    }
    if (!std::isfinite(options.duplicate_distance_m) || options.duplicate_distance_m < 0.0) {
        throw ValueError("CleanTiePoints: duplicate_distance_m must be finite and >= 0");
    }
    if (options.remove_outliers && (!std::isfinite(options.outlier_mad) || !(options.outlier_mad > 0.0))) {
        throw ValueError("CleanTiePoints: outlier_mad must be finite and positive");
    }

    const std::vector<Track>& tracks = chunk.tie_points().tracks;
    const std::size_t count = tracks.size();
    std::vector<bool> remove(count, false);
    CleanTiePointsReport local;
    local.total = count;
    if (count == 0U) {
        if (report != nullptr) {
            *report = local;
        }
        return remove;
    }

    // 1. Track length.
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t length = tracks[i].observations.size();
        const bool too_short = length < static_cast<std::size_t>(options.min_track_length);
        const bool too_long = options.max_track_length > 0 &&
                              length > static_cast<std::size_t>(options.max_track_length);
        if (too_short || too_long) {
            remove[i] = true;
            ++local.removed_length;
        }
    }

    const std::vector<double> errors =
        tie_point_criterion_values(chunk, TiePointCriterion::ReprojectionError);

    // 2. Reprojection error.
    if (options.max_reprojection_px > 0.0) {
        for (std::size_t i = 0; i < count; ++i) {
            if (!remove[i] && errors[i] > options.max_reprojection_px) {
                remove[i] = true;
                ++local.removed_reprojection;
            }
        }
    }

    // 3. Robust-sigma outliers among what is left.
    if (options.remove_outliers) {
        std::vector<double> finite;
        for (std::size_t i = 0; i < count; ++i) {
            if (!remove[i] && std::isfinite(errors[i])) {
                finite.push_back(errors[i]);
            }
        }
        if (!finite.empty()) {
            const double centre = median_of(finite);
            for (double& value : finite) {
                value = std::abs(value - centre);
            }
            const double sigma = std::max(kMadToSigma * median_of(std::move(finite)),
                                          kMinRobustSigmaPx);
            const double cut = centre + options.outlier_mad * sigma;
            for (std::size_t i = 0; i < count; ++i) {
                if (!remove[i] && errors[i] > cut) {
                    remove[i] = true;
                    ++local.removed_outliers;
                }
            }
        }
    }

    // 4. Near-duplicate points: the longest (then best-fitting) track of a
    // cluster survives.
    if (options.remove_duplicates) {
        std::vector<std::size_t> order;
        std::vector<Eigen::Vector3d> points;
        for (std::size_t i = 0; i < count; ++i) {
            if (!remove[i] && tracks[i].point.has_value() && tracks[i].point->allFinite()) {
                order.push_back(i);
                points.push_back(*tracks[i].point);
            }
        }
        double distance = options.duplicate_distance_m > 0.0
                              ? options.duplicate_distance_m / chunk_scale(chunk)
                              : kAutoDuplicateSpacingFraction * median_point_spacing(points);
        if (distance > 0.0 && std::isfinite(distance)) {
            local.duplicate_distance = distance;
            const auto error_key = [&errors](std::size_t i) {
                return std::isnan(errors[i]) ? kInf : errors[i];
            };
            std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                const std::size_t length_a = tracks[a].observations.size();
                const std::size_t length_b = tracks[b].observations.size();
                if (length_a != length_b) {
                    return length_a > length_b;
                }
                const double error_a = error_key(a);
                const double error_b = error_key(b);
                if (error_a != error_b) {
                    return error_a < error_b;
                }
                return a < b;
            });
            PointGrid grid(distance);
            for (const std::size_t i : order) {
                const Eigen::Vector3d& p = *tracks[i].point;
                const bool duplicate = grid.any_near(p, [&](std::size_t other) {
                    return (*tracks[other].point - p).norm() <= distance;
                });
                if (duplicate) {
                    remove[i] = true;
                    ++local.removed_duplicates;
                } else {
                    grid.insert(i, p);
                }
            }
        }
    }

    local.kept = count - local.removed_length - local.removed_reprojection -
                 local.removed_outliers - local.removed_duplicates;
    if (report != nullptr) {
        *report = local;
    }
    return remove;
}

std::vector<bool> select_tracks_to_thin(const Chunk& chunk, const ThinTiePointsOptions& options) {
    if (options.min_track_length < 0) {
        throw ValueError("ThinTiePoints: min_track_length must be >= 0");
    }
    const std::vector<Track>& tracks = chunk.tie_points().tracks;
    const std::size_t count = tracks.size();
    std::vector<bool> keep(count, false);
    std::vector<bool> eligible(count, false);
    for (std::size_t i = 0; i < count; ++i) {
        eligible[i] = tracks[i].observations.size() >=
                      static_cast<std::size_t>(options.min_track_length);
    }
    if (options.max_points_per_camera == 0U) {
        for (std::size_t i = 0; i < count; ++i) {
            keep[i] = eligible[i];
        }
    } else {
        const CameraViews views(chunk);
        // Widest viewing angle of each eligible track; 0 without a point.
        std::vector<double> angle(count, 0.0);
        std::map<std::int32_t, std::vector<std::size_t>> by_camera;
        for (std::size_t i = 0; i < count; ++i) {
            if (!eligible[i]) {
                continue;
            }
            std::vector<AbsolutePose> poses;
            for (const Observation& observation : tracks[i].observations) {
                by_camera[observation.camera_id].push_back(i);
                if (const CameraView* view = views.find(observation.camera_id)) {
                    AbsolutePose pose;
                    pose.R = view->rotation;
                    pose.t = view->translation;
                    poses.push_back(pose);
                }
            }
            if (tracks[i].point.has_value() && poses.size() >= 2U) {
                const double parallax = max_parallax(poses, *tracks[i].point);
                angle[i] = std::isfinite(parallax) ? parallax : 0.0;
            }
        }
        for (auto& entry : by_camera) {
            std::vector<std::size_t>& list = entry.second;
            const auto better = [&](std::size_t a, std::size_t b) {
                const std::size_t length_a = tracks[a].observations.size();
                const std::size_t length_b = tracks[b].observations.size();
                if (length_a != length_b) {
                    return length_a > length_b;
                }
                if (angle[a] != angle[b]) {
                    return angle[a] > angle[b];
                }
                return a < b;
            };
            const std::size_t take = std::min(options.max_points_per_camera, list.size());
            std::partial_sort(list.begin(), list.begin() + static_cast<std::ptrdiff_t>(take),
                              list.end(), better);
            for (std::size_t k = 0; k < take; ++k) {
                keep[list[k]] = true;
            }
        }
    }
    std::vector<bool> remove(count, false);
    for (std::size_t i = 0; i < count; ++i) {
        remove[i] = !keep[i];
    }
    return remove;
}

std::vector<bool> select_tracks_to_filter(const Chunk& chunk,
                                          const FilterTiePointsOptions& options) {
    if (options.count_min < 0 || options.count_max < 0) {
        throw ValueError("FilterTiePoints: count limits must be >= 0");
    }
    if (options.count_max > 0 && options.count_min > options.count_max) {
        throw ValueError("FilterTiePoints: count_min exceeds count_max");
    }
    std::unordered_set<std::int32_t> images(options.images.begin(), options.images.end());
    std::unordered_set<std::int32_t> group(options.group_cameras.begin(),
                                           options.group_cameras.end());
    std::unordered_set<std::int32_t> selected;
    if (options.by_selection) {
        for (const Camera& camera : chunk.cameras()) {
            if (camera.selected) {
                selected.insert(camera.id);
            }
        }
    }
    const auto sees_any = [](const Track& track, const std::unordered_set<std::int32_t>& wanted) {
        for (const Observation& observation : track.observations) {
            if (wanted.count(observation.camera_id) != 0U) {
                return true;
            }
        }
        return false;
    };
    const std::vector<Track>& tracks = chunk.tie_points().tracks;
    std::vector<bool> remove(tracks.size(), false);
    for (std::size_t i = 0; i < tracks.size(); ++i) {
        const Track& track = tracks[i];
        const std::size_t length = track.observations.size();
        bool keep = true;
        if (options.by_images && !sees_any(track, images)) {
            keep = false;
        }
        if (options.by_group && !sees_any(track, group)) {
            keep = false;
        }
        if (options.by_selection && !sees_any(track, selected)) {
            keep = false;
        }
        if (options.count_min > 0 && length < static_cast<std::size_t>(options.count_min)) {
            keep = false;
        }
        if (options.count_max > 0 && length > static_cast<std::size_t>(options.count_max)) {
            keep = false;
        }
        remove[i] = !keep;
    }
    return remove;
}

std::size_t count_flags(const std::vector<bool>& flags) {
    return static_cast<std::size_t>(std::count(flags.begin(), flags.end(), true));
}

std::unique_ptr<AbstractCommand> plan_remove_tracks(
    const Chunk& chunk, const std::vector<bool>& remove,
    const std::vector<std::pair<std::string, std::string>>& meta, const std::string& label) {
    if (remove.size() != chunk.tie_points().tracks.size()) {
        throw ValueError("plan_remove_tracks: one flag per track is required");
    }
    if (count_flags(remove) == 0U) {
        return nullptr;
    }
    ChunkPoseState state = capture_chunk_pose_state(chunk);
    std::vector<Track> kept;
    kept.reserve(state.tracks.size());
    for (std::size_t i = 0; i < state.tracks.size(); ++i) {
        if (!remove[i]) {
            kept.push_back(std::move(state.tracks[i]));
        }
    }
    state.tracks = std::move(kept);
    for (const auto& entry : meta) {
        bool replaced = false;
        for (auto& item : state.meta) {
            if (item.first == entry.first) {
                item.second = entry.second;
                replaced = true;
                break;
            }
        }
        if (!replaced) {
            state.meta.push_back(entry);
        }
    }
    return make_set_chunk_pose_state_command(chunk.id(), std::move(state), label);
}

}  // namespace alphashape::sfm
