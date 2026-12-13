#include "common/algorithm/stereo/view_selection.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "base/algorithm/kdtree.hpp"
#include "base/utils/error.hpp"

namespace alphashape::stereo {
namespace {

// The valid options range and the depth-band margins live here as named
// constants so the intent is explicit and the tests can cite them.
//
// Depth range: we take the 2nd/98th percentile of the observed depth samples
// and then widen the band outward by these margins so the matcher still has
// headroom for points that sit just beyond the tie-point cloud. The margins are
// ours: a modest 0.75x / 1.33x around the inner
// band, which is wide enough not to clip the cloud and tight enough to exclude
// gross outliers a bad tie point might introduce.
constexpr double kDepthLowMargin = 0.75;
constexpr double kDepthHighMargin = 1.33;

// A neighbour list longer than this is almost certainly a mistake, and the
// header reserves the top of the range, so reject it up front.
constexpr int kMaxNeighborsExclusive = 256;

// Rays shorter than this (in chunk-local units) carry no usable direction and
// the camera centre effectively coincides with the point; skip such a sample.
constexpr double kMinRayLength = 1e-9;

// Stage-1 candidates are chosen among this many times `candidate_pool` of the
// spatially nearest camera centres: the k-d tree returns the nearest centres by
// distance alone, and the distance ratio (which also weighs viewing direction and
// capture distance) then picks the pool from that wider set.
constexpr int kKdQueryFactor = 4;

// The viewing-direction cosine in the distance ratio is clamped from below so a
// near-perpendicular camera gets a large but finite ratio rather than infinity.
constexpr double kMinViewCosine = 0.1;

// A tile's frustum bound is padded by this fraction of the neighbour's image size.
constexpr double kTilePadFraction = 0.02;

// An ordered (reference, neighbour) pair, used as the accumulation key.
struct PairKey {
    std::int32_t reference = 0;
    std::int32_t neighbour = 0;

    bool operator==(const PairKey& other) const {
        return reference == other.reference && neighbour == other.neighbour;
    }
};

struct PairKeyHash {
    std::size_t operator()(const PairKey& key) const noexcept {
        const auto a = static_cast<std::uint64_t>(static_cast<std::uint32_t>(key.reference));
        const auto b = static_cast<std::uint64_t>(static_cast<std::uint32_t>(key.neighbour));
        // The pair packed into one word, then mixed (splitmix64 finaliser): a table
        // that masks the low bits would otherwise see only the neighbour id, and every
        // reference sharing a neighbour would land in one bucket chain.
        std::uint64_t x = (a << 32) ^ b;
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return static_cast<std::size_t>(x);
    }
};

struct PairStats {
    int count = 0;    // tracks whose triangulation angle fell inside the window
    double score = 0.0;
};

/// Camera centre C = -R^T t for a world->camera pose.
Eigen::Vector3d camera_centre(const Camera& camera) {
    const Eigen::Matrix3d r = camera.pose.topLeftCorner<3, 3>();
    const Eigen::Vector3d t = camera.pose.topRightCorner<3, 1>();
    return -r.transpose() * t;
}

/// Triangulation angle in degrees between the two viewing rays at `point`,
/// or -1 when either ray is degenerate.
double triangulation_angle_deg(const Eigen::Vector3d& centre_a,
                               const Eigen::Vector3d& centre_b,
                               const Eigen::Vector3d& point) {
    const Eigen::Vector3d ray_a = point - centre_a;
    const Eigen::Vector3d ray_b = point - centre_b;
    const double norm_a = ray_a.norm();
    const double norm_b = ray_b.norm();
    if (norm_a < kMinRayLength || norm_b < kMinRayLength) {
        return -1.0;
    }
    double cosine = ray_a.dot(ray_b) / (norm_a * norm_b);
    cosine = std::clamp(cosine, -1.0, 1.0);
    return std::acos(cosine) * 180.0 / 3.14159265358979323846;
}

/// Nearest-rank percentile of `samples` on the (n-1) scaling. Reorders
/// `samples`; `samples` must be non-empty.
double percentile_in_place(std::vector<double>& samples, double fraction) {
    const std::size_t n = samples.size();
    const auto idx = static_cast<std::size_t>(
        std::llround(fraction * static_cast<double>(n - 1)));
    const std::size_t clamped = std::min(idx, n - 1);
    std::nth_element(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(clamped),
                     samples.end());
    return samples[clamped];
}

void validate_options(const ViewSelectionOptions& options) {
    if (options.max_neighbors < 1 || options.max_neighbors >= kMaxNeighborsExclusive) {
        throw ValueError("stereo::select_views: max_neighbors must be in [1, 256)");
    }
    if (options.candidate_pool < 1) {
        throw ValueError("stereo::select_views: candidate_pool must be >= 1");
    }
    if (options.prefilter_min_cameras < 0) {
        throw ValueError("stereo::select_views: prefilter_min_cameras must be >= 0");
    }
    if (options.min_common_points < 1) {
        throw ValueError("stereo::select_views: min_common_points must be >= 1");
    }
    if (!(options.min_angle_deg >= 0.0 && options.min_angle_deg < options.max_angle_deg &&
          options.max_angle_deg <= 180.0)) {
        throw ValueError(
            "stereo::select_views: require 0 <= min_angle_deg < max_angle_deg <= 180");
    }
}

std::size_t enabled_camera_count(const Chunk& chunk) {
    std::size_t count = 0;
    for (const Camera& camera : chunk.cameras()) {
        if (camera.enabled) {
            ++count;
        }
    }
    return count;
}

/// Per-camera data the narrowed path needs.
struct PrefilterInputs {
    std::vector<std::vector<std::uint32_t>> tracks_of;  // tracks_of[camera index], ascending
};

}  // namespace

bool spatial_prefilter_active(const Chunk& chunk, const ViewSelectionOptions& options) {
    switch (options.spatial_prefilter) {
        case SpatialPrefilter::On:
            return true;
        case SpatialPrefilter::Off:
            return false;
        case SpatialPrefilter::Auto:
            break;
    }
    return enabled_camera_count(chunk) > static_cast<std::size_t>(options.prefilter_min_cameras);
}

std::vector<ViewNeighbourhood> select_views(const Chunk& chunk,
                                            const ViewSelectionOptions& options) {
    validate_options(options);

    const std::vector<Camera>& cameras = chunk.cameras();

    // Camera id -> index into `cameras`, plus the centre and depth samples per
    // enabled camera. Only aligned (enabled) cameras participate; a disabled
    // camera is neither an output row nor a candidate neighbour.
    std::unordered_map<std::int32_t, std::size_t> index_of_enabled;
    std::vector<bool> enabled(cameras.size(), false);
    std::vector<Eigen::Vector3d> centre(cameras.size(), Eigen::Vector3d::Zero());
    std::vector<std::vector<double>> depths(cameras.size());

    for (std::size_t i = 0; i < cameras.size(); ++i) {
        if (!cameras[i].enabled) {
            continue;
        }
        enabled[i] = true;
        index_of_enabled.emplace(cameras[i].id, i);
        centre[i] = camera_centre(cameras[i]);
    }

    // Pair accumulation: for every track with a point, every ordered pair of
    // enabled cameras observing it gets a triangulation-angle test, and inside
    // the window the pair's count increments and its score gains a weight. The
    // weight is 1.0 per in-window track ("keep it simple", per the brief): a
    // pair's score is then its in-window shared-point count, which already
    // ranks a pair with more usable overlap above one with less.
    std::unordered_map<PairKey, PairStats, PairKeyHash> pairs;
    const bool prefilter = spatial_prefilter_active(chunk, options);
    PrefilterInputs prefilter_inputs;
    if (prefilter) {
        prefilter_inputs.tracks_of.resize(cameras.size());
    }

    const std::vector<Track>& tracks = chunk.tie_points().tracks;
    for (std::size_t track_index = 0; track_index < tracks.size(); ++track_index) {
        const Track& track = tracks[track_index];
        if (!track.point.has_value()) {
            continue;
        }
        const Eigen::Vector3d point = *track.point;

        // Observations carry a camera id; project each onto our enabled index
        // and keep the ones that are aligned. Depth samples feed the range.
        std::vector<std::pair<std::int32_t, std::size_t>> observed;
        observed.reserve(track.observations.size());
        for (const Observation& observation : track.observations) {
            const auto found = index_of_enabled.find(observation.camera_id);
            if (found == index_of_enabled.end()) {
                continue;
            }
            observed.emplace_back(observation.camera_id, found->second);
        }
        if (observed.size() < 2) {
            continue;
        }

        for (const auto& observation : observed) {
            depths[observation.second].push_back((point - centre[observation.second]).norm());
        }

        if (prefilter) {
            // Pairs are scored per reference camera below, from these lists.
            for (const auto& observation : observed) {
                std::vector<std::uint32_t>& list = prefilter_inputs.tracks_of[observation.second];
                if (list.empty() || list.back() != static_cast<std::uint32_t>(track_index)) {
                    list.push_back(static_cast<std::uint32_t>(track_index));
                }
            }
            continue;
        }

        for (std::size_t a = 0; a < observed.size(); ++a) {
            for (std::size_t b = 0; b < observed.size(); ++b) {
                if (a == b) {
                    continue;
                }
                const std::int32_t id_a = observed[a].first;
                const std::int32_t id_b = observed[b].first;
                const double angle = triangulation_angle_deg(
                    centre[observed[a].second], centre[observed[b].second], point);
                if (angle < 0.0 || angle < options.min_angle_deg ||
                    angle > options.max_angle_deg) {
                    continue;
                }
                PairStats& stats = pairs[{id_a, id_b}];
                stats.count += 1;
                stats.score += 1.0;  // one in-window track == one unit of weight
            }
        }
    }

    // Narrowed path. Stage 1: the `candidate_pool` cameras with the smallest
    //   distance_ratio = centre_distance / (mean_capture_distance * cos(view angle)),
    // where the mean capture distance is the reference camera's mean observed depth and
    // the view angle is the angle between the two optical axes (a camera facing away,
    // angle >= 90 degrees, is skipped; the cosine is clamped at kMinViewCosine). The
    // candidates are looked up with the k-d tree over camera centres: the
    // kKdQueryFactor * candidate_pool nearest centres are scored with the ratio and the
    // best `candidate_pool` kept (ties by camera id). Stage 2: for each candidate, the
    // tracks it shares with the reference are found through a stamp array holding the
    // reference's track set (built once per reference), and the in-window count and
    // score are accumulated exactly as in the all-pairs path.
    KdTree centre_tree;
    std::vector<std::size_t> tree_to_camera;
    std::vector<Eigen::Vector3d> forward(cameras.size(), Eigen::Vector3d::UnitZ());
    std::vector<double> mean_depth(cameras.size(), 0.0);
    std::vector<std::uint32_t> stamp;
    if (prefilter) {
        std::vector<Eigen::Vector3d> tree_points;
        for (std::size_t i = 0; i < cameras.size(); ++i) {
            if (!enabled[i]) {
                continue;
            }
            tree_to_camera.push_back(i);
            tree_points.push_back(centre[i]);
            const Eigen::Matrix3d r = cameras[i].pose.topLeftCorner<3, 3>();
            forward[i] = r.row(2).transpose();
            double sum = 0.0;
            for (const double d : depths[i]) {
                sum += d;
            }
            mean_depth[i] = depths[i].empty() ? 0.0 : sum / static_cast<double>(depths[i].size());
        }
        centre_tree = KdTree::build(tree_points);
        stamp.assign(tracks.size(), 0U);
    }

    std::uint32_t stamp_value = 0;
    const auto narrowed_candidates = [&](std::size_t i) {
        std::vector<std::pair<std::int32_t, double>> out;
        const std::vector<std::uint32_t>& own = prefilter_inputs.tracks_of[i];
        if (own.empty() || !(mean_depth[i] > 0.0)) {
            return out;
        }

        // Stage 1.
        const std::size_t query = std::min(
            tree_to_camera.size(),
            static_cast<std::size_t>(options.candidate_pool) * kKdQueryFactor + 1U);
        std::vector<std::size_t> nearest;
        centre_tree.knn(centre[i], static_cast<int>(query), &nearest, nullptr);
        std::vector<std::pair<double, std::size_t>> ranked;  // (distance ratio, camera index)
        ranked.reserve(nearest.size());
        for (const std::size_t slot : nearest) {
            const std::size_t j = tree_to_camera[slot];
            if (j == i) {
                continue;
            }
            const double cosine = forward[i].dot(forward[j]);
            if (cosine <= 0.0) {
                continue;  // faces away (angle >= 90 degrees)
            }
            const double ratio = (centre[j] - centre[i]).norm() /
                                 (mean_depth[i] * std::max(cosine, kMinViewCosine));
            ranked.emplace_back(ratio, j);
        }
        std::sort(ranked.begin(), ranked.end(), [&](const auto& lhs, const auto& rhs) {
            if (lhs.first != rhs.first) {
                return lhs.first < rhs.first;
            }
            return cameras[lhs.second].id < cameras[rhs.second].id;
        });
        if (ranked.size() > static_cast<std::size_t>(options.candidate_pool)) {
            ranked.resize(static_cast<std::size_t>(options.candidate_pool));
        }

        // Stage 2.
        ++stamp_value;
        for (const std::uint32_t track_index : own) {
            stamp[track_index] = stamp_value;
        }
        for (const auto& [ratio, j] : ranked) {
            static_cast<void>(ratio);
            int count = 0;
            for (const std::uint32_t track_index : prefilter_inputs.tracks_of[j]) {
                if (stamp[track_index] != stamp_value) {
                    continue;
                }
                const double angle = triangulation_angle_deg(
                    centre[i], centre[j], *tracks[track_index].point);
                if (angle < 0.0 || angle < options.min_angle_deg || angle > options.max_angle_deg) {
                    continue;
                }
                ++count;
            }
            if (count >= options.min_common_points) {
                out.emplace_back(cameras[j].id, static_cast<double>(count));
            }
        }
        return out;
    };

    std::vector<ViewNeighbourhood> result;

    for (std::size_t i = 0; i < cameras.size(); ++i) {
        if (!enabled[i]) {
            continue;
        }

        // Depth range for this camera. Fewer than three samples is not enough
        // for a robust inner band, so the camera is skipped entirely.
        std::vector<double> samples = depths[i];
        if (samples.size() < 3) {
            continue;
        }
        const double p_lo = percentile_in_place(samples, 0.02);
        const double p_hi = percentile_in_place(samples, 0.98);
        const double depth_min = kDepthLowMargin * p_lo;
        const double depth_max = kDepthHighMargin * p_hi;
        if (!(depth_min > 0.0)) {
            continue;
        }

        // Candidate neighbours: pairs (this camera, other) with enough shared
        // in-window points. Ties break on ascending neighbour id for
        // determinism, independent of hash-map iteration order.
        std::vector<std::pair<std::int32_t, double>> candidates;
        const std::int32_t self_id = cameras[i].id;
        if (prefilter) {
            candidates = narrowed_candidates(i);
        } else {
            for (const auto& [key, stats] : pairs) {
                if (key.reference != self_id || stats.count < options.min_common_points) {
                    continue;
                }
                candidates.emplace_back(key.neighbour, stats.score);
            }
        }
        if (candidates.empty()) {
            continue;
        }

        std::sort(candidates.begin(), candidates.end(),
                  [](const auto& lhs, const auto& rhs) {
                      if (lhs.second != rhs.second) {
                          return lhs.second > rhs.second;  // higher score first
                      }
                      return lhs.first < rhs.first;  // stable, id ascending
                  });
        if (static_cast<int>(candidates.size()) > options.max_neighbors) {
            candidates.resize(static_cast<std::size_t>(options.max_neighbors));
        }

        ViewNeighbourhood neighbourhood;
        neighbourhood.camera_id = self_id;
        neighbourhood.neighbours.reserve(candidates.size());
        neighbourhood.scores.reserve(candidates.size());
        for (const auto& [neighbour_id, score] : candidates) {
            neighbourhood.neighbours.push_back(neighbour_id);
            neighbourhood.scores.push_back(score);
        }
        neighbourhood.depth_min = depth_min;
        neighbourhood.depth_max = depth_max;
        result.push_back(std::move(neighbourhood));
    }

    return result;
}

std::vector<std::size_t> neighbours_overlapping_tile(
    const TileViewGeometry& reference, int x0, int y0, int x1, int y1, double depth_min,
    double depth_max, const std::vector<TileViewGeometry>& neighbours, std::size_t min_keep) {
    std::vector<std::size_t> all(neighbours.size());
    for (std::size_t n = 0; n < all.size(); ++n) {
        all[n] = n;
    }
    if (neighbours.empty() || x1 <= x0 || y1 <= y0 || !(depth_max >= depth_min)) {
        return all;
    }

    // Sample points of the tile's frustum, in the world frame.
    std::vector<Eigen::Vector3d> samples;
    samples.reserve(18);
    for (int gy = 0; gy < 3; ++gy) {
        for (int gx = 0; gx < 3; ++gx) {
            const Eigen::Vector2d pixel(x0 + 0.5 * gx * (x1 - x0), y0 + 0.5 * gy * (y1 - y0));
            const Eigen::Vector3d ray = reference.calibration.unproject(pixel);
            for (const double depth : {depth_min, depth_max}) {
                samples.push_back(reference.R.transpose() * (depth * ray - reference.t));
            }
        }
    }

    std::vector<std::size_t> kept;
    for (std::size_t n = 0; n < neighbours.size(); ++n) {
        const TileViewGeometry& view = neighbours[n];
        const double width = static_cast<double>(view.calibration.width);
        const double height = static_cast<double>(view.calibration.height);
        double lo_x = 1e300;
        double lo_y = 1e300;
        double hi_x = -1e300;
        double hi_y = -1e300;
        bool unbounded = false;
        for (const Eigen::Vector3d& world : samples) {
            const Eigen::Vector3d cam = view.R * world + view.t;
            Eigen::Vector2d pixel;
            if (!(cam.z() > 0.0) || !view.calibration.try_project(cam, &pixel) ||
                !std::isfinite(pixel.x()) || !std::isfinite(pixel.y())) {
                unbounded = true;
                break;
            }
            lo_x = std::min(lo_x, pixel.x());
            hi_x = std::max(hi_x, pixel.x());
            lo_y = std::min(lo_y, pixel.y());
            hi_y = std::max(hi_y, pixel.y());
        }
        if (unbounded) {
            kept.push_back(n);
            continue;
        }
        const double pad_x = kTilePadFraction * width;
        const double pad_y = kTilePadFraction * height;
        if (hi_x >= -pad_x && lo_x <= width + pad_x && hi_y >= -pad_y &&
            lo_y <= height + pad_y) {
            kept.push_back(n);
        }
    }
    if (kept.size() < std::min(min_keep, neighbours.size())) {
        return all;
    }
    return kept;
}

}  // namespace alphashape::stereo
