#include "common/algorithm/match/preselection.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(ALPHASHAPE_HAVE_OPENMP)
#include <omp.h>
#endif

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/match/hamming_matcher.hpp"

namespace alphashape::match {
namespace {

constexpr double kPi = 3.14159265358979323846;
/// WGS84 mean radius, in metres. The local tangent-plane approximation below is
/// documented as such: equirectangular about the scene centroid's latitude.
constexpr double kEarthMeanRadiusM = 6371008.8;

CameraPair make_pair(std::int32_t x, std::int32_t y) {
    return x < y ? CameraPair{x, y} : CameraPair{y, x};
}

void check_unique(const std::vector<std::int32_t>& camera_ids) {
    std::unordered_set<std::int32_t> seen;
    seen.reserve(camera_ids.size() * 2);
    for (const std::int32_t id : camera_ids) {
        if (!seen.insert(id).second) {
            throw ValueError("duplicate camera id " + std::to_string(id) +
                             " in preselection input");
        }
    }
}

/// Sort and de-duplicate a pair vector (it is assumed to be already a<b).
std::vector<CameraPair> normalise(std::vector<CameraPair> pairs) {
    std::sort(pairs.begin(), pairs.end(), [](const CameraPair& x, const CameraPair& y) {
        if (x.a != y.a) return x.a < y.a;
        return x.b < y.b;
    });
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    return pairs;
}

}  // namespace

std::vector<CameraPair> exhaustive_pairs(const std::vector<std::int32_t>& camera_ids) {
    check_unique(camera_ids);
    std::vector<CameraPair> pairs;
    const std::size_t n = camera_ids.size();
    pairs.reserve(n * (n - 1) / 2);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            pairs.push_back(make_pair(camera_ids[i], camera_ids[j]));
        }
    }
    return normalise(std::move(pairs));
}

std::vector<CameraPair> sequential_pairs(const std::vector<std::int32_t>& camera_ids,
                                         int window) {
    check_unique(camera_ids);
    if (window < 1) {
        throw ValueError("sequential_pairs window must be >= 1");
    }
    std::vector<CameraPair> pairs;
    const std::size_t n = camera_ids.size();
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t step = 1; step <= static_cast<std::size_t>(window); ++step) {
            const std::size_t j = i + step;
            if (j >= n) break;
            pairs.push_back(make_pair(camera_ids[i], camera_ids[j]));
        }
    }
    return normalise(std::move(pairs));
}

namespace {

/// Distance between two placed cameras. Horizontal only when either altitude is
/// unknown (NaN).
double placed_distance(const Eigen::Vector3d& p, const Eigen::Vector3d& q) {
    const double dx = p.x() - q.x();
    const double dy = p.y() - q.y();
    if (std::isnan(p.z()) || std::isnan(q.z())) {
        return std::sqrt(dx * dx + dy * dy);
    }
    const double dz = p.z() - q.z();
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

}  // namespace

std::vector<CameraPair> unfiltered_pairs(const std::vector<std::int32_t>& camera_ids) {
    if (camera_ids.size() > kExhaustiveWarnCameras && Log::enabled(LogLevel::Warn)) {
        const std::size_t n = camera_ids.size();
        log(LogLevel::Warn) << "preselection is disabled: matching all " << n * (n - 1) / 2
                            << " pairs of " << n
                            << " cameras; enable generic or reference preselection to cut the cost";
    }
    return exhaustive_pairs(camera_ids);
}

std::vector<CameraPair> intersect_pairs(const std::vector<CameraPair>& x,
                                        const std::vector<CameraPair>& y) {
    const auto less = [](const CameraPair& l, const CameraPair& r) {
        if (l.a != r.a) return l.a < r.a;
        return l.b < r.b;
    };
    std::vector<CameraPair> result;
    std::set_intersection(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(result), less);
    return result;
}

Eigen::Vector3d camera_center(const Transform& pose) {
    const Eigen::Matrix3d rotation = pose.block<3, 3>(0, 0);
    const Eigen::Vector3d translation = pose.block<3, 1>(0, 3);
    return -(rotation.transpose() * translation);
}

Eigen::Vector3d camera_view_direction(const Transform& pose) {
    // World-from-camera rotation is R^T; its third column is the third row of R.
    return Eigen::Vector3d(pose(2, 0), pose(2, 1), pose(2, 2));
}

double auto_capture_distance(const std::vector<PlacedCamera>& cameras) {
    const std::size_t n = cameras.size();
    if (n < 2) return kDefaultCaptureDistanceM;
    std::vector<double> nearest(n, std::numeric_limits<double>::infinity());
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const double d = placed_distance(cameras[i].position, cameras[j].position);
            if (d < nearest[i]) nearest[i] = d;
            if (d < nearest[j]) nearest[j] = d;
        }
    }
    const std::size_t mid = n / 2;
    std::nth_element(nearest.begin(), nearest.begin() + static_cast<std::ptrdiff_t>(mid),
                     nearest.end());
    const double median = nearest[mid];
    if (!std::isfinite(median) || !(median > 0.0)) return kDefaultCaptureDistanceM;
    return median;
}

std::vector<CameraPair> reference_pairs(const std::vector<PlacedCamera>& cameras,
                                        const std::vector<std::int32_t>& unplaced,
                                        const ReferenceOptions& options) {
    if (options.neighbors < 1) {
        throw ValueError("reference_pairs neighbors must be >= 1");
    }
    if (!(options.capture_distance_m >= 0.0)) {
        throw ValueError("reference_pairs capture_distance_m must be >= 0");
    }
    if (!(options.max_view_angle_deg >= 0.0) || options.max_view_angle_deg > 180.0) {
        throw ValueError("reference_pairs max_view_angle_deg must be in [0, 180]");
    }

    std::vector<std::int32_t> all_ids;
    all_ids.reserve(cameras.size() + unplaced.size());
    for (const PlacedCamera& camera : cameras) all_ids.push_back(camera.id);
    for (const std::int32_t id : unplaced) all_ids.push_back(id);
    check_unique(all_ids);

    std::vector<CameraPair> pairs;

    // Each unplaced camera (no position) is paired with every other camera: the
    // safe fallback, since we cannot reason about where it is.
    for (const std::int32_t id : unplaced) {
        for (const std::int32_t other : all_ids) {
            if (other != id) pairs.push_back(make_pair(id, other));
        }
    }

    const std::size_t n = cameras.size();
    if (n < 2) return normalise(std::move(pairs));

    const bool use_distance = options.cone_factor > 0.0;
    double max_distance = std::numeric_limits<double>::infinity();
    if (use_distance) {
        const double capture = options.capture_distance_m > 0.0 ? options.capture_distance_m
                                                                 : auto_capture_distance(cameras);
        max_distance = capture * options.cone_factor;
    }
    const bool use_angle = options.max_view_angle_deg > 0.0;
    const double cos_max_angle = std::cos(options.max_view_angle_deg * kPi / 180.0);

    std::vector<std::pair<double, std::size_t>> ranked;
    ranked.reserve(n);
    const auto nearer = [](const std::pair<double, std::size_t>& x,
                           const std::pair<double, std::size_t>& y) {
        if (x.first != y.first) return x.first < y.first;
        return x.second < y.second;
    };
    for (std::size_t i = 0; i < n; ++i) {
        ranked.clear();
        const double norm_i = cameras[i].view_direction.norm();
        for (std::size_t j = 0; j < n; ++j) {
            if (j == i) continue;
            const double distance = placed_distance(cameras[i].position, cameras[j].position);
            if (use_distance && distance > max_distance) continue;
            if (use_angle && norm_i > 0.0) {
                const double norm_j = cameras[j].view_direction.norm();
                if (norm_j > 0.0) {
                    const double cosine =
                        cameras[i].view_direction.dot(cameras[j].view_direction) / (norm_i * norm_j);
                    if (cosine < cos_max_angle) continue;
                }
            }
            ranked.emplace_back(distance, j);
        }
        // Nearest first; ties broken by position in `cameras` for determinism.
        const std::size_t take = std::min(ranked.size(), static_cast<std::size_t>(options.neighbors));
        std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(take),
                          ranked.end(), nearer);
        for (std::size_t k = 0; k < take; ++k) {
            pairs.push_back(make_pair(cameras[i].id, cameras[ranked[k].second].id));
        }
    }

    return normalise(std::move(pairs));
}

std::vector<CameraPair> reference_pairs(
    const std::vector<std::pair<std::int32_t, Eigen::Vector3d>>& locations,
    const std::vector<std::int32_t>& unreferenced, const ReferenceOptions& options) {
    check_unique(unreferenced);

    // Local tangent plane about the centroid. Equirectangular projection:
    // longitude scaled by cos(lat0); WGS84 mean radius. Valid for scenes small
    // relative to the Earth (our use case); a scene straddling the antimeridian
    // is not supported by this simple mean.
    const std::size_t n = locations.size();
    double lon_sum = 0.0;
    double lat_sum = 0.0;
    for (const auto& entry : locations) {
        lon_sum += entry.second.x();
        lat_sum += entry.second.y();
    }
    const double lon0 = n > 0 ? lon_sum / static_cast<double>(n) : 0.0;
    const double lat0 = n > 0 ? lat_sum / static_cast<double>(n) : 0.0;
    const double cos_lat0 = std::cos(lat0 * kPi / 180.0);

    std::vector<PlacedCamera> placed(n);
    for (std::size_t i = 0; i < n; ++i) {
        const Eigen::Vector3d& p = locations[i].second;
        placed[i].id = locations[i].first;
        placed[i].position =
            Eigen::Vector3d((p.x() - lon0) * kPi / 180.0 * cos_lat0 * kEarthMeanRadiusM,
                            (p.y() - lat0) * kPi / 180.0 * kEarthMeanRadiusM, p.z());
    }
    return reference_pairs(placed, unreferenced, options);
}

std::vector<CameraPair> reference_pairs(
    const std::vector<std::pair<std::int32_t, Eigen::Vector3d>>& locations,
    const std::vector<std::int32_t>& unreferenced, int neighbors) {
    ReferenceOptions options;
    options.neighbors = neighbors;
    return reference_pairs(locations, unreferenced, options);
}

namespace {

/// The coarse feature set for one camera: the indices of its largest-scale
/// keypoints, at most `limit`, ordered by (scale desc, index asc). Ours.
std::vector<std::uint32_t> coarse_indices(const KeypointSet& set, std::size_t limit) {
    std::vector<std::uint32_t> order(set.keypoints.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = static_cast<std::uint32_t>(i);
    }
    std::sort(order.begin(), order.end(),
              [&set](std::uint32_t lhs, std::uint32_t rhs) {
                  const float sl = set.keypoints[lhs].scale;
                  const float sr = set.keypoints[rhs].scale;
                  if (sl != sr) return sl > sr;
                  return lhs < rhs;
              });
    if (order.size() > limit) order.resize(limit);
    return order;
}

}  // namespace

std::size_t coarse_keypoint_count(std::size_t keypoint_count, const GenericOptions& options) {
    if (options.level < -1 || options.level > 2) {
        throw ValueError("generic preselection level must be -1, 0, 1 or 2");
    }
    if (options.reduce < 1) {
        throw ValueError("generic preselection reduce must be >= 1");
    }
    std::size_t count = keypoint_count;
    if (options.level == -1) {
        if (options.prematch_keypoints >= 0) {
            count = std::min(count, static_cast<std::size_t>(options.prematch_keypoints));
        }
    } else if (options.level > 0) {
        const std::size_t divisor = options.level == 1 ? 3 : 6;
        count = (count + divisor - 1) / divisor;  // ceil
    }
    const std::size_t reduce = static_cast<std::size_t>(options.reduce);
    return (count + reduce - 1) / reduce;
}

std::vector<CameraPair> generic_pairs(const std::vector<KeypointSet>& keypoint_sets,
                                      const std::vector<CameraPair>& candidates,
                                      const GenericOptions& options) {
    std::unordered_map<std::int32_t, const KeypointSet*> by_camera;
    by_camera.reserve(keypoint_sets.size() * 2);
    for (const KeypointSet& set : keypoint_sets) {
        by_camera[set.camera_id] = &set;
    }

    // Precompute each camera's coarse descriptor set once. `coarse_descriptors`
    // holds the reduced descriptors in the same order as `coarse_indices`.
    std::unordered_map<std::int32_t, std::vector<Descriptor>> coarse_descriptors;
    for (const KeypointSet& set : keypoint_sets) {
        const std::vector<std::uint32_t> indices = coarse_indices(set, coarse_keypoint_count(set.keypoints.size(), options));
        std::vector<Descriptor> subset;
        subset.reserve(indices.size());
        for (const std::uint32_t index : indices) {
            subset.push_back(set.descriptors[index]);
        }
        coarse_descriptors.emplace(set.camera_id, std::move(subset));
    }

    const std::size_t pair_count = candidates.size();
    std::vector<int> score(pair_count, 0);

#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(dynamic, 4)
#endif
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(pair_count); ++i) {
        const std::size_t index = static_cast<std::size_t>(i);
        const CameraPair& pair = candidates[index];
        const auto it_a = coarse_descriptors.find(pair.a);
        const auto it_b = coarse_descriptors.find(pair.b);
        if (it_a == coarse_descriptors.end() || it_b == coarse_descriptors.end()) {
            continue;  // a camera with no keypoint set contributes no pairs
        }
        const std::vector<KeypointMatch> matched =
            match_descriptors(it_a->second, it_b->second, MatchOptions{});
        score[index] = static_cast<int>(matched.size());
    }

    // min_score gate, then each camera keeps its top pairs_per_image partners.
    std::vector<char> keep(pair_count, 0);
    std::unordered_map<std::int32_t, std::vector<std::size_t>> by_partner;  // camera -> candidate indices
    by_partner.reserve(keypoint_sets.size() * 4);
    for (std::size_t i = 0; i < pair_count; ++i) {
        if (score[i] < options.min_score) continue;
        by_partner[candidates[i].a].push_back(i);
        by_partner[candidates[i].b].push_back(i);
    }

    for (auto& entry : by_partner) {
        std::vector<std::size_t>& indices = entry.second;
        const std::int32_t self = entry.first;
        const auto partner_of = [&candidates, self](std::size_t index) {
            return candidates[index].a == self ? candidates[index].b : candidates[index].a;
        };
        std::sort(indices.begin(), indices.end(),
                  [&score, &partner_of, &candidates](std::size_t x, std::size_t y) {
                      if (score[x] != score[y]) return score[x] > score[y];
                      const std::int32_t px = partner_of(x);
                      const std::int32_t py = partner_of(y);
                      if (px != py) return px < py;
                      return candidates[x].b < candidates[y].b;
                  });
        std::size_t take = indices.size();
        if (options.pairs_per_image >= 0 && take > static_cast<std::size_t>(options.pairs_per_image)) {
            take = static_cast<std::size_t>(options.pairs_per_image);
        }
        for (std::size_t k = 0; k < take; ++k) keep[indices[k]] = 1;
    }

    std::vector<CameraPair> result;
    for (std::size_t i = 0; i < pair_count; ++i) {
        if (keep[i] != 0) result.push_back(candidates[i]);
    }
    return normalise(std::move(result));
}

}  // namespace alphashape::match
