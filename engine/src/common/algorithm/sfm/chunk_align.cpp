#include "common/algorithm/sfm/chunk_align.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "base/utils/error.hpp"

namespace alphashape::sfm {
namespace {

constexpr std::size_t kWords = 8;  // 63 descriptor bytes padded to 64
using Bits = std::array<std::uint64_t, kWords>;

Bits pack(const Descriptor& descriptor) {
    Bits bits{};
    std::memcpy(bits.data(), descriptor.bytes.data(), Descriptor::kBytes);
    return bits;
}

int hamming(const Bits& a, const Bits& b) {
    int distance = 0;
    for (std::size_t w = 0; w < kWords; ++w) {
        distance += std::popcount(a[w] ^ b[w]);
    }
    return distance;
}

struct Landmark {
    Eigen::Vector3d point = Eigen::Vector3d::Zero();
    Bits bits{};
};

std::string chunk_name(const Chunk& chunk) {
    return "'" + chunk.label() + "' (id " + std::to_string(chunk.id()) + ")";
}

constexpr const char* kAlternatives =
    "Align by markers instead (method=\"markers\": labelled markers with "
    "estimated positions in both chunks), or by georeferenced camera positions "
    "in a shared CRS (method=\"reference\").";

/// The landmarks of one chunk: its triangulated tracks with a majority-vote
/// descriptor, longest tracks first, at most `cap`. Throws when the chunk has no
/// usable tie points, naming what to do about it.
std::vector<Landmark> collect_landmarks(const Chunk& chunk, std::size_t cap) {
    const TiePoints& tie = chunk.tie_points();
    std::unordered_map<std::int32_t, const KeypointSet*> sets;
    for (const KeypointSet& set : tie.keypoint_sets) {
        if (!set.keypoints.empty() && set.consistent()) {
            sets[set.camera_id] = &set;
        }
    }
    std::size_t triangulated = 0;
    for (const Track& track : tie.tracks) {
        if (track.point.has_value()) {
            ++triangulated;
        }
    }
    if (sets.empty()) {
        if (triangulated == 0 && !chunk.point_clouds().empty()) {
            throw Error("align_chunks: method=points cannot align chunk " + chunk_name(chunk) +
                        ": it has only a dense cloud, and dense clouds carry no 3-D "
                        "descriptors. " + kAlternatives);
        }
        throw Error("align_chunks: method=points needs the stored keypoints of both chunks, "
                    "but chunk " + chunk_name(chunk) +
                    " has none. Run MatchPhotos with store_keypoints=true so the keypoint "
                    "descriptors are kept in the project. " + kAlternatives);
    }
    if (triangulated == 0) {
        throw Error("align_chunks: method=points needs triangulated tie points, but chunk " +
                    chunk_name(chunk) + " has none (align its cameras first). " + kAlternatives);
    }

    const auto valid_observations = [&](const Track& track) {
        std::size_t count = 0;
        for (const Observation& observation : track.observations) {
            const auto it = sets.find(observation.camera_id);
            if (it != sets.end() && observation.keypoint_index < it->second->descriptors.size()) {
                ++count;
            }
        }
        return count;
    };
    struct Candidate {
        std::size_t track;
        std::size_t observations;
    };
    std::vector<Candidate> candidates;
    for (std::size_t t = 0; t < tie.tracks.size(); ++t) {
        const Track& track = tie.tracks[t];
        if (!track.point.has_value() || !track.point->allFinite()) {
            continue;
        }
        const std::size_t count = valid_observations(track);
        if (count > 0) {
            candidates.push_back({t, count});
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.observations != b.observations ? a.observations > b.observations
                                                 : a.track < b.track;
    });
    if (candidates.size() > cap) {
        candidates.resize(cap);
    }

    std::vector<Landmark> landmarks;
    landmarks.reserve(candidates.size());
    for (const Candidate& candidate : candidates) {
        const Track& track = tie.tracks[candidate.track];
        std::array<std::uint32_t, kWords * 64> votes{};
        for (const Observation& observation : track.observations) {
            const auto it = sets.find(observation.camera_id);
            if (it == sets.end() || observation.keypoint_index >= it->second->descriptors.size()) {
                continue;
            }
            const Bits bits = pack(it->second->descriptors[observation.keypoint_index]);
            for (std::size_t w = 0; w < kWords; ++w) {
                for (std::size_t b = 0; b < 64; ++b) {
                    votes[w * 64 + b] += static_cast<std::uint32_t>((bits[w] >> b) & 1U);
                }
            }
        }
        Landmark landmark;
        landmark.point = *track.point;
        for (std::size_t w = 0; w < kWords; ++w) {
            for (std::size_t b = 0; b < 64; ++b) {
                if (votes[w * 64 + b] * 2U > candidate.observations) {
                    landmark.bits[w] |= (std::uint64_t{1} << b);
                }
            }
        }
        landmarks.push_back(landmark);
    }
    return landmarks;
}

}  // namespace

ChunkPointAlignment estimate_chunk_alignment_by_points(const Chunk& active,
                                                       const Chunk& reference,
                                                       const ChunkPointAlignOptions& options) {
    ChunkPointAlignment result;
    const std::vector<Landmark> a = collect_landmarks(active, options.max_landmarks);
    const std::vector<Landmark> b = collect_landmarks(reference, options.max_landmarks);
    result.landmarks_active = a.size();
    result.landmarks_reference = b.size();
    if (a.empty() || b.empty()) {
        result.reason = "align_chunks: a chunk has no tie points with descriptors";
        return result;
    }

    // One pass over all pairs keeps, per active landmark, its best and second
    // best reference landmark, and per reference landmark its best active one
    // (the mutual check).
    constexpr int kInf = std::numeric_limits<int>::max();
    std::vector<int> row_best(a.size(), kInf);
    std::vector<int> row_second(a.size(), kInf);
    std::vector<std::size_t> row_arg(a.size(), 0);
    std::vector<int> col_best(b.size(), kInf);
    std::vector<std::size_t> col_arg(b.size(), 0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::size_t j = 0; j < b.size(); ++j) {
            const int d = hamming(a[i].bits, b[j].bits);
            if (d < row_best[i]) {
                row_second[i] = row_best[i];
                row_best[i] = d;
                row_arg[i] = j;
            } else if (d < row_second[i]) {
                row_second[i] = d;
            }
            if (d < col_best[j]) {
                col_best[j] = d;
                col_arg[j] = i;
            }
        }
    }

    std::vector<Eigen::Vector3d> src;
    std::vector<Eigen::Vector3d> dst;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const std::size_t j = row_arg[i];
        if (row_best[i] > options.max_hamming || col_arg[j] != i) {
            continue;
        }
        if (row_second[i] != kInf &&
            !(static_cast<double>(row_best[i]) < options.ratio * static_cast<double>(row_second[i]))) {
            continue;
        }
        src.push_back(a[i].point);
        dst.push_back(b[j].point);
    }
    result.matches = src.size();
    if (src.size() < std::max<std::size_t>(options.min_inliers, 3)) {
        result.reason = "align_chunks: only " + std::to_string(src.size()) +
                        " tie points match between the chunks by descriptor (need " +
                        std::to_string(options.min_inliers) + ")";
        return result;
    }

    double tolerance = options.inlier_tolerance;
    if (!(tolerance > 0.0)) {
        Eigen::Vector3d low = dst.front();
        Eigen::Vector3d high = dst.front();
        for (const Eigen::Vector3d& p : dst) {
            low = low.cwiseMin(p);
            high = high.cwiseMax(p);
        }
        tolerance = 0.01 * (high - low).norm();
    }
    result.tolerance = tolerance;
    if (!(tolerance > 0.0) || !std::isfinite(tolerance)) {
        result.reason = "align_chunks: the matched tie points are degenerate";
        return result;
    }

    const SimilarityRansacResult ransac =
        estimate_similarity_ransac(src, dst, tolerance, options.seed);
    if (!ransac.similarity.has_value()) {
        result.reason = "align_chunks: the tie-point similarity fit failed";
        return result;
    }
    result.inliers = ransac.inlier_count;
    const double needed =
        std::max(static_cast<double>(options.min_inliers),
                 options.min_inlier_ratio * static_cast<double>(src.size()));
    if (static_cast<double>(ransac.inlier_count) < needed) {
        result.reason = "align_chunks: only " + std::to_string(ransac.inlier_count) + " of " +
                        std::to_string(src.size()) +
                        " matched tie points agree with one similarity";
        return result;
    }
    double squared = 0.0;
    for (std::size_t i = 0; i < src.size(); ++i) {
        if (ransac.inliers.size() == src.size() && ransac.inliers[i] == 0) {
            continue;
        }
        squared += (ransac.similarity->apply(src[i]) - dst[i]).squaredNorm();
    }
    result.rms = std::sqrt(squared / static_cast<double>(ransac.inlier_count));
    result.similarity = *ransac.similarity;
    result.ok = true;
    return result;
}

namespace {

struct CellKey {
    std::int64_t x, y, z;
    bool operator==(const CellKey& o) const { return x == o.x && y == o.y && z == o.z; }
};
struct CellHash {
    std::size_t operator()(const CellKey& k) const {
        std::uint64_t h = static_cast<std::uint64_t>(k.x) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<std::uint64_t>(k.y) + 0x7F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<std::uint64_t>(k.z) + 0x9E3779B9ULL + (h << 6) + (h >> 2);
        return static_cast<std::size_t>(h);
    }
};

template <class T>
bool disjoint_sorted(const std::vector<T>& a, const std::vector<T>& b) {
    std::size_t i = 0;
    std::size_t j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            return false;
        }
        if (a[i] < b[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    return true;
}

}  // namespace

TrackMergeResult merge_tracks_by_proximity(TiePoints& tie_points,
                                           const std::vector<std::size_t>& source_of_track,
                                           double tolerance) {
    TrackMergeResult result;
    std::vector<Track>& tracks = tie_points.tracks;
    result.tracks_before = tracks.size();
    result.tracks_after = tracks.size();
    if (source_of_track.size() != tracks.size()) {
        throw ValueError("merge_tracks_by_proximity: source_of_track has " +
                         std::to_string(source_of_track.size()) + " entries for " +
                         std::to_string(tracks.size()) + " tracks");
    }

    std::vector<std::size_t> with_point;
    Eigen::Vector3d low = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
    Eigen::Vector3d high = -low;
    for (std::size_t t = 0; t < tracks.size(); ++t) {
        if (tracks[t].point.has_value() && tracks[t].point->allFinite()) {
            with_point.push_back(t);
            low = low.cwiseMin(*tracks[t].point);
            high = high.cwiseMax(*tracks[t].point);
        }
    }
    if (with_point.size() < 2) {
        return result;
    }
    const double diagonal = (high - low).norm();
    if (!(tolerance > 0.0)) {
        tolerance = 1e-3 * diagonal;
    }
    result.tolerance = tolerance;
    // A tolerance that is zero, or so small that cell indices overflow, merges
    // nothing.
    if (!(tolerance > 0.0) || !std::isfinite(tolerance) || diagonal / tolerance > 1e12) {
        return result;
    }

    const auto cell_of = [&](const Eigen::Vector3d& p) {
        return CellKey{static_cast<std::int64_t>(std::floor(p.x() / tolerance)),
                       static_cast<std::int64_t>(std::floor(p.y() / tolerance)),
                       static_cast<std::int64_t>(std::floor(p.z() / tolerance))};
    };
    std::unordered_map<CellKey, std::vector<std::size_t>, CellHash> grid;
    for (const std::size_t t : with_point) {
        grid[cell_of(*tracks[t].point)].push_back(t);
    }

    struct Pair {
        double distance;
        std::size_t a, b;
    };
    std::vector<Pair> pairs;
    for (const std::size_t t : with_point) {
        const Eigen::Vector3d& p = *tracks[t].point;
        const CellKey base = cell_of(p);
        for (std::int64_t dx = -1; dx <= 1; ++dx) {
            for (std::int64_t dy = -1; dy <= 1; ++dy) {
                for (std::int64_t dz = -1; dz <= 1; ++dz) {
                    const auto it = grid.find(CellKey{base.x + dx, base.y + dy, base.z + dz});
                    if (it == grid.end()) {
                        continue;
                    }
                    for (const std::size_t u : it->second) {
                        if (u <= t || source_of_track[u] == source_of_track[t]) {
                            continue;
                        }
                        const double d = (*tracks[u].point - p).norm();
                        if (d <= tolerance) {
                            pairs.push_back({d, t, u});
                        }
                    }
                }
            }
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](const Pair& x, const Pair& y) {
        if (x.distance != y.distance) {
            return x.distance < y.distance;
        }
        return x.a != y.a ? x.a < y.a : x.b < y.b;
    });

    std::vector<std::size_t> parent(tracks.size());
    std::iota(parent.begin(), parent.end(), std::size_t{0});
    const auto find = [&](std::size_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    std::vector<std::vector<std::int32_t>> cameras(tracks.size());
    std::vector<std::vector<std::size_t>> sources(tracks.size());
    for (const std::size_t t : with_point) {
        for (const Observation& observation : tracks[t].observations) {
            cameras[t].push_back(observation.camera_id);
        }
        std::sort(cameras[t].begin(), cameras[t].end());
        sources[t].push_back(source_of_track[t]);
    }
    for (const Pair& pair : pairs) {
        std::size_t ra = find(pair.a);
        std::size_t rb = find(pair.b);
        if (ra == rb) {
            continue;
        }
        if (!disjoint_sorted(cameras[ra], cameras[rb]) ||
            !disjoint_sorted(sources[ra], sources[rb])) {
            continue;
        }
        if (rb < ra) {
            std::swap(ra, rb);
        }
        parent[rb] = ra;
        std::vector<std::int32_t> merged_cameras;
        std::merge(cameras[ra].begin(), cameras[ra].end(), cameras[rb].begin(),
                   cameras[rb].end(), std::back_inserter(merged_cameras));
        cameras[ra] = std::move(merged_cameras);
        std::vector<std::size_t> merged_sources;
        std::merge(sources[ra].begin(), sources[ra].end(), sources[rb].begin(),
                   sources[rb].end(), std::back_inserter(merged_sources));
        sources[ra] = std::move(merged_sources);
        cameras[rb].clear();
        sources[rb].clear();
    }

    std::unordered_map<std::size_t, std::vector<std::size_t>> members;
    for (const std::size_t t : with_point) {
        const std::size_t root = find(t);
        if (root != t) {
            members[root].push_back(t);
        }
    }
    if (members.empty()) {
        return result;
    }
    std::vector<Track> output;
    output.reserve(tracks.size());
    for (std::size_t t = 0; t < tracks.size(); ++t) {
        const auto group = members.find(t);
        if (group != members.end()) {
            Track joined = tracks[t];
            double weight = static_cast<double>(joined.observations.size());
            Eigen::Vector3d sum = weight * *joined.point;
            for (const std::size_t other : group->second) {
                const double w = static_cast<double>(tracks[other].observations.size());
                sum += w * *tracks[other].point;
                weight += w;
                joined.observations.insert(joined.observations.end(),
                                           tracks[other].observations.begin(),
                                           tracks[other].observations.end());
            }
            std::sort(joined.observations.begin(), joined.observations.end(),
                      [](const Observation& x, const Observation& y) {
                          return x.camera_id < y.camera_id;
                      });
            joined.point = sum / weight;
            joined.covariance.reset();
            output.push_back(std::move(joined));
            ++result.merged_groups;
        } else if (find(t) == t) {
            output.push_back(std::move(tracks[t]));
        }
    }
    tracks = std::move(output);
    result.tracks_after = tracks.size();
    return result;
}

}  // namespace alphashape::sfm
