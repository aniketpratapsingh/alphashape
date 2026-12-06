// hierarchical_builder.cpp -- hierarchical structure-from-motion.
//
// Clean-room implementation from the published literature only:
//   * J. L. Schonberger & J.-M. Frahm, "Structure-from-Motion Revisited"
//     (CVPR 2016): solve independent sub-reconstructions and merge them.
//   * S. Umeyama (1991) similarity estimation with RANSAC (similarity.hpp) to
//     bring one sub-model into another's frame.
//
// The camera graph is cut into groups (graph_partition.hpp), each group is solved
// by build_incremental, and the group models are merged pairwise. Two models
// share no cameras (groups are disjoint), but a track observed by both has a
// triangulated point in each, so the shared points are the correspondences for
// a similarity. A merge is accepted only when enough of the shared points agree
// under the RANSAC similarity. The merged model is then refined by one bundle
// adjustment (build_incremental continuing from the merged poses), which also
// registers cameras no group could place. Models that cannot be merged stay
// separate components.
//
// Every constant here is ours.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/match/match_graph.hpp"
#include "common/algorithm/sfm/graph_partition.hpp"
#include "common/algorithm/sfm/similarity.hpp"
#include "common/algorithm/sfm/structure_builder.hpp"

namespace alphashape::sfm {
namespace {

/// A group must register at least this many cameras to be kept as a model.
constexpr std::size_t kMinModelCameras = 3;
/// Fewer shared points than this cannot define a similarity worth verifying.
constexpr std::size_t kMinCommonPoints = 3;
/// Shared points beyond this are subsampled (stride) before RANSAC.
constexpr std::size_t kMaxMergePoints = 3000;
/// Inlier distance as a fraction of the shared points' RMS spread.
constexpr double kInlierSpreadFraction = 0.05;

/// One solved group, or a merge of several. Poses and points are in the model's
/// own frame.
struct Model {
    std::vector<std::int32_t> cameras;  ///< ascending camera ids
    std::map<std::int32_t, AbsolutePose> poses;
    std::map<std::size_t, Eigen::Vector3d> points;  ///< global track index -> point
    std::size_t uid = 0;
};

bool contains(const std::vector<std::int32_t>& sorted, std::int32_t id) {
    return std::binary_search(sorted.begin(), sorted.end(), id);
}

/// The input restricted to `camera_ids` (ascending). Tracks keep only the
/// observations of those cameras and are dropped below two; their points are
/// cleared. `track_map[i]` is the global index of sub-track i. Initial poses are
/// dropped unless `poses` supplies them.
BuilderInput subset_input(const BuilderInput& in, const std::vector<std::int32_t>& camera_ids,
                          const std::map<std::int32_t, AbsolutePose>* poses,
                          std::vector<std::size_t>& track_map) {
    BuilderInput out;
    out.sensors = in.sensors;
    for (const BuilderCamera& camera : in.cameras) {
        if (!contains(camera_ids, camera.id)) {
            continue;
        }
        BuilderCamera copy = camera;
        copy.initial_pose.reset();
        if (poses != nullptr) {
            const auto it = poses->find(camera.id);
            if (it != poses->end()) {
                copy.initial_pose = it->second;
            }
        }
        out.cameras.push_back(std::move(copy));
    }
    for (const PairMatches& pair : in.matches) {
        if (contains(camera_ids, pair.camera_a) && contains(camera_ids, pair.camera_b)) {
            out.matches.push_back(pair);
        }
    }
    track_map.clear();
    for (std::size_t t = 0; t < in.tracks.size(); ++t) {
        Track track;
        for (const Observation& obs : in.tracks[t].observations) {
            if (contains(camera_ids, obs.camera_id)) {
                track.observations.push_back(obs);
            }
        }
        if (track.observations.size() >= 2) {
            out.tracks.push_back(std::move(track));
            track_map.push_back(t);
        }
    }
    return out;
}

/// Try to merge `b` into `a`. Returns true and updates `a` on success.
bool try_merge(Model& a, const Model& b, const BuilderInput& input, const match::MatchGraph& graph,
               const BuilderOptions& options, const HierarchyOptions& hierarchy) {
    // Tracks with a point in both models.
    std::vector<std::size_t> common;
    {
        auto ia = a.points.begin();
        auto ib = b.points.begin();
        while (ia != a.points.end() && ib != b.points.end()) {
            if (ia->first < ib->first) {
                ++ia;
            } else if (ib->first < ia->first) {
                ++ib;
            } else {
                common.push_back(ia->first);
                ++ia;
                ++ib;
            }
        }
    }
    if (common.size() < kMinCommonPoints) {
        return false;
    }

    // Prefer the points seen through the strongest cross-group camera pairs.
    std::vector<match::MatchGraphEdge> cross;
    for (const match::MatchGraphEdge& edge : graph.edges()) {
        const bool a_to_b = contains(a.cameras, edge.camera_a) && contains(b.cameras, edge.camera_b);
        const bool b_to_a = contains(b.cameras, edge.camera_a) && contains(a.cameras, edge.camera_b);
        if (a_to_b || b_to_a) {
            cross.push_back(edge);
        }
    }
    std::stable_sort(cross.begin(), cross.end(),
                     [](const match::MatchGraphEdge& l, const match::MatchGraphEdge& r) {
                         return l.matches > r.matches;
                     });
    if (cross.size() > hierarchy.group_links) {
        cross.resize(hierarchy.group_links);
    }
    std::set<std::pair<std::int32_t, std::int32_t>> linked;  // (camera of a, camera of b)
    for (const match::MatchGraphEdge& edge : cross) {
        if (contains(a.cameras, edge.camera_a)) {
            linked.emplace(edge.camera_a, edge.camera_b);
        } else {
            linked.emplace(edge.camera_b, edge.camera_a);
        }
    }
    std::vector<std::size_t> selected;
    for (const std::size_t t : common) {
        std::vector<std::int32_t> in_a, in_b;
        for (const Observation& obs : input.tracks[t].observations) {
            if (contains(a.cameras, obs.camera_id)) {
                in_a.push_back(obs.camera_id);
            } else if (contains(b.cameras, obs.camera_id)) {
                in_b.push_back(obs.camera_id);
            }
        }
        bool hit = false;
        for (const std::int32_t x : in_a) {
            for (const std::int32_t y : in_b) {
                hit = hit || linked.count({x, y}) != 0;
            }
        }
        if (hit) {
            selected.push_back(t);
        }
    }
    const std::vector<std::size_t>& fit_tracks = selected.size() >= kMinCommonPoints ? selected : common;

    const auto strided = [](const std::vector<std::size_t>& tracks) {
        const std::size_t stride = (tracks.size() + kMaxMergePoints - 1) / kMaxMergePoints;
        std::vector<std::size_t> out;
        for (std::size_t i = 0; i < tracks.size(); i += std::max<std::size_t>(1, stride)) {
            out.push_back(tracks[i]);
        }
        return out;
    };
    const std::vector<std::size_t> fit_sample = strided(fit_tracks);
    const std::vector<std::size_t> check_sample = strided(common);

    // Inlier distance from the spread of the shared points in a's frame.
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    for (const std::size_t t : check_sample) {
        centroid += a.points.at(t);
    }
    centroid /= static_cast<double>(check_sample.size());
    double spread = 0.0;
    for (const std::size_t t : check_sample) {
        spread += (a.points.at(t) - centroid).squaredNorm();
    }
    spread = std::sqrt(spread / static_cast<double>(check_sample.size()));
    if (!(spread > 0.0) || !std::isfinite(spread)) {
        return false;
    }
    const double threshold = kInlierSpreadFraction * spread;

    std::vector<Eigen::Vector3d> src, dst;
    src.reserve(fit_sample.size());
    dst.reserve(fit_sample.size());
    for (const std::size_t t : fit_sample) {
        src.push_back(b.points.at(t));
        dst.push_back(a.points.at(t));
    }
    const std::uint64_t seed = options.seed ^ (static_cast<std::uint64_t>(a.uid) << 24) ^
                               static_cast<std::uint64_t>(b.uid);
    const SimilarityRansacResult fit = estimate_similarity_ransac(src, dst, threshold, seed);
    if (!fit.similarity.has_value() || fit.inlier_count < kMinCommonPoints) {
        return false;
    }
    const Similarity& sim = *fit.similarity;
    if (!(sim.scale > 0.0) || !std::isfinite(sim.scale)) {
        return false;
    }

    // Verify on every shared point, not only the ones the fit used.
    std::size_t consistent = 0;
    for (const std::size_t t : check_sample) {
        if ((sim.apply(b.points.at(t)) - a.points.at(t)).norm() < threshold) {
            ++consistent;
        }
    }
    const double ratio = static_cast<double>(consistent) / static_cast<double>(check_sample.size());
    if (consistent < kMinCommonPoints || ratio < hierarchy.merge_min_inliers_ratio) {
        return false;
    }

    // Accept: bring b's cameras and points into a's frame. A pose maps b's frame
    // to camera coordinates; composing with the inverse similarity gives a pose
    // in a's frame up to the camera-coordinate scale s, which projection ignores.
    for (const auto& [id, pose] : b.poses) {
        AbsolutePose moved;
        moved.R = pose.R * sim.R.transpose();
        moved.t = sim.scale * pose.t - moved.R * sim.t;
        a.poses[id] = moved;
    }
    for (const auto& [t, point] : b.points) {
        if (a.points.find(t) == a.points.end()) {
            a.points[t] = sim.apply(point);
        }
    }
    std::vector<std::int32_t> cameras;
    std::merge(a.cameras.begin(), a.cameras.end(), b.cameras.begin(), b.cameras.end(),
               std::back_inserter(cameras));
    a.cameras = std::move(cameras);
    return true;
}

}  // namespace

HierarchyResult build_hierarchical(const BuilderInput& input, const BuilderOptions& options,
                                   const HierarchyOptions& hierarchy,
                                   const std::function<bool()>& cancelled) {
    HierarchyResult result;

    const auto incremental = [&]() {
        HierarchyResult plain;
        plain.build = build_incremental(input, options, cancelled);
        plain.fell_back_to_incremental = true;
        std::vector<std::int32_t> registered_ids;
        for (std::size_t c = 0; c < input.cameras.size(); ++c) {
            if (plain.build.poses[c].has_value()) {
                registered_ids.push_back(input.cameras[c].id);
            }
        }
        std::sort(registered_ids.begin(), registered_ids.end());
        plain.groups_initial = 1;
        if (!registered_ids.empty()) {
            plain.components.push_back(registered_ids.size());
            plain.component_cameras.push_back(std::move(registered_ids));
        }
        return plain;
    };

    // A continued alignment keeps its poses: that is the incremental builder's job.
    for (const BuilderCamera& camera : input.cameras) {
        if (camera.initial_pose.has_value()) {
            return incremental();
        }
    }
    std::vector<std::int32_t> all_ids;
    all_ids.reserve(input.cameras.size());
    for (const BuilderCamera& camera : input.cameras) {
        all_ids.push_back(camera.id);
    }
    std::sort(all_ids.begin(), all_ids.end());
    const match::MatchGraph graph = match::MatchGraph::build(input.matches, all_ids);
    const std::vector<std::vector<std::int32_t>> groups =
        partition_camera_graph(graph, hierarchy.group_size);
    result.groups_initial = groups.size();
    if (groups.size() <= 1) {
        return incremental();
    }

    // -- solve every group -----------------------------------------------------
    std::vector<Model> models;
    std::set<std::int32_t> orphan_ids(all_ids.begin(), all_ids.end());
    std::size_t next_uid = 0;
    for (const std::vector<std::int32_t>& group : groups) {
        if (cancelled && cancelled()) {
            throw CancelledError("cancelled");
        }
        if (group.size() < kMinModelCameras) {
            continue;
        }
        std::vector<std::size_t> track_map;
        const BuilderInput sub = subset_input(input, group, nullptr, track_map);
        const BuilderResult solved = build_incremental(sub, options, cancelled);
        if (solved.registered < kMinModelCameras) {
            continue;
        }
        Model model;
        model.uid = next_uid++;
        for (std::size_t c = 0; c < sub.cameras.size(); ++c) {
            if (solved.poses[c].has_value()) {
                model.cameras.push_back(sub.cameras[c].id);
                model.poses[sub.cameras[c].id] = *solved.poses[c];
            }
        }
        std::sort(model.cameras.begin(), model.cameras.end());
        for (std::size_t t = 0; t < track_map.size(); ++t) {
            if (solved.points[t].has_value()) {
                model.points[track_map[t]] = *solved.points[t];
            }
        }
        models.push_back(std::move(model));
    }
    if (models.empty()) {
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "hierarchical SfM: no group could be solved; "
                                   "falling back to incremental";
        }
        HierarchyResult plain = incremental();
        plain.groups_initial = groups.size();
        return plain;
    }

    // -- merge rounds ------------------------------------------------------------
    std::set<std::pair<std::size_t, std::size_t>> failed;  // (uid, uid) pairs that did not merge
    while (models.size() > 1) {
        if (cancelled && cancelled()) {
            throw CancelledError("cancelled");
        }
        struct Candidate {
            std::size_t i, j, common;
        };
        std::vector<Candidate> candidates;
        for (std::size_t i = 0; i < models.size(); ++i) {
            for (std::size_t j = i + 1; j < models.size(); ++j) {
                if (failed.count({models[i].uid, models[j].uid}) != 0) {
                    continue;
                }
                std::size_t shared = 0;
                auto ia = models[i].points.begin();
                auto ib = models[j].points.begin();
                while (ia != models[i].points.end() && ib != models[j].points.end()) {
                    if (ia->first < ib->first) {
                        ++ia;
                    } else if (ib->first < ia->first) {
                        ++ib;
                    } else {
                        ++shared;
                        ++ia;
                        ++ib;
                    }
                }
                if (shared >= kMinCommonPoints) {
                    candidates.push_back(Candidate{i, j, shared});
                }
            }
        }
        std::stable_sort(candidates.begin(), candidates.end(),
                         [](const Candidate& l, const Candidate& r) { return l.common > r.common; });
        std::vector<std::uint8_t> used(models.size(), 0);
        std::vector<std::uint8_t> absorbed(models.size(), 0);
        std::size_t merges = 0;
        for (const Candidate& c : candidates) {
            if (used[c.i] != 0 || used[c.j] != 0) {
                continue;
            }
            if (hierarchy.max_groups_per_round != 0 && merges >= hierarchy.max_groups_per_round) {
                break;
            }
            const std::pair<std::size_t, std::size_t> key{models[c.i].uid, models[c.j].uid};
            if (try_merge(models[c.i], models[c.j], input, graph, options, hierarchy)) {
                used[c.i] = used[c.j] = 1;
                absorbed[c.j] = 1;
                models[c.i].uid = next_uid++;
                ++merges;
            } else {
                failed.insert(key);
            }
        }
        if (merges == 0) {
            break;
        }
        result.merge_rounds.push_back(merges);
        std::vector<Model> kept;
        for (std::size_t i = 0; i < models.size(); ++i) {
            if (absorbed[i] == 0) {
                kept.push_back(std::move(models[i]));
            }
        }
        models = std::move(kept);
    }

    // The largest model is the result; the others stay separate components.
    std::stable_sort(models.begin(), models.end(), [](const Model& l, const Model& r) {
        if (l.cameras.size() != r.cameras.size()) {
            return l.cameras.size() > r.cameras.size();
        }
        return l.cameras.front() < r.cameras.front();
    });
    for (const Model& model : models) {
        for (const std::int32_t id : model.cameras) {
            orphan_ids.erase(id);
        }
    }

    // -- refine the main model and register the leftovers ------------------------
    // Cameras no group placed may still attach to the main model; cameras of the
    // other components must not (they are in other frames).
    std::vector<std::int32_t> final_ids = models.front().cameras;
    for (const std::int32_t id : orphan_ids) {
        final_ids.push_back(id);
    }
    std::sort(final_ids.begin(), final_ids.end());
    std::vector<std::size_t> track_map;
    const BuilderInput final_input = subset_input(input, final_ids, &models.front().poses, track_map);
    const BuilderResult refined = build_incremental(final_input, options, cancelled);

    result.build.poses.assign(input.cameras.size(), std::nullopt);
    result.build.points.assign(input.tracks.size(), std::nullopt);
    std::map<std::int32_t, std::size_t> index_of_id;
    for (std::size_t c = 0; c < input.cameras.size(); ++c) {
        index_of_id[input.cameras[c].id] = c;
    }
    std::vector<std::int32_t> main_registered;
    for (std::size_t c = 0; c < final_input.cameras.size(); ++c) {
        if (refined.poses[c].has_value()) {
            result.build.poses[index_of_id.at(final_input.cameras[c].id)] = refined.poses[c];
            main_registered.push_back(final_input.cameras[c].id);
        }
    }
    for (std::size_t t = 0; t < track_map.size(); ++t) {
        result.build.points[track_map[t]] = refined.points[t];
    }
    result.build.registered = refined.registered;
    result.build.initial_camera_a = refined.initial_camera_a;
    result.build.initial_camera_b = refined.initial_camera_b;
    result.build.final_rms_px = refined.final_rms_px;
    result.build.refined_calibrations = refined.refined_calibrations;
    result.build.global_ba_runs = refined.global_ba_runs;
    result.build.local_ba_runs = refined.local_ba_runs;
    result.build.observations_dropped = refined.observations_dropped;
    result.build.tracks_pruned = refined.tracks_pruned;
    result.build.tracks_retriangulated = refined.tracks_retriangulated;

    std::sort(main_registered.begin(), main_registered.end());
    result.components.push_back(main_registered.size());
    result.component_cameras.push_back(std::move(main_registered));
    for (std::size_t m = 1; m < models.size(); ++m) {
        result.components.push_back(models[m].cameras.size());
        result.component_cameras.push_back(models[m].cameras);
    }

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "hierarchical SfM: " << result.groups_initial << " groups, "
                            << result.merge_rounds.size() << " merge rounds, "
                            << result.components.size() << " component(s), main component "
                            << result.components.front() << " cameras";
    }
    return result;
}

}  // namespace alphashape::sfm
