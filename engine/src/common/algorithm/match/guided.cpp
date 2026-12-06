#include "common/algorithm/match/guided.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "common/algorithm/feature/detect_features_task.hpp"
#include "common/algorithm/feature/dog_detector.hpp"
#include "common/algorithm/feature/mldb_descriptor.hpp"
#include "common/algorithm/mask/mask_application.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/io/camera_image.hpp"

namespace alphashape::match {
namespace {

/// Contrast threshold of the window detection. Lower than the full detection's
/// 0.04: the window is only searched where the first detection found nothing
/// usable, so weaker responses are worth a look (ours).
constexpr float kRefillContrastThreshold = 0.02F;

/// Uniform grid over the keypoints of one camera, so a window query touches a
/// handful of cells instead of every keypoint.
class PointGrid {
public:
    explicit PointGrid(double cell_px) : cell_(cell_px) {}

    void insert(std::uint32_t id, float x, float y) { 
        cells_[key(cell_of(static_cast<double>(x)), cell_of(static_cast<double>(y)))].push_back(id);
    }

    /// Ids in the cells overlapping the square of half-size `radius` around (x, y).
    template <class Visit>
    void query(double x, double y, double radius, Visit&& visit) const {
        const std::int32_t cx0 = cell_of(x - radius);
        const std::int32_t cx1 = cell_of(x + radius);
        const std::int32_t cy0 = cell_of(y - radius);
        const std::int32_t cy1 = cell_of(y + radius);
        for (std::int32_t cy = cy0; cy <= cy1; ++cy) {
            for (std::int32_t cx = cx0; cx <= cx1; ++cx) {
                const auto it = cells_.find(key(cx, cy));
                if (it == cells_.end()) continue;
                for (const std::uint32_t id : it->second) visit(id);
            }
        }
    }

private:
    std::int32_t cell_of(double v) const { return static_cast<std::int32_t>(std::floor(v / cell_)); }
    static std::uint64_t key(std::int32_t cx, std::int32_t cy) {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(cx)) << 32) |
               static_cast<std::uint64_t>(static_cast<std::uint32_t>(cy));
    }
    double cell_;
    std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> cells_;
};

/// A match found for a (tie point, target camera) projection, not yet verified.
struct Pending {
    std::int32_t ref_camera = -1;
    std::uint32_t ref_index = 0;
    bool target_is_extra = false;
    std::uint32_t target_index = 0;  // into the camera's keypoints, or into `extras`
};

std::uint32_t distance_bits(const Descriptor& a, const Descriptor& b) {
    return static_cast<std::uint32_t>(hamming_distance(a, b));
}

Eigen::Vector3d camera_centre(const Transform& pose) {
    const Eigen::Matrix3d rotation = pose.block<3, 3>(0, 0);
    const Eigen::Vector3d translation = pose.block<3, 1>(0, 3);
    return -(rotation.transpose() * translation);
}

const Observation* find_observation(const Track& track, std::int32_t camera_id) {
    const auto it = std::lower_bound(
        track.observations.begin(), track.observations.end(), camera_id,
        [](const Observation& o, std::int32_t id) { return o.camera_id < id; });
    if (it == track.observations.end() || it->camera_id != camera_id) return nullptr;
    return &*it;
}

bool eligible(const Track& track, const GuidedOptions& options) {
    return track.point.has_value() &&
           track.observations.size() >= static_cast<std::size_t>(std::max(options.min_track_len, 2));
}

}  // namespace

GuidedResult guided_match(const std::vector<Track>& tracks,
                          const std::map<std::int32_t, GuidedCamera>& cameras,
                          std::vector<KeypointSet>& keypoint_sets,
                          std::vector<PairMatches>& matches, const GuidedOptions& options,
                          const WindowDetector& detector, const Progress& progress) {
    GuidedResult result;
    if (tracks.empty() || cameras.size() < 2) {
        return result;
    }
    std::vector<std::size_t> guides;  // tracks allowed to guide
    for (std::size_t i = 0; i < tracks.size(); ++i) {
        if (eligible(tracks[i], options)) guides.push_back(i);
    }
    if (guides.empty()) {
        return result;
    }

    std::unordered_map<std::int32_t, KeypointSet*> set_of;
    for (KeypointSet& set : keypoint_sets) {
        set_of[set.camera_id] = &set;
    }

    // Keypoints already taken by a match or a track are never reused as a new
    // observation: that would silently merge two tie points.
    std::unordered_map<std::int32_t, std::vector<std::uint8_t>> used;
    for (const auto& entry : set_of) {
        used[entry.first].assign(entry.second->keypoints.size(), 0);
    }
    const auto mark = [&used](std::int32_t camera, std::uint32_t index) {
        const auto it = used.find(camera);
        if (it != used.end() && index < it->second.size()) it->second[index] = 1;
    };
    for (const PairMatches& pair : matches) {
        for (const KeypointMatch& m : pair.matches) {
            mark(pair.camera_a, m.index_a);
            mark(pair.camera_b, m.index_b);
        }
    }
    for (const Track& track : tracks) {
        for (const Observation& o : track.observations) mark(o.camera_id, o.keypoint_index);
    }

    const double window = options.window_px;
    const double cell_px = std::max({window, options.refill_min_distance_px, 1.0});
    const std::size_t neighbor_count = static_cast<std::size_t>(std::max(options.neighbors, 1));

    std::vector<std::int32_t> targets;
    for (const auto& entry : cameras) {
        if (set_of.count(entry.first) != 0) targets.push_back(entry.first);
    }

    std::size_t done = 0;
    for (const std::int32_t target : targets) {
        KeypointSet& target_set = *set_of.at(target);
        const GuidedCamera& target_cam = cameras.at(target);
        const Eigen::Matrix3d rotation = target_cam.pose.block<3, 3>(0, 0);
        const Eigen::Vector3d translation = target_cam.pose.block<3, 1>(0, 3);
        const Eigen::Vector3d centre = camera_centre(target_cam.pose);
        const double width = static_cast<double>(target_cam.calibration.width);
        const double height = static_cast<double>(target_cam.calibration.height);

        // Reference views: the aligned cameras nearest to the target.
        std::vector<std::pair<double, std::int32_t>> by_distance;
        for (const auto& entry : cameras) {
            if (entry.first == target || set_of.count(entry.first) == 0) continue;
            by_distance.emplace_back((camera_centre(entry.second.pose) - centre).squaredNorm(),
                                     entry.first);
        }
        std::sort(by_distance.begin(), by_distance.end());
        if (by_distance.size() > neighbor_count) by_distance.resize(neighbor_count);

        const std::size_t original = target_set.keypoints.size();
        PointGrid grid(cell_px);
        for (std::size_t i = 0; i < original; ++i) {
            grid.insert(static_cast<std::uint32_t>(i), target_set.keypoints[i].x, target_set.keypoints[i].y);
        }
        std::vector<WindowCandidate> extras;  // refilled keypoints, id = original + index
        std::vector<Pending> pending;
        std::vector<std::uint32_t> in_window;

        for (const std::size_t track_index : guides) {
            const Track& track = tracks[track_index];
            if (find_observation(track, target) != nullptr) continue;

            const Observation* reference = nullptr;
            for (const auto& near : by_distance) {
                reference = find_observation(track, near.second);
                if (reference != nullptr) break;
            }
            if (reference == nullptr) continue;
            const KeypointSet& ref_set = *set_of.at(reference->camera_id);
            if (reference->keypoint_index >= ref_set.descriptors.size()) continue;
            const Descriptor& ref_descriptor = ref_set.descriptors[reference->keypoint_index];

            const Eigen::Vector3d p_cam = rotation * *track.point + translation;
            if (!(p_cam.z() > 0.0)) continue;
            Eigen::Vector2d pixel;
            try {
                pixel = target_cam.calibration.project(p_cam);
            } catch (const std::exception&) {
                continue;  // not representable by the lens model
            }
            if (!(pixel.x() >= 0.0 && pixel.x() < width && pixel.y() >= 0.0 && pixel.y() < height)) {
                continue;
            }
            ++result.proposed;

            // Detector convention: pixel centre k is at coordinate k.
            const double cx = pixel.x() - 0.5;
            const double cy = pixel.y() - 0.5;

            // Existing keypoints inside the window, nearest descriptor first.
            in_window.clear();
            grid.query(cx, cy, window, [&](std::uint32_t id) {
                if (id >= original) return;
                const Keypoint& kp = target_set.keypoints[id];
                const double dx = static_cast<double>(kp.x) - cx;
                const double dy = static_cast<double>(kp.y) - cy;
                if (dx * dx + dy * dy <= window * window) in_window.push_back(id);
            });
            std::uint32_t best = 0;
            std::uint32_t best_distance = ~0U;
            std::uint32_t second_distance = ~0U;
            for (const std::uint32_t id : in_window) {
                const std::uint32_t d = distance_bits(ref_descriptor, target_set.descriptors[id]);
                if (d < best_distance || (d == best_distance && id < best)) {
                    second_distance = best_distance;
                    best_distance = d;
                    best = id;
                } else if (d < second_distance) {
                    second_distance = d;
                }
            }
            bool accepted = false;
            if (!in_window.empty() &&
                best_distance <= static_cast<std::uint32_t>(options.max_descriptor_distance)) {
                const bool distinct =
                    in_window.size() < 2 ||
                    static_cast<double>(best_distance) <
                        static_cast<double>(options.ratio) * static_cast<double>(second_distance);
                const std::vector<std::uint8_t>& taken = used.at(target);
                if (distinct && taken[best] == 0) {
                    Pending p;
                    p.ref_camera = reference->camera_id;
                    p.ref_index = reference->keypoint_index;
                    p.target_index = best;
                    pending.push_back(p);
                    used.at(target)[best] = 1;
                    accepted = true;
                }
            }
            if (accepted || !options.refill || !detector) continue;

            // Nothing usable among the existing keypoints: look for a new one.
            WindowRect rect;
            rect.x_min = static_cast<float>(cx - window);
            rect.y_min = static_cast<float>(cy - window);
            rect.x_max = static_cast<float>(cx + window);
            rect.y_max = static_cast<float>(cy + window);
            const std::vector<WindowCandidate> found = detector(target, rect);
            const WindowCandidate* choice = nullptr;
            std::uint32_t choice_distance = ~0U;
            for (const WindowCandidate& candidate : found) {
                const double dx = static_cast<double>(candidate.keypoint.x) - cx;
                const double dy = static_cast<double>(candidate.keypoint.y) - cy;
                if (dx * dx + dy * dy > window * window) continue;
                bool duplicate = false;
                grid.query(static_cast<double>(candidate.keypoint.x),
                           static_cast<double>(candidate.keypoint.y), options.refill_min_distance_px,
                           [&](std::uint32_t id) {
                               const Keypoint& other = id < original
                                                           ? target_set.keypoints[id]
                                                           : extras[id - original].keypoint;
                               const double ox = static_cast<double>(other.x) -
                                                 static_cast<double>(candidate.keypoint.x);
                               const double oy = static_cast<double>(other.y) -
                                                 static_cast<double>(candidate.keypoint.y);
                               if (ox * ox + oy * oy <
                                   options.refill_min_distance_px * options.refill_min_distance_px) {
                                   duplicate = true;
                               }
                           });
                if (duplicate) continue;
                const std::uint32_t d = distance_bits(ref_descriptor, candidate.descriptor);
                if (d <= static_cast<std::uint32_t>(options.max_descriptor_distance) &&
                    d < choice_distance) {
                    choice = &candidate;
                    choice_distance = d;
                }
            }
            if (choice != nullptr) {
                Pending p;
                p.ref_camera = reference->camera_id;
                p.ref_index = reference->keypoint_index;
                p.target_is_extra = true;
                p.target_index = static_cast<std::uint32_t>(extras.size());
                pending.push_back(p);
                grid.insert(static_cast<std::uint32_t>(original + extras.size()),
                            choice->keypoint.x, choice->keypoint.y);
                extras.push_back(*choice);
            }
        }

        // 3-D check, one reference camera at a time: a pair of tiny keypoint
        // sets holding just the new matches, so nothing is added to the real
        // sets until the match has passed.
        std::map<std::int32_t, std::vector<std::size_t>> by_reference;
        for (std::size_t i = 0; i < pending.size(); ++i) {
            by_reference[pending[i].ref_camera].push_back(i);
        }
        std::vector<std::uint8_t> keep(pending.size(), 0);
        for (const auto& group : by_reference) {
            const GuidedCamera& ref_cam = cameras.at(group.first);
            const KeypointSet& ref_set = *set_of.at(group.first);
            KeypointSet tmp_ref;
            KeypointSet tmp_target;
            std::vector<KeypointMatch> tmp_matches;
            for (const std::size_t i : group.second) {
                const Pending& p = pending[i];
                tmp_ref.keypoints.push_back(ref_set.keypoints[p.ref_index]);
                tmp_target.keypoints.push_back(p.target_is_extra ? extras[p.target_index].keypoint
                                                                 : target_set.keypoints[p.target_index]);
                const auto k = static_cast<std::uint32_t>(tmp_matches.size());
                tmp_matches.push_back(KeypointMatch{k, k});
            }
            PairView view_ref;
            view_ref.calibration = &ref_cam.calibration;
            view_ref.pose = ref_cam.pose;
            view_ref.keypoints = &tmp_ref;
            PairView view_target;
            view_target.calibration = &target_cam.calibration;
            view_target.pose = target_cam.pose;
            view_target.keypoints = &tmp_target;
            const Ransac3dResult verdict =
                verify_pair_3d(tmp_matches, view_ref, view_target, options.verify);
            for (std::size_t k = 0; k < group.second.size(); ++k) {
                keep[group.second[k]] = verdict.consistent[k];
            }
        }

        // Commit what passed: new keypoints first, then the matches.
        std::vector<std::int64_t> final_index(extras.size(), -1);
        for (std::size_t i = 0; i < pending.size(); ++i) {
            if (keep[i] == 0 || !pending[i].target_is_extra) continue;
            const std::size_t e = pending[i].target_index;
            final_index[e] = static_cast<std::int64_t>(target_set.keypoints.size());
            target_set.keypoints.push_back(extras[e].keypoint);
            target_set.descriptors.push_back(extras[e].descriptor);
            ++result.refilled;
        }
        // New keypoints extend `used` for the camera so later cameras see them.
        used.at(target).resize(target_set.keypoints.size(), 1);
        for (std::size_t i = 0; i < pending.size(); ++i) {
            if (keep[i] == 0) continue;
            const Pending& p = pending[i];
            const std::uint32_t target_index =
                p.target_is_extra ? static_cast<std::uint32_t>(final_index[p.target_index])
                                  : p.target_index;
            if (p.target_is_extra) {
                ++result.accepted_projected;
            } else {
                ++result.accepted_local;
            }
            const bool ref_first = p.ref_camera < target;
            const std::int32_t cam_a = ref_first ? p.ref_camera : target;
            const std::int32_t cam_b = ref_first ? target : p.ref_camera;
            const KeypointMatch match = ref_first ? KeypointMatch{p.ref_index, target_index}
                                                  : KeypointMatch{target_index, p.ref_index};
            const auto it = std::lower_bound(
                matches.begin(), matches.end(), std::make_pair(cam_a, cam_b),
                [](const PairMatches& pair, const std::pair<std::int32_t, std::int32_t>& key) {
                    if (pair.camera_a != key.first) return pair.camera_a < key.first;
                    return pair.camera_b < key.second;
                });
            if (it != matches.end() && it->camera_a == cam_a && it->camera_b == cam_b) {
                it->matches.push_back(match);
            } else {
                PairMatches fresh;
                fresh.camera_a = cam_a;
                fresh.camera_b = cam_b;
                fresh.matches.push_back(match);
                matches.insert(it, std::move(fresh));
            }
        }

        ++done;
        progress.update("guided", static_cast<double>(done) / static_cast<double>(targets.size()));
        if (progress.is_cancelled()) {
            throw CancelledError("MatchPhotos was cancelled");
        }
    }

    // Pairs that gained matches keep the sorted-by-index_a invariant.
    for (PairMatches& pair : matches) {
        if (!std::is_sorted(pair.matches.begin(), pair.matches.end(),
                            [](const KeypointMatch& x, const KeypointMatch& y) {
                                return x.index_a < y.index_a;
                            })) {
            std::stable_sort(pair.matches.begin(), pair.matches.end(),
                             [](const KeypointMatch& x, const KeypointMatch& y) {
                                 return x.index_a < y.index_a;
                             });
        }
    }
    return result;
}

GuidedAvailability guided_availability(const Chunk& chunk) {
    GuidedAvailability out;
    for (const Camera& camera : chunk.cameras()) {
        if (camera.enabled) ++out.aligned_cameras;
    }
    for (const Track& track : chunk.tie_points().tracks) {
        if (track.point.has_value()) ++out.triangulated_tracks;
    }
    return out;
}

GuidedResult run_guided_matching(const Document& document, const Chunk& chunk,
                                 std::vector<KeypointSet>& keypoint_sets,
                                 std::vector<PairMatches>& matches, const GuidedOptions& options,
                                 bool apply_masks, const Progress& progress) {
    std::map<std::int32_t, GuidedCamera> cameras;
    std::unordered_map<std::int32_t, const Camera*> camera_of;
    for (const Camera& camera : chunk.cameras()) {
        if (!camera.enabled) continue;
        GuidedCamera entry;
        entry.calibration = sensor_pipeline_calibration(effective_sensor(chunk, camera));
        entry.pose = camera.pose;
        cameras.emplace(camera.id, entry);
        camera_of.emplace(camera.id, &camera);
    }

    // The scale space of the camera being processed; guided_match works one
    // target camera at a time, so a single cached entry is enough.
    struct Cached {
        std::int32_t camera_id = -1;
        ScaleSpace space;
        int width = 0;
        int height = 0;
    };
    auto cache = std::make_shared<Cached>();
    DogParams dog_params;
    dog_params.contrast_threshold = kRefillContrastThreshold;
    const DogDetector window_detector(dog_params);

    const WindowDetector detector = [&, cache](std::int32_t camera_id, const WindowRect& rect) {
        if (cache->camera_id != camera_id) {
            const Image image = load_camera_image(document, chunk, *camera_of.at(camera_id));
            cache->width = image.width();
            cache->height = image.height();
            cache->space = DogDetector().build_scale_space(image.to_luminance());
            cache->camera_id = camera_id;
        }
        const Mask* mask = mask::matching_mask(chunk, camera_id, apply_masks);
        std::vector<Detection> detections = detect_in_window(
            window_detector, cache->space, rect.x_min, rect.y_min, rect.x_max, rect.y_max);
        if (mask != nullptr) {
            detections.erase(
                std::remove_if(detections.begin(), detections.end(),
                               [&](const Detection& d) {
                                   return mask::keypoint_is_masked(
                                       *mask, static_cast<double>(d.keypoint.x),
                                       static_cast<double>(d.keypoint.y), cache->width,
                                       cache->height);
                               }),
                detections.end());
        }
        std::vector<WindowCandidate> out;
        out.reserve(detections.size());
        const std::vector<Descriptor> descriptors = compute_mldb(cache->space, detections);
        for (std::size_t i = 0; i < detections.size(); ++i) {
            out.push_back(WindowCandidate{detections[i].keypoint, descriptors[i]});
        }
        return out;
    };

    return guided_match(chunk.tie_points().tracks, cameras, keypoint_sets, matches, options,
                        detector, progress);
}

}  // namespace alphashape::match
