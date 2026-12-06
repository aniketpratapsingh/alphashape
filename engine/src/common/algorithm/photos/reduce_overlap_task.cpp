#include "common/algorithm/photos/reduce_overlap_task.hpp"

#include <algorithm>
#include <cstddef>
#include <queue>
#include <string>
#include <utility>

#include "base/utils/error.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"

namespace alphashape {
namespace {

Chunk* locate_chunk(Document& document, std::int32_t chunk_id) {
    for (auto& workspace : document.workspaces()) {
        if (Chunk* chunk = workspace->find_chunk(chunk_id)) {
            return chunk;
        }
    }
    return nullptr;
}

Camera* find_camera(Chunk& chunk, std::int32_t id) {
    for (Camera& camera : chunk.cameras()) {
        if (camera.id == id) {
            return &camera;
        }
    }
    return nullptr;
}

/// Clears `enabled` on a fixed set of cameras; undo restores the flags the
/// cameras had.
class DisableCamerasCommand : public StagedMutation {
public:
    DisableCamerasCommand(std::int32_t chunk_id, std::vector<std::int32_t> cameras)
        : chunk_id_(chunk_id), cameras_(std::move(cameras)) {}

    std::string name() const override { return "Reduce overlap"; }

protected:
    void validate(Document& document) override {
        Chunk* chunk = locate_chunk(document, chunk_id_);
        if (chunk == nullptr) {
            throw ValueError("no chunk with id " + std::to_string(chunk_id_));
        }
        for (const std::int32_t id : cameras_) {
            if (find_camera(*chunk, id) == nullptr) {
                throw ValueError("no camera with id " + std::to_string(id));
            }
        }
    }

    void stage(Document& document) override {
        Chunk& chunk = *locate_chunk(document, chunk_id_);
        before_.clear();
        for (const std::int32_t id : cameras_) {
            before_.push_back(find_camera(chunk, id)->enabled);
        }
    }

    void commit(Document& document) override {
        Chunk& chunk = *locate_chunk(document, chunk_id_);
        for (const std::int32_t id : cameras_) {
            find_camera(chunk, id)->enabled = false;
        }
    }

    void restore(Document& document) override {
        Chunk& chunk = *locate_chunk(document, chunk_id_);
        for (std::size_t i = 0; i < before_.size(); ++i) {
            if (Camera* camera = find_camera(chunk, cameras_[i])) {
                camera->enabled = before_[i];
            }
        }
    }

private:
    std::int32_t chunk_id_;
    std::vector<std::int32_t> cameras_;
    std::vector<bool> before_;
};

/// Entry of the lazy priority queue: the best score first, then the lower
/// camera index (cameras are indexed in ascending id order).
struct Entry {
    double score = 0.0;
    std::size_t camera = 0;
    bool operator<(const Entry& other) const {
        if (score != other.score) {
            return score < other.score;
        }
        return camera > other.camera;
    }
};

}  // namespace

std::vector<std::int32_t> select_redundant_cameras(const std::vector<Track>& tracks,
                                                   const std::vector<std::int32_t>& enabled,
                                                   const std::vector<std::int32_t>& candidates,
                                                   const ReduceOverlapOptions& options) {
    if (options.min_views < 2) {
        throw ValueError("ReduceOverlap: min_views must be at least 2");
    }
    if (!(options.coverage_ratio >= 0.0 && options.coverage_ratio <= 1.0)) {
        throw ValueError("ReduceOverlap: coverage_ratio must be within [0, 1]");
    }
    if (!(options.max_disable_ratio >= 0.0 && options.max_disable_ratio <= 1.0)) {
        throw ValueError("ReduceOverlap: max_disable_ratio must be within [0, 1]");
    }

    std::vector<std::int32_t> ids = enabled;
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    const auto index_of = [&](std::int32_t id) -> std::ptrdiff_t {
        const auto it = std::lower_bound(ids.begin(), ids.end(), id);
        return it != ids.end() && *it == id ? it - ids.begin() : -1;
    };

    // Per camera: the tracks it sees. `views[t]` is the live count of enabled
    // cameras seeing track t.
    const std::size_t min_views = static_cast<std::size_t>(options.min_views);
    std::vector<std::size_t> views(tracks.size(), 0);
    std::vector<std::vector<std::size_t>> seen(ids.size());
    for (std::size_t t = 0; t < tracks.size(); ++t) {
        for (const Observation& observation : tracks[t].observations) {
            const std::ptrdiff_t c = index_of(observation.camera_id);
            if (c < 0) {
                continue;
            }
            std::vector<std::size_t>& list = seen[static_cast<std::size_t>(c)];
            if (list.empty() || list.back() != t) {
                list.push_back(t);
                ++views[t];
            }
        }
    }

    // A camera can go when every strong track it sees keeps min_views without
    // it and enough of its tracks stay covered. `score` is the mean spare views
    // over the camera's tracks. A track with fewer than min_views live views is
    // weak: it neither blocks nor counts as covered.
    const auto evaluate = [&](std::size_t camera, double& score) {
        const std::vector<std::size_t>& list = seen[camera];
        if (list.empty()) {
            return false;
        }
        std::size_t covered = 0;
        double spare = 0.0;
        for (const std::size_t t : list) {
            const std::size_t count = views[t];
            if (count > min_views) {
                ++covered;
                spare += static_cast<double>(count - min_views);
            } else if (count == min_views) {
                return false;  // a protected track would drop below the minimum
            }
        }
        if (static_cast<double>(covered) <
            options.coverage_ratio * static_cast<double>(list.size())) {
            return false;
        }
        score = spare / static_cast<double>(list.size());
        return true;
    };

    const std::size_t budget = static_cast<std::size_t>(
        options.max_disable_ratio * static_cast<double>(ids.size()));
    std::priority_queue<Entry> queue;
    std::vector<bool> allowed(ids.size(), false);
    for (const std::int32_t id : candidates) {
        const std::ptrdiff_t c = index_of(id);
        if (c < 0) {
            continue;
        }
        allowed[static_cast<std::size_t>(c)] = true;
        double score = 0.0;
        if (evaluate(static_cast<std::size_t>(c), score)) {
            queue.push(Entry{score, static_cast<std::size_t>(c)});
        }
    }

    // Lazy greedy: disabling a camera only lowers the spare views of the
    // others, so a stored score is an upper bound. Re-evaluate the top entry;
    // accept it when it is unchanged, else push the fresh score back.
    std::vector<std::int32_t> disabled;
    std::vector<bool> gone(ids.size(), false);
    while (!queue.empty() && disabled.size() < budget) {
        const Entry top = queue.top();
        queue.pop();
        if (gone[top.camera] || !allowed[top.camera]) {
            continue;
        }
        double fresh = 0.0;
        if (!evaluate(top.camera, fresh)) {
            continue;
        }
        if (fresh < top.score) {
            queue.push(Entry{fresh, top.camera});
            continue;
        }
        gone[top.camera] = true;
        disabled.push_back(ids[top.camera]);
        for (const std::size_t t : seen[top.camera]) {
            --views[t];
        }
    }
    std::sort(disabled.begin(), disabled.end());
    return disabled;
}

std::unique_ptr<AbstractCommand> plan_reduce_overlap(const Document& document,
                                                     std::int32_t chunk_id,
                                                     const ReduceOverlapOptions& options,
                                                     bool use_selection) {
    const Chunk* chunk = locate_chunk(const_cast<Document&>(document), chunk_id);
    if (chunk == nullptr) {
        throw ValueError("ReduceOverlap needs an active chunk");
    }
    if (chunk->tie_points().tracks.empty()) {
        throw ValueError("ReduceOverlap: the chunk has no tracks; run MatchPhotos first");
    }
    std::vector<std::int32_t> enabled;
    std::vector<std::int32_t> candidates;
    for (const Camera& camera : chunk->cameras()) {
        if (!camera.enabled) {
            continue;
        }
        enabled.push_back(camera.id);
        if (!use_selection || camera.selected) {
            candidates.push_back(camera.id);
        }
    }
    std::vector<std::int32_t> picked =
        select_redundant_cameras(chunk->tie_points().tracks, enabled, candidates, options);
    if (picked.empty()) {
        return nullptr;
    }
    return std::make_unique<DisableCamerasCommand>(chunk_id, std::move(picked));
}

void ReduceOverlapTask::declare_params(Params& params) const {
    ParamSpec min_views{"min_views", ParamType::Int, std::int64_t{3},
                        "Every track seen by this many enabled cameras keeps at least this many "
                        "views (the overlap to preserve)."};
    min_views.minimum = std::int64_t{2};
    params.declare(min_views);
    ParamSpec coverage{"coverage_ratio", ParamType::Float, 0.5,
                       "A camera is disabled only when this fraction of its tracks stays seen "
                       "by min_views other cameras."};
    coverage.minimum = 0.0;
    coverage.maximum = 1.0;
    params.declare(coverage);
    ParamSpec limit{"max_disable_ratio", ParamType::Float, 0.4,
                    "Largest fraction of the enabled cameras that may be disabled."};
    limit.minimum = 0.0;
    limit.maximum = 1.0;
    params.declare(limit);
    params.declare({"use_selection", ParamType::Bool, false,
                    "Only disable cameras that are selected."});
}

std::vector<Stage> ReduceOverlapTask::stages() const {
    return {Stage{"reduce", 0}};
}

void ReduceOverlapTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("reduce", 0.0);
    ReduceOverlapOptions options;
    options.min_views = static_cast<int>(params.get_int("min_views"));
    options.coverage_ratio = params.get_float("coverage_ratio");
    options.max_disable_ratio = params.get_float("max_disable_ratio");
    const std::unique_ptr<AbstractCommand> command = plan_reduce_overlap(
        document, document.active_chunk_id(), options, params.get_bool("use_selection"));
    if (command) {
        command->apply(document);
    }
    progress.update("reduce", 1.0);
}

}  // namespace alphashape
