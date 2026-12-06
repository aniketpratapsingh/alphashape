#include "common/algorithm/point_cloud/filter_tiepoints_task.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/sfm/tiepoint_ops.hpp"
#include "common/commands/command.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"

namespace alphashape {
namespace {

/// The id a camera entry names: a label first, else a numeric id.
std::int32_t resolve_camera_id(const Chunk& chunk, const std::string& text) {
    for (const Camera& camera : chunk.cameras()) {
        if (camera.label == text) {
            return camera.id;
        }
    }
    try {
        std::size_t used = 0;
        const long value = std::stol(text, &used);
        if (used == text.size()) {
            for (const Camera& camera : chunk.cameras()) {
                if (camera.id == value) {
                    return camera.id;
                }
            }
        }
    } catch (const std::exception&) {
        // fall through to the error below
    }
    throw ValueError("FilterTiePoints: no camera '" + text + "'");
}

/// The camera ids of the group a label or numeric id names.
std::vector<std::int32_t> resolve_group(const Chunk& chunk, const std::string& text) {
    for (const CameraGroup& group : chunk.camera_groups()) {
        if (group.label == text || std::to_string(group.id) == text) {
            return group.members;
        }
    }
    throw ValueError("FilterTiePoints: no camera group '" + text + "'");
}

}  // namespace

void FilterTiePointsTask::declare_params(Params& params) const {
    params.declare({"images", ParamType::StringList, std::vector<std::string>{},
                    "Labels (or numeric ids) of cameras; only tie points seen by at least one "
                    "of them are kept. Empty = no restriction."});
    ParamSpec count_min{"count_min", ParamType::Int, std::int64_t{0},
                        "Keep tie points seen by at least this many cameras; 0 = off."};
    count_min.minimum = std::int64_t{0};
    params.declare(count_min);
    ParamSpec count_max{"count_max", ParamType::Int, std::int64_t{0},
                        "Keep tie points seen by at most this many cameras; 0 = off."};
    count_max.minimum = std::int64_t{0};
    params.declare(count_max);
    params.declare({"group", ParamType::String, std::string{},
                    "Label of a camera group; only tie points seen by one of its cameras are "
                    "kept. Empty = no restriction."});
    params.declare({"selection", ParamType::Bool, false,
                    "Keep only the tie points seen by at least one selected camera."});
}

std::vector<Stage> FilterTiePointsTask::stages() const {
    return {Stage{"filter", 0}};
}

void FilterTiePointsTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("filter", 0.0);
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("FilterTiePoints needs an active chunk");
    }
    sfm::FilterTiePointsOptions options;
    for (const std::string& text : params.get_string_list("images")) {
        options.images.push_back(resolve_camera_id(*chunk, text));
        options.by_images = true;
    }
    const std::string group = params.get_string("group");
    if (!group.empty()) {
        options.group_cameras = resolve_group(*chunk, group);
        options.by_group = true;
    }
    options.by_selection = params.get_bool("selection");
    options.count_min = static_cast<int>(params.get_int("count_min"));
    options.count_max = static_cast<int>(params.get_int("count_max"));

    const std::size_t total = chunk->tie_points().tracks.size();
    const std::vector<bool> remove = sfm::select_tracks_to_filter(*chunk, options);
    const std::size_t removed = sfm::count_flags(remove);
    const std::vector<std::pair<std::string, std::string>> meta = {
        {"filter_tie_points.total", std::to_string(total)},
        {"filter_tie_points.removed", std::to_string(removed)},
        {"filter_tie_points.kept", std::to_string(total - removed)},
    };
    const std::unique_ptr<AbstractCommand> command =
        sfm::plan_remove_tracks(*chunk, remove, meta, "Filter Tie Points");
    if (command) {
        command->apply(document);
    }
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "FilterTiePoints: kept " << (total - removed) << "/" << total;
    }
    progress.update("filter", 1.0);
}

}  // namespace alphashape
