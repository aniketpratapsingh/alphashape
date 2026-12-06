#include "common/algorithm/point_cloud/thin_tiepoints_task.hpp"

#include <cstddef>
#include <cstdint>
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

void ThinTiePointsTask::declare_params(Params& params) const {
    ParamSpec per_camera{"max_points_per_camera", ParamType::Int, std::int64_t{500},
                         "Tie points each camera keeps, ranked by track length and viewing "
                         "angle; a tie point stays when any camera keeps it. 0 = no limit."};
    per_camera.minimum = std::int64_t{0};
    params.declare(per_camera);
    ParamSpec min_length{"min_track_length", ParamType::Int, std::int64_t{3},
                         "Tie points seen by fewer cameras are removed."};
    min_length.minimum = std::int64_t{0};
    params.declare(min_length);
}

std::vector<Stage> ThinTiePointsTask::stages() const {
    return {Stage{"thin", 0}};
}

void ThinTiePointsTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("thin", 0.0);
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ThinTiePoints needs an active chunk");
    }
    const std::int64_t per_camera = params.get_int("max_points_per_camera");
    if (per_camera < 0) {
        throw ValueError("ThinTiePoints: max_points_per_camera must be >= 0");
    }
    sfm::ThinTiePointsOptions options;
    options.max_points_per_camera = static_cast<std::size_t>(per_camera);
    options.min_track_length = static_cast<int>(params.get_int("min_track_length"));

    const std::size_t total = chunk->tie_points().tracks.size();
    const std::vector<bool> remove = sfm::select_tracks_to_thin(*chunk, options);
    const std::size_t removed = sfm::count_flags(remove);
    const std::vector<std::pair<std::string, std::string>> meta = {
        {"thin_tie_points.total", std::to_string(total)},
        {"thin_tie_points.removed", std::to_string(removed)},
        {"thin_tie_points.kept", std::to_string(total - removed)},
    };
    const std::unique_ptr<AbstractCommand> command =
        sfm::plan_remove_tracks(*chunk, remove, meta, "Thin Tie Points");
    if (command) {
        command->apply(document);
    }
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ThinTiePoints: kept " << (total - removed) << "/" << total;
    }
    progress.update("thin", 1.0);
}

}  // namespace alphashape
