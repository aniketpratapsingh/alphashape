#include "common/algorithm/point_cloud/clean_tiepoints_task.hpp"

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

void CleanTiePointsTask::declare_params(Params& params) const {
    params.declare({"max_reprojection_px", ParamType::Float, 4.0,
                    "Remove a tie point whose worst reprojection error exceeds this (pixels); "
                    "0 turns the rule off."});
    ParamSpec min_length{"min_track_length", ParamType::Int, std::int64_t{2},
                         "Remove tie points seen by fewer cameras."};
    min_length.minimum = std::int64_t{0};
    params.declare(min_length);
    ParamSpec max_length{"max_track_length", ParamType::Int, std::int64_t{0},
                         "Remove tie points seen by more cameras; 0 = no cap."};
    max_length.minimum = std::int64_t{0};
    params.declare(max_length);
    params.declare({"remove_duplicates", ParamType::Bool, true,
                    "Remove all but one of the tie points that lie within "
                    "duplicate_distance_m of each other (the longest track stays)."});
    ParamSpec distance{"duplicate_distance_m", ParamType::Float, 0.0,
                       "Duplicate distance in metres; 0 = automatic (a tenth of the median "
                       "point spacing)."};
    distance.minimum = 0.0;
    params.declare(distance);
    params.declare({"remove_outliers", ParamType::Bool, true,
                    "Remove tie points whose reprojection error is above the median by more "
                    "than outlier_mad robust sigmas."});
    ParamSpec mad{"outlier_mad", ParamType::Float, 4.0,
                  "Robust sigmas (1.4826 x median absolute deviation) above the median error "
                  "that mark an outlier."};
    mad.minimum = 0.0;
    params.declare(mad);
}

std::vector<Stage> CleanTiePointsTask::stages() const {
    return {Stage{"clean", 0}};
}

void CleanTiePointsTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("clean", 0.0);
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("CleanTiePoints needs an active chunk");
    }
    sfm::CleanTiePointsOptions options;
    options.max_reprojection_px = params.get_float("max_reprojection_px");
    options.min_track_length = static_cast<int>(params.get_int("min_track_length"));
    options.max_track_length = static_cast<int>(params.get_int("max_track_length"));
    options.remove_duplicates = params.get_bool("remove_duplicates");
    options.duplicate_distance_m = params.get_float("duplicate_distance_m");
    options.remove_outliers = params.get_bool("remove_outliers");
    options.outlier_mad = params.get_float("outlier_mad");

    sfm::CleanTiePointsReport report;
    const std::vector<bool> remove = sfm::select_tracks_to_clean(*chunk, options, &report);
    const std::vector<std::pair<std::string, std::string>> meta = {
        {"clean_tie_points.total", std::to_string(report.total)},
        {"clean_tie_points.removed_length", std::to_string(report.removed_length)},
        {"clean_tie_points.removed_reprojection", std::to_string(report.removed_reprojection)},
        {"clean_tie_points.removed_outliers", std::to_string(report.removed_outliers)},
        {"clean_tie_points.removed_duplicates", std::to_string(report.removed_duplicates)},
        {"clean_tie_points.kept", std::to_string(report.kept)},
    };
    const std::unique_ptr<AbstractCommand> command =
        sfm::plan_remove_tracks(*chunk, remove, meta, "Clean Tie Points");
    if (command) {
        command->apply(document);
    }
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "CleanTiePoints: kept " << report.kept << "/" << report.total
                            << " (length " << report.removed_length << ", reprojection "
                            << report.removed_reprojection << ", outliers "
                            << report.removed_outliers << ", duplicates "
                            << report.removed_duplicates << ")";
    }
    progress.update("clean", 1.0);
}

}  // namespace alphashape
