#include "common/algorithm/point_cloud/clean_task.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/point_cloud/sampling.hpp"
#include "common/commands/command.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "model/cloud/cleaning.hpp"

namespace alphashape {
namespace {

Chunk& require_cloud_chunk(Document& document, const char* task) {
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error(std::string(task) + " needs an active chunk");
    }
    if (chunk->point_cloud().points.empty()) {
        throw ValueError(std::string(task) + ": the chunk has no point cloud; "
                                             "run BuildPointCloud first");
    }
    return *chunk;
}

std::size_t count_flags(const std::vector<std::uint8_t>& flags) {
    return static_cast<std::size_t>(
        std::count_if(flags.begin(), flags.end(), [](std::uint8_t f) { return f != 0; }));
}

}  // namespace

// ---------------------------------------------------------------------------
// CleanPointCloud
// ---------------------------------------------------------------------------

void CleanPointCloudTask::declare_params(Params& params) const {
    ParamSpec lo{"min_confidence", ParamType::Float, 0.0,
                 "Remove points whose confidence is below this value (0 = keep all)."};
    lo.minimum = 0.0;
    params.declare(lo);
    params.declare({"max_confidence", ParamType::Float, 1.0,
                    "Remove points whose confidence is above this value (1 = no upper bound)."});
    params.declare({"select_only", ParamType::Bool, false,
                    "Mark the weak points as selected instead of removing them."});
    ParamSpec component{"min_component_points", ParamType::Int, std::int64_t{0},
                        "Remove points in connected components of fewer than this many "
                        "points (0 = off)."};
    component.minimum = std::int64_t{0};
    params.declare(component);
    ParamSpec radius{"component_radius", ParamType::Float, 0.0,
                     "Distance within which two points are connected, in chunk units "
                     "(0 = twice the estimated point spacing)."};
    radius.minimum = 0.0;
    params.declare(radius);
}

std::vector<Stage> CleanPointCloudTask::stages() const {
    return {Stage{"clean", 0}};
}

void CleanPointCloudTask::apply(Document& document, Params& params, const Progress& progress) {
    const double min_confidence = params.get_float("min_confidence");
    const double max_confidence = params.get_float("max_confidence");
    const bool select_only = params.get_bool("select_only");
    const std::int64_t min_component = params.get_int("min_component_points");
    double radius = params.get_float("component_radius");
    if (min_component < 0) {
        throw ValueError("CleanPointCloud: min_component_points must not be negative");
    }
    if (!std::isfinite(radius) || radius < 0.0) {
        throw ValueError("CleanPointCloud: component_radius must not be negative");
    }
    Chunk& chunk = require_cloud_chunk(document, "CleanPointCloud");
    const PointCloud& cloud = chunk.point_cloud();
    progress.update("clean", 0.0);

    std::vector<std::uint8_t> weak = cloud::weak_by_confidence(cloud, min_confidence, max_confidence);
    if (min_component > 1) {
        if (radius == 0.0) {
            radius = 2.0 * cloud::estimate_spacing(cloud);
        }
        if (radius > 0.0) {
            const std::vector<std::uint8_t> speckle =
                cloud::small_components(cloud, radius, static_cast<std::size_t>(min_component));
            for (std::size_t i = 0; i < weak.size(); ++i) {
                weak[i] = static_cast<std::uint8_t>(weak[i] != 0 || speckle[i] != 0 ? 1 : 0);
            }
        }
    }
    const std::size_t flagged = count_flags(weak);
    if (flagged == 0) {
        progress.update("clean", 1.0);
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "CleanPointCloud: no weak points";
        }
        return;
    }
    PointCloud after;
    if (select_only) {
        after = cloud;
        if (after.selected.size() != after.points.size()) {
            after.selected.assign(after.points.size(), 0);
        }
        for (std::size_t i = 0; i < weak.size(); ++i) {
            if (weak[i] != 0) {
                after.selected[i] = 1;
            }
        }
    } else {
        if (flagged == cloud.points.size()) {
            throw ValueError("CleanPointCloud: the thresholds would remove every point");
        }
        cloud::CompactionRecord discarded;
        after = cloud::split_removed(cloud, weak, discarded);
    }
    std::unique_ptr<AbstractCommand> command =
        make_set_point_cloud_command(chunk.id(), std::move(after), "Clean Point Cloud");
    command->apply(document);
    progress.update("clean", 1.0);
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "CleanPointCloud: " << flagged
                            << (select_only ? " points selected" : " points removed");
    }
}

// ---------------------------------------------------------------------------
// CompactPointCloud
// ---------------------------------------------------------------------------

void CompactPointCloudTask::declare_params(Params&) const {}

std::vector<Stage> CompactPointCloudTask::stages() const {
    return {Stage{"compact", 0}};
}

void CompactPointCloudTask::apply(Document& document, Params&, const Progress& progress) {
    Chunk& chunk = require_cloud_chunk(document, "CompactPointCloud");
    const PointCloud& cloud = chunk.point_cloud();
    progress.update("compact", 0.0);
    const std::size_t flagged = cloud.selected.size() == cloud.points.size()
                                    ? count_flags(cloud.selected)
                                    : 0;
    if (flagged == 0) {
        progress.update("compact", 1.0);
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "CompactPointCloud: no selected points";
        }
        return;
    }
    if (flagged == cloud.points.size()) {
        throw ValueError("CompactPointCloud: every point is selected; nothing would be left");
    }
    auto record = std::make_shared<cloud::CompactionRecord>();
    PointCloud kept = cloud::split_removed(cloud, cloud.selected, *record);
    std::unique_ptr<AbstractCommand> command =
        make_set_point_cloud_command(chunk.id(), std::move(kept), "Compact Point Cloud");
    command->apply(document);
    chunk.set_compaction_record(std::move(record));
    progress.update("compact", 1.0);
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "CompactPointCloud: removed " << flagged << " points";
    }
}

// ---------------------------------------------------------------------------
// RestorePoints
// ---------------------------------------------------------------------------

void RestorePointsTask::declare_params(Params&) const {}

std::vector<Stage> RestorePointsTask::stages() const {
    return {Stage{"restore", 0}};
}

void RestorePointsTask::apply(Document& document, Params&, const Progress& progress) {
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("RestorePoints needs an active chunk");
    }
    progress.update("restore", 0.0);
    const std::shared_ptr<const cloud::CompactionRecord> record = chunk->compaction_record();
    if (!record) {
        progress.update("restore", 1.0);
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "RestorePoints: no compacted points to restore";
        }
        return;
    }
    PointCloud restored = cloud::merge_removed(chunk->point_cloud(), *record);
    std::unique_ptr<AbstractCommand> command =
        make_set_point_cloud_command(chunk->id(), std::move(restored), "Restore Points");
    command->apply(document);
    chunk->set_compaction_record(nullptr);
    progress.update("restore", 1.0);
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "RestorePoints: restored " << record->removed.points.size()
                            << " points";
    }
}

}  // namespace alphashape
