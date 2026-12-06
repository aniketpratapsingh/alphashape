#include "common/algorithm/point_cloud/filter_task.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/point_cloud/sampling.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "model/cloud/point_attributes.hpp"

namespace alphashape {
namespace {

/// One flag per point: nonzero when the point's class is in `names`.
std::vector<std::uint8_t> class_mask(const PointCloud& cloud,
                                     const std::vector<std::string>& names,
                                     const char* what) {
    std::vector<bool> wanted(256, false);
    for (const std::string& name : names) {
        const std::optional<PointClass> parsed = parse_point_class(name);
        if (!parsed.has_value()) {
            throw ValueError(std::string("FilterPointCloud: unknown ") + what + " class '" +
                             name + "'");
        }
        wanted[class_index(*parsed)] = true;
    }
    if (cloud.classes.size() != cloud.points.size()) {
        throw ValueError(std::string("FilterPointCloud: the point cloud has no classes, so a ") +
                         what + " class filter cannot apply");
    }
    std::vector<std::uint8_t> mask(cloud.points.size(), 0);
    for (std::size_t i = 0; i < mask.size(); ++i) {
        mask[i] = static_cast<std::uint8_t>(wanted[cloud.classes[i]] ? 1 : 0);
    }
    return mask;
}

}  // namespace

std::unique_ptr<AbstractCommand> make_filter_point_cloud_command(
    const Chunk& chunk, double point_spacing, const std::vector<std::string>& source,
    const std::vector<std::string>& target) {
    if (!std::isfinite(point_spacing) || point_spacing <= 0.0) {
        throw ValueError("FilterPointCloud: point_spacing must be a positive number");
    }
    const PointCloud& cloud = chunk.point_cloud();
    if (cloud.points.empty()) {
        throw ValueError("FilterPointCloud: the chunk has no point cloud; run BuildPointCloud first");
    }
    cloud::SampleSelection selection;
    if (!source.empty()) {
        selection.thin = class_mask(cloud, source, "source");
    }
    if (!target.empty()) {
        selection.prefer = class_mask(cloud, target, "target");
    }
    const cloud::SampleResult result = cloud::sample_indices(cloud, point_spacing, selection);
    PointCloud thinned = cloud::subset(cloud, result.kept);
    if (!result.confidence.empty()) {
        thinned.confidence = result.confidence;
    }
    return make_set_point_cloud_command(chunk.id(), std::move(thinned), "Filter Point Cloud");
}

void FilterPointCloudTask::declare_params(Params& params) const {
    ParamSpec spacing{"point_spacing", ParamType::Float, 0.0,
                      "Minimum point spacing in chunk units (required, greater than 0): one "
                      "point is kept per cubic cell of this edge length."};
    spacing.minimum = 0.0;
    params.declare(spacing);
    params.declare({"source", ParamType::StringList, std::vector<std::string>{},
                    "Class names (or indices) whose points are thinned. Empty = all points; "
                    "points of other classes are kept unchanged."});
    params.declare({"target", ParamType::StringList, std::vector<std::string>{},
                    "Class names (or indices) preferred as the survivor of a cell. Empty = "
                    "no preference (the point nearest the cell centre wins)."});
}

std::vector<Stage> FilterPointCloudTask::stages() const {
    return {Stage{"filter", 0}};
}

void FilterPointCloudTask::apply(Document& document, Params& params, const Progress& progress) {
    const double spacing = params.get_float("point_spacing");
    if (!std::isfinite(spacing) || spacing <= 0.0) {
        throw ValueError("FilterPointCloud: point_spacing must be a positive number");
    }
    const Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("FilterPointCloud needs an active chunk");
    }
    progress.update("filter", 0.0);
    const std::size_t before = chunk->point_cloud().points.size();
    std::unique_ptr<AbstractCommand> command = make_filter_point_cloud_command(
        *chunk, spacing, params.get_string_list("source"), params.get_string_list("target"));
    command->apply(document);
    progress.update("filter", 1.0);
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "FilterPointCloud: " << before << " -> "
                            << document.active_chunk()->point_cloud().points.size()
                            << " points at spacing " << spacing;
    }
}

}  // namespace alphashape
