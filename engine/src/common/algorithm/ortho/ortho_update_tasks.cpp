#include "common/algorithm/ortho/ortho_update_tasks.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/ortho/build_orthomosaic_task.hpp"
#include "common/algorithm/ortho/seam_layer.hpp"
#include "common/core/assets.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"

namespace alphashape {
namespace {

/// BuildOrthomosaic parameters the update tasks do not expose: the grid, surface
/// and projection come from the base, and the edit plumbing is set by the task.
const std::set<std::string>& managed_params() {
    static const std::set<std::string> names = {
        "seamlines_base", "seamlines_release", "update_cameras", "surface_data",
        "resolution",     "projection",        "crs",            "seamlines_layer"};
    return names;
}

/// Declare every BuildOrthomosaic parameter the update tasks pass through.
void declare_build_params(Params& params) {
    BuildOrthomosaicTask build;
    Params all;
    build.declare_params(all);
    for (const ParamSpec& spec : all.specs()) {
        if (managed_params().count(spec.name) == 0) {
            params.declare(spec);
        }
    }
    params.declare({"asset_id", ParamType::Int, std::int64_t{-1},
                    "Id of the orthomosaic to start from. -1 selects the active one. It is "
                    "never modified: the result is a new asset."});
    params.declare({"seamlines_layer", ParamType::String, std::string(ortho::kSeamlinesLayer),
                    "Shape layer holding the hand-drawn seam constraints."});
}

/// A BuildOrthomosaic parameter set carrying the caller's pass-through values and
/// the base's grid, surface and projection.
Params make_build_params(const Params& params, const Orthomosaic& base,
                         const std::string& default_label) {
    Params build = make_params(builtin_registry().require("BuildOrthomosaic"));
    for (const ParamSpec& spec : params.specs()) {
        if (managed_params().count(spec.name) == 0 && build.declares(spec.name)) {
            build.set(spec.name, params.get(spec.name));
        }
    }
    if (params.get_string("label").empty()) {
        build.set("label", ParamValue{default_label});
    }
    build.set("resolution", ParamValue{base.raster.grid.pixel_size_x});
    if (base.epsg() != 0) {
        build.set("projection", ParamValue{static_cast<std::int64_t>(base.epsg())});
    }
    if (!base.surface.empty()) {
        build.set("surface_data", ParamValue{base.surface});
    }
    return build;
}

const OrthomosaicAsset* select_base(const Chunk& chunk, const std::string& task,
                                    std::int64_t asset_id) {
    if (asset_id > std::numeric_limits<std::int32_t>::max()) {
        throw ValueError(task + ": asset_id " + std::to_string(asset_id) + " is out of range");
    }
    const std::int32_t wanted =
        asset_id < 0 ? chunk.active_orthomosaic_id() : static_cast<std::int32_t>(asset_id);
    const OrthomosaicAsset* asset = find_asset(chunk.orthomosaics(), wanted);
    if (asset == nullptr && asset_id >= 0) {
        throw ValueError(task + ": no orthomosaic asset with id " + std::to_string(asset_id) +
                         " in this chunk");
    }
    if (asset == nullptr || !asset->data || asset->data->empty()) {
        throw ValueError(task + ": the chunk has no orthomosaic; run BuildOrthomosaic first");
    }
    if (asset->data->labels.size() != static_cast<std::size_t>(asset->data->raster.grid.width) *
                                          static_cast<std::size_t>(asset->data->raster.grid.height)) {
        throw ValueError(task + ": the orthomosaic has no seam label field to update");
    }
    return asset;
}

bool is_generated_shape(const Shape& shape) {
    const auto it = shape.attributes.find(ortho::kGeneratedMarker);
    return it != shape.attributes.end() && it->second == ortho::kGeneratedBy;
}

std::string checked_layer(const Params& params, const std::string& task) {
    const std::string layer = params.get_string("seamlines_layer");
    if (layer.empty()) {
        throw ValueError(task + ": seamlines_layer must name a shape layer");
    }
    return layer;
}

Progress forward_progress(const Progress& progress, const std::string& stage) {
    return Progress{[&progress, stage](const std::string&, double fraction) {
                        progress.update(stage, fraction);
                    },
                    progress.cancelled};
}

}  // namespace

// -- UpdateOrthomosaic ----------------------------------------------------------

void UpdateOrthomosaicTask::declare_params(Params& params) const {
    declare_build_params(params);
    params.declare({"changed_cameras", ParamType::StringList, std::vector<std::string>{},
                    "Ids of cameras that changed since the orthomosaic was built (re-aligned "
                    "or newly enabled). Every block such a camera can see is regenerated. "
                    "Cameras that were disabled or removed need no entry: blocks whose seam "
                    "labels name them are always regenerated."});
}

std::vector<Stage> UpdateOrthomosaicTask::stages() const {
    return {Stage{"validate", 0}, Stage{"update", 0}};
}

void UpdateOrthomosaicTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("validate", 0.0);
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("UpdateOrthomosaic needs an active chunk");
    }
    const OrthomosaicAsset* const base_asset =
        select_base(*chunk, std::string("UpdateOrthomosaic"), params.get_int("asset_id"));
    const std::string layer = checked_layer(params, "UpdateOrthomosaic");
    const std::int32_t base_id = base_asset->id;

    Params build = make_build_params(params, *base_asset->data, "Updated");
    build.set("seamlines_layer", ParamValue{layer});
    build.set("seamlines_base", ParamValue{static_cast<std::int64_t>(base_id)});
    build.set("update_cameras", ParamValue{params.get_string_list("changed_cameras")});
    progress.update("validate", 1.0);

    progress.update("update", 0.0);
    run_task(builtin_registry(), document, "BuildOrthomosaic", build,
             forward_progress(progress, "update"));
    progress.update("update", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        const OrthoBlockRunStats stats = last_orthomosaic_block_stats();
        log(LogLevel::Info) << "UpdateOrthomosaic: regenerated " << stats.blocks_processed
                            << " of " << stats.blocks_total << " block(s) of orthomosaic "
                            << base_id;
    }
}

// -- ResetOrthomosaic -----------------------------------------------------------

void ResetOrthomosaicTask::declare_params(Params& params) const {
    declare_build_params(params);
    params.declare({"full", ParamType::Bool, false,
                    "Rebuild the whole orthomosaic from scratch, dropping the base's seam "
                    "labels, instead of re-solving only the blocks around the removed "
                    "constraints."});
    params.declare({"rebuild", ParamType::Bool, true,
                    "false only deletes the hand-drawn constraints from the layer and "
                    "builds nothing (the orthomosaic keeps the seams the edits made)."});
}

std::vector<Stage> ResetOrthomosaicTask::stages() const {
    return {Stage{"validate", 0}, Stage{"reset", 0}, Stage{"finish", 0}};
}

void ResetOrthomosaicTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("validate", 0.0);
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ResetOrthomosaic needs an active chunk");
    }
    const OrthomosaicAsset* const base_asset =
        select_base(*chunk, std::string("ResetOrthomosaic"), params.get_int("asset_id"));
    const std::string layer = checked_layer(params, "ResetOrthomosaic");
    const bool full = params.get_bool("full");
    const bool rebuild = params.get_bool("rebuild");
    const std::int32_t base_id = base_asset->id;
    const bool constrained = ortho::has_seam_constraints(*chunk, layer);
    progress.update("validate", 1.0);

    progress.update("reset", 0.0);
    bool built = false;
    if (rebuild && (full || constrained)) {
        Params build = make_build_params(params, *base_asset->data, "Reset");
        if (full) {
            build.set("seamlines_layer", ParamValue{std::string{}});
        } else {
            build.set("seamlines_layer", ParamValue{layer});
            build.set("seamlines_base", ParamValue{static_cast<std::int64_t>(base_id)});
            build.set("seamlines_release", ParamValue{true});
        }
        // `base_asset` may dangle once the build appends an asset; nothing below
        // uses it.
        run_task(builtin_registry(), document, "BuildOrthomosaic", build,
                 forward_progress(progress, "reset"));
        built = true;
    }
    progress.update("reset", 1.0);

    // The constraints are spent: remove them only after the rebuild succeeded, so a
    // failed run leaves the layer as it was.
    progress.update("finish", 0.0);
    chunk = document.active_chunk();
    std::size_t removed = 0;
    {
        auto& features = chunk->shapes().features;
        const auto first = std::remove_if(
            features.begin(), features.end(), [&layer](const Shape& shape) {
                return shape.layer == layer && !is_generated_shape(shape) &&
                       shape.type != ShapeType::Point;
            });
        removed = static_cast<std::size_t>(features.end() - first);
        features.erase(first, features.end());
    }
    // Seams exported earlier now describe the old asset: refresh them from the new
    // one. With the constraints gone BuildSeamlines only exports, it never rebuilds.
    const bool had_generated =
        std::any_of(chunk->shapes().features.begin(), chunk->shapes().features.end(),
                    [&layer](const Shape& shape) {
                        return shape.layer == layer && is_generated_shape(shape);
                    });
    if (built && had_generated && layer == ortho::kSeamlinesLayer) {
        Params export_seams = make_params(builtin_registry().require("BuildSeamlines"));
        run_task(builtin_registry(), document, "BuildSeamlines", export_seams);
    }
    progress.update("finish", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        const OrthoBlockRunStats stats = last_orthomosaic_block_stats();
        log(LogLevel::Info) << "ResetOrthomosaic: removed " << removed << " constraint shape(s)"
                            << (built ? ", regenerated " + std::to_string(stats.blocks_processed) +
                                            " of " + std::to_string(stats.blocks_total) +
                                            " block(s)"
                                      : std::string{});
    }
}

}  // namespace alphashape
