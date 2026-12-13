#include "common/algorithm/point_cloud/merge_task.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/point_cloud/merge.hpp"
#include "common/commands/asset_commands.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"

namespace alphashape {
namespace {

Chunk& require_active_chunk(Document& document, const char* task) {
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error(std::string(task) + " needs an active chunk");
    }
    return *chunk;
}

/// Parse decimal asset ids; rejects junk and repeats.
std::vector<std::int32_t> parse_ids(const std::vector<std::string>& texts, const char* task) {
    std::vector<std::int32_t> ids;
    for (const std::string& text : texts) {
        char* end = nullptr;
        errno = 0;
        const long value = std::strtol(text.c_str(), &end, 10);
        if (text.empty() || end == nullptr || *end != '\0' || errno != 0 || value < 0 ||
            value > 2147483647L) {
            throw ValueError(std::string(task) + ": '" + text + "' is not an asset id");
        }
        const std::int32_t id = static_cast<std::int32_t>(value);
        if (std::find(ids.begin(), ids.end(), id) != ids.end()) {
            throw ValueError(std::string(task) + ": asset id " + text + " is listed twice");
        }
        ids.push_back(id);
    }
    return ids;
}

std::string join_ids(const std::vector<std::int32_t>& ids) {
    std::string out;
    for (const std::int32_t id : ids) {
        if (!out.empty()) {
            out += ",";
        }
        out += std::to_string(id);
    }
    return out;
}

/// Record what a task created, in the chunk meta (undoable, restored on revert).
void record_result(Document& document, std::int32_t chunk_id, const std::string& task,
                   const std::vector<std::int32_t>& created,
                   const std::vector<std::int32_t>& sources) {
    make_set_chunk_meta_command(chunk_id, task + "/result/asset_ids", join_ids(created))
        ->apply(document);
    if (!sources.empty()) {
        make_set_chunk_meta_command(chunk_id, task + "/result/source_ids", join_ids(sources))
            ->apply(document);
    }
}

}  // namespace

// --- MergeAssets -------------------------------------------------------------

void MergeAssetsTask::declare_params(Params& params) const {
    ParamSpec type{"type", ParamType::String, std::string{"point_cloud"},
                   "Kind of asset to merge: \"point_cloud\" or \"model\"."};
    type.choices = {"point_cloud", "model"};
    params.declare(type);
    params.declare({"asset_ids", ParamType::StringList, std::vector<std::string>{},
                    "Ids of the assets to merge (at least two). Empty = every enabled, "
                    "non-empty asset of the type."});
    ParamSpec merge{"merge", ParamType::String, std::string{"union"},
                    "How point clouds combine: \"union\" keeps every point, \"intersect\" "
                    "keeps the points lying in voxels occupied by every cloud, \"difference\" "
                    "keeps the points of the first cloud whose voxel no other cloud occupies. "
                    "Models are always concatenated."};
    merge.choices = {"union", "intersect", "difference"};
    params.declare(merge);
    ParamSpec voxel{"voxel_size", ParamType::Float, 0.0,
                    "Voxel edge in chunk units. 0 = automatic: intersect/difference use the "
                    "coarser of the clouds' point spacings, union keeps every point. A "
                    "positive value also thins a union to one point per voxel."};
    voxel.minimum = 0.0;
    params.declare(voxel);
    params.declare({"label", ParamType::String, std::string{},
                    "Label of the new asset. Empty selects the default name."});
}

std::vector<Stage> MergeAssetsTask::stages() const {
    return {Stage{"merge", 0}};
}

void MergeAssetsTask::apply(Document& document, Params& params, const Progress& progress) {
    const std::string type = params.get_string("type");
    const std::string merge_text = params.get_string("merge");
    const double voxel_size = params.get_float("voxel_size");
    if (type != "point_cloud" && type != "model") {
        throw ValueError("MergeAssets: type must be \"point_cloud\" or \"model\"");
    }
    const std::optional<cloud::MergeMode> mode = cloud::parse_merge_mode(merge_text);
    if (!mode.has_value()) {
        throw ValueError("MergeAssets: merge must be \"union\", \"intersect\" or \"difference\"");
    }
    if (!std::isfinite(voxel_size) || voxel_size < 0.0) {
        throw ValueError("MergeAssets: voxel_size must be 0 (automatic) or positive");
    }
    std::vector<std::int32_t> ids = parse_ids(params.get_string_list("asset_ids"), "MergeAssets");
    Chunk& chunk = require_active_chunk(document, "MergeAssets");
    const bool clouds = type == "point_cloud";
    if (!clouds && *mode != cloud::MergeMode::Union) {
        throw ValueError("MergeAssets: models can only be merged with \"union\"");
    }

    progress.update("merge", 0.0);
    if (ids.empty()) {
        if (clouds) {
            for (const PointCloudAsset& slot : chunk.point_clouds()) {
                if (slot.enabled && slot.data && !slot.data->empty()) {
                    ids.push_back(slot.id);
                }
            }
        } else {
            for (const ModelAsset& slot : chunk.models()) {
                if (slot.enabled && slot.data && !slot.data->empty()) {
                    ids.push_back(slot.id);
                }
            }
        }
    }
    if (ids.size() < 2) {
        throw ValueError("MergeAssets: at least two assets are needed to merge");
    }

    const std::int32_t chunk_id = chunk.id();
    const std::int32_t new_id = chunk.next_id();
    std::unique_ptr<AbstractCommand> command;
    if (clouds) {
        // Source cameras stay valid only while the camera still exists in the chunk.
        cloud::CameraMap camera_map;
        for (const Camera& camera : chunk.cameras()) {
            camera_map.emplace(camera.id, camera.id);
        }
        std::vector<cloud::MergeInput> inputs;
        for (const std::int32_t id : ids) {
            const PointCloudAsset* slot = find_asset(chunk.point_clouds(), id);
            if (slot == nullptr || !slot->data) {
                throw ValueError("MergeAssets: no point cloud with id " + std::to_string(id));
            }
            // merge_clouds reads the vectors, so a store-backed cloud is materialised.
            inputs.push_back(cloud::MergeInput{&slot->data->full(), &camera_map});
        }
        PointCloud merged = cloud::merge_clouds(inputs, *mode, voxel_size);
        if (merged.points.empty()) {
            throw ValueError("MergeAssets: the merge result is empty");
        }
        command = make_add_asset_command(chunk_id, std::move(merged), params.get_string("label"));
    } else {
        std::vector<const Mesh*> meshes;
        for (const std::int32_t id : ids) {
            const ModelAsset* slot = find_asset(chunk.models(), id);
            if (slot == nullptr || !slot->data) {
                throw ValueError("MergeAssets: no model with id " + std::to_string(id));
            }
            meshes.push_back(slot->data.get());
        }
        ModelAsset merged;
        merged.data = std::make_shared<Mesh>(cloud::merge_meshes(meshes));
        if (merged.data->empty()) {
            throw ValueError("MergeAssets: the merge result is empty");
        }
        command = make_add_asset_command(chunk_id, std::move(merged), params.get_string("label"));
    }
    command->apply(document);
    record_result(document, chunk_id, "MergeAssets", {new_id}, ids);
    progress.update("merge", 1.0);
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "MergeAssets: merged " << ids.size() << " " << type
                            << " assets into asset " << new_id;
    }
}

// --- SplitPointCloud ---------------------------------------------------------

void SplitPointCloudTask::declare_params(Params& params) const {
    ParamSpec by{"by", ParamType::String, std::string{"blocks"},
                 "\"blocks\": a blocks_x by blocks_y grid over the cloud's xy extent. "
                 "\"region\": an inside and an outside cloud for the chunk region."};
    by.choices = {"blocks", "region"};
    params.declare(by);
    ParamSpec bx{"blocks_x", ParamType::Int, std::int64_t{2}, "Blocks along x (by=\"blocks\")."};
    bx.minimum = std::int64_t{1};
    bx.maximum = std::int64_t{1000};
    params.declare(bx);
    ParamSpec by_count{"blocks_y", ParamType::Int, std::int64_t{2},
                       "Blocks along y (by=\"blocks\")."};
    by_count.minimum = std::int64_t{1};
    by_count.maximum = std::int64_t{1000};
    params.declare(by_count);
    params.declare({"asset_id", ParamType::Int, std::int64_t{-1},
                    "Id of the point cloud to split. -1 = the active point cloud."});
}

std::vector<Stage> SplitPointCloudTask::stages() const {
    return {Stage{"split", 0}};
}

void SplitPointCloudTask::apply(Document& document, Params& params, const Progress& progress) {
    const std::string by = params.get_string("by");
    const std::int64_t blocks_x = params.get_int("blocks_x");
    const std::int64_t blocks_y = params.get_int("blocks_y");
    if (by != "blocks" && by != "region") {
        throw ValueError("SplitPointCloud: by must be \"blocks\" or \"region\"");
    }
    if (by == "blocks" && (blocks_x < 1 || blocks_y < 1 || blocks_x > 1000 || blocks_y > 1000)) {
        throw ValueError("SplitPointCloud: blocks_x and blocks_y must be between 1 and 1000");
    }
    Chunk& chunk = require_active_chunk(document, "SplitPointCloud");
    std::int64_t asset_id = params.get_int("asset_id");
    if (asset_id < 0) {
        asset_id = chunk.active_point_cloud_id();
    }
    const PointCloudAsset* slot =
        asset_id < 0 ? nullptr : find_asset(chunk.point_clouds(), static_cast<std::int32_t>(asset_id));
    if (slot == nullptr || !slot->data || slot->data->empty()) {
        throw ValueError("SplitPointCloud: there is no point cloud to split");
    }

    progress.update("split", 0.0);
    std::vector<LabelledCloud> parts;
    if (by == "blocks") {
        std::vector<cloud::CloudBlock> blocks = cloud::split_blocks(
            slot->data->full(), static_cast<int>(blocks_x), static_cast<int>(blocks_y));
        for (cloud::CloudBlock& block : blocks) {
            parts.push_back(LabelledCloud{std::move(block.cloud),
                                          slot->label + " (block " + std::to_string(block.ix) +
                                              "," + std::to_string(block.iy) + ")"});
        }
    } else {
        cloud::RegionSplit split = cloud::split_by_region(slot->data->full(), chunk.region());
        if (!split.inside.points.empty()) {
            parts.push_back(LabelledCloud{std::move(split.inside), slot->label + " (inside)"});
        }
        if (!split.outside.points.empty()) {
            parts.push_back(LabelledCloud{std::move(split.outside), slot->label + " (outside)"});
        }
    }
    const std::int32_t chunk_id = chunk.id();
    const std::int32_t first_id = chunk.next_id();
    const std::int32_t source = slot->id;
    const std::size_t count = parts.size();
    make_add_point_clouds_command(chunk_id, std::move(parts), "Split Point Cloud")
        ->apply(document);
    std::vector<std::int32_t> created;
    for (std::size_t i = 0; i < count; ++i) {
        created.push_back(first_id + static_cast<std::int32_t>(i));
    }
    record_result(document, chunk_id, "SplitPointCloud", created, {source});
    progress.update("split", 1.0);
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "SplitPointCloud: " << count << " new point clouds from asset "
                            << source;
    }
}

// --- DuplicateAsset ----------------------------------------------------------

void DuplicateAssetTask::declare_params(Params& params) const {
    ParamSpec type{"type", ParamType::String, std::string{"point_cloud"},
                   "Kind of asset to copy."};
    type.choices = {"point_cloud", "model", "depth_maps", "elevation", "orthomosaic",
                    "tiled_model"};
    params.declare(type);
    params.declare({"asset_id", ParamType::Int, std::int64_t{-1},
                    "Id of the asset to copy. -1 = the active asset of the type."});
    params.declare({"label", ParamType::String, std::string{},
                    "Label of the copy. Empty = the original's label plus \" copy\"."});
}

std::vector<Stage> DuplicateAssetTask::stages() const {
    return {Stage{"duplicate", 0}};
}

void DuplicateAssetTask::apply(Document& document, Params& params, const Progress& progress) {
    const std::optional<AssetKind> kind = parse_asset_kind(params.get_string("type"));
    if (!kind.has_value()) {
        throw ValueError("DuplicateAsset: unknown asset type '" + params.get_string("type") + "'");
    }
    Chunk& chunk = require_active_chunk(document, "DuplicateAsset");
    std::int64_t asset_id = params.get_int("asset_id");
    if (asset_id < 0) {
        asset_id = active_asset_id(chunk, *kind);
    }
    if (asset_id < 0) {
        throw ValueError("DuplicateAsset: the chunk has no " + params.get_string("type") +
                         " to duplicate");
    }
    progress.update("duplicate", 0.0);
    const std::int32_t chunk_id = chunk.id();
    const std::int32_t new_id = chunk.next_id();
    make_duplicate_asset_command(*kind, chunk_id, static_cast<std::int32_t>(asset_id),
                                 params.get_string("label"))
        ->apply(document);
    record_result(document, chunk_id, "DuplicateAsset", {new_id},
                  {static_cast<std::int32_t>(asset_id)});
    progress.update("duplicate", 1.0);
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "DuplicateAsset: asset " << asset_id << " copied to " << new_id;
    }
}

}  // namespace alphashape
