#pragma once

/// @file merge_task.hpp
/// @brief MergeAssets, SplitPointCloud and DuplicateAsset: explicit asset actions.
///
/// Each creates NEW assets in the active chunk (the originals are never modified or
/// removed) and makes the last one active. Each is one undoable command underneath.
/// The ids of what was created are recorded in the chunk meta under
/// "<Task>/result/..." keys, because asset ids are allocated from the chunk's own
/// counter and are not predictable by the caller.
///
/// MergeAssets  `type` "point_cloud" | "model"; `asset_ids` (decimal ids; empty = every
///              enabled, non-empty asset of the type); `merge` "union" | "intersect" |
///              "difference" (clouds only; see merge.hpp); `voxel_size`; `label`.
/// SplitPointCloud  `by` "blocks" | "region"; `blocks_x`, `blocks_y`; `asset_id` (-1 =
///              active). One new cloud per non-empty block, or an inside and an outside
///              cloud for the chunk region.
/// DuplicateAsset  `type` (any asset kind with ids); `asset_id` (-1 = active); `label`.

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class MergeAssetsTask : public AbstractTask {
public:
    std::string name() const override { return "MergeAssets"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class SplitPointCloudTask : public AbstractTask {
public:
    std::string name() const override { return "SplitPointCloud"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class DuplicateAssetTask : public AbstractTask {
public:
    std::string name() const override { return "DuplicateAsset"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
