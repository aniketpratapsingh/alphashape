#pragma once

// Asset commands built on the generic add factories of model_commands.hpp:
// duplicating any asset container, adding several point clouds in one undoable
// step (a split), and the kind <-> name mapping tasks use for their `type` and
// `asset_id` parameters.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/commands/command.hpp"
#include "common/commands/model_commands.hpp"

namespace alphashape {

/// "point_cloud", "model", "depth_maps", "elevation", "orthomosaic", "tiled_model"
/// (case-insensitive) to an AssetKind. Panorama is a single optional slot with no
/// id, so it has no name here. nullopt for an unknown name.
std::optional<AssetKind> parse_asset_kind(const std::string& name);

/// The id of the active asset of `kind` in `chunk`, or -1 when there is none.
std::int32_t active_asset_id(const Chunk& chunk, AssetKind kind);

/// Add a copy of asset `asset_id` of `kind` and make it active. The copy owns its own
/// payload (mutating one never changes the other) and carries the original's group,
/// enabled flag and metadata. `label` empty selects "<original label> copy". The copy
/// is created with the next free id of the chunk. Undo removes it and restores the id
/// counter and the previous active asset. Throws ValueError (at apply) for an unknown
/// chunk or asset id, and for kind Panorama.
std::unique_ptr<AbstractCommand> make_duplicate_asset_command(AssetKind kind,
                                                              std::int32_t chunk_id,
                                                              std::int32_t asset_id,
                                                              std::string label = {});

/// A point cloud to add together with others, and the label it gets.
struct LabelledCloud {
    PointCloud cloud;
    std::string label;
};

/// Add every cloud as a new point-cloud asset, in order, as one undoable step. The last
/// one becomes active. Throws ValueError when `clouds` is empty.
std::unique_ptr<AbstractCommand> make_add_point_clouds_command(
    std::int32_t chunk_id, std::vector<LabelledCloud> clouds, std::string name);

}  // namespace alphashape
