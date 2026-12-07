#pragma once

// Undoable edits of a chunk's model groups. A model group is a labelled set of
// model assets: `Chunk::model_groups()` holds the members and each member's
// `ModelAsset::group_id` points back. A model belongs to at most one group.
//
// Every factory follows the contract of model_commands.hpp: the command
// validates in apply() and throws ValueError, a failing apply leaves the
// document untouched, and apply/revert/apply reproduces the first apply.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/commands/command.hpp"

namespace alphashape {

/// Add an empty model group. An empty `label` becomes "Model Group". The group
/// id comes from the chunk's id counter, which undo restores.
std::unique_ptr<AbstractCommand> make_add_model_group_command(std::int32_t chunk_id,
                                                              std::string label);

/// Remove a group. Its members stay in the chunk but become ungrouped.
std::unique_ptr<AbstractCommand> make_remove_model_group_command(std::int32_t chunk_id,
                                                                 std::int32_t group_id);

/// Move models into `group_id` (-1 = ungroup). Each model leaves its previous
/// group first. Member lists stay ascending and unique.
std::unique_ptr<AbstractCommand> make_move_models_to_group_command(
    std::int32_t chunk_id, std::vector<std::int32_t> model_ids, std::int32_t group_id);

}  // namespace alphashape
