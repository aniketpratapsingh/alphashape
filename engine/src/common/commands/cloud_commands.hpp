#pragma once

// Point-cloud attribute commands: undoable edits of one per-point byte attribute of the
// active point cloud (the selection flags or the classes). Each keeps the previous
// vector for revert, so apply -> revert -> apply is exact. Cropping and removing points
// replace the whole cloud and use make_set_point_cloud_command (model_commands.hpp).

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/commands/command.hpp"

namespace alphashape {

/// Replace the active point cloud's selection flags (the interactive and task selection
/// edit). `selected` is empty (nothing selected) or one flag per point. Throws
/// ValueError from apply() for an unknown chunk, a chunk with no point cloud, or a flag
/// vector of the wrong length.
std::unique_ptr<AbstractCommand> make_set_point_selection_command(
    std::int32_t chunk_id, std::vector<std::uint8_t> selected,
    std::string label = "Select Points");

/// Replace the active point cloud's class values. `classes` is empty (removes the
/// classes) or one class index (0..17) per point.
std::unique_ptr<AbstractCommand> make_set_point_classes_command(
    std::int32_t chunk_id, std::vector<std::uint8_t> classes,
    std::string label = "Assign Class");

}  // namespace alphashape
