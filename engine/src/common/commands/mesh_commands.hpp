#pragma once

/// @file mesh_commands.hpp
/// @brief Undoable edits of the active model driven by a selection or a matrix.
///
/// Each factory edits a copy of the chunk's active model straight away (so a bad
/// argument throws ValueError before anything is queued) and returns a command that
/// installs the result; the previous mesh is kept for undo. Nothing changes until
/// the command is applied. Cropping or removing so that no face is left is an
/// error: a chunk keeps a non-empty model or none at all (delete it instead).

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "common/commands/command.hpp"
#include "model/mesh/selection_ops.hpp"

namespace alphashape {

class Chunk;

/// Keep only the selected faces (see selected_faces for the selection forms).
std::unique_ptr<AbstractCommand> make_crop_model_selection_command(
    const Chunk& chunk, const std::vector<std::uint8_t>& selected, SelectionType type,
    SelectionMode mode);

/// Remove the selected faces and whatever vertices they alone used.
std::unique_ptr<AbstractCommand> make_remove_model_selection_command(
    const Chunk& chunk, const std::vector<std::uint8_t>& selected, SelectionType type,
    SelectionMode mode);

/// Apply a 4x4 affine matrix to the model's vertices.
std::unique_ptr<AbstractCommand> make_transform_model_vertices_command(
    const Chunk& chunk, const Eigen::Matrix4d& matrix);

/// The matrix named by a `transform` choice: "chunk" is the chunk transform
/// (model frame to the chunk's world frame) and "chunk_inverse" its inverse
/// (world back to the model frame). Throws ValueError for any other name or a
/// singular chunk transform.
Eigen::Matrix4d named_model_transform(const Chunk& chunk, const std::string& name);

}  // namespace alphashape
