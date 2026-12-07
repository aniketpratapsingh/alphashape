#pragma once

/// @file colorize_task.hpp
/// @brief ColorizeModel: give the active model one colour per vertex from the
/// photographs, the dense point cloud or the orthomosaic.
///
/// Params: `source_data` ("images" (default), "point_cloud" or "orthomosaic"),
/// `cameras` (labels or numeric ids; empty = every enabled camera; images only),
/// `keep_colors` (default false: vertices the source cannot reach keep their
/// existing colour instead of turning neutral grey) and `apply_masks` (default
/// true: a vertex is not coloured from a pixel its camera's mask excludes; images
/// only, and only while the chunk's `masks/apply/texture` switch is on).
///
/// The edit is a single undoable command (make_colorize_model_command). Only the
/// vertex colours change.

#include <memory>
#include <string>
#include <vector>

#include "common/commands/command.hpp"
#include "common/tasks/task.hpp"

namespace alphashape {

class Chunk;
class Document;

struct ColorizeModelOptions {
    std::string source_data = "images";
    std::vector<std::string> cameras;
    bool keep_colors = false;
    bool apply_masks = true;
};

/// Colour a copy of the chunk's active model and wrap it in a command that
/// installs it; nothing changes until the command is applied. Throws ValueError
/// for an unknown source or camera, a chunk without a model, or a source that
/// has no data (no cloud colours, no orthomosaic, no enabled cameras).
std::unique_ptr<AbstractCommand> make_colorize_model_command(const Document& document,
                                                             const Chunk& chunk,
                                                             const ColorizeModelOptions& options);

class ColorizeModelTask : public AbstractTask {
public:
    std::string name() const override { return "ColorizeModel"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
