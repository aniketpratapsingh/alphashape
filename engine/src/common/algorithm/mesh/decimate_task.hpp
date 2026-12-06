#pragma once

/// @file decimate_task.hpp
/// @brief DecimateModel: quadric edge-collapse simplification of the active model.
///
/// Params: `face_count` ("low", "medium", "high" or "custom"; default "medium"),
/// `face_count_custom` (target face count for "custom", default 200000) and
/// `preserve_boundary` (default true: open-mesh boundary edges never collapse).
/// The presets are fractions of the model's current face count: low 1/8,
/// medium 1/3, high the full count (no reduction). A target at or above the
/// current count leaves the mesh alone; the decimator never adds faces.
///
/// The edit is a single undoable command (make_decimate_model_command).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/commands/command.hpp"
#include "common/tasks/task.hpp"

namespace alphashape {

class Chunk;

/// Face-count target for a `face_count` choice applied to a model that has
/// `current_faces` faces. Throws ValueError on an unknown choice or a custom
/// target below 1.
std::size_t decimate_target_faces(const std::string& face_count, std::int64_t custom,
                                  std::size_t current_faces);

/// Decimate a copy of the chunk's active model to the target for `face_count`
/// and wrap the result in a command that installs it. Throws ValueError when
/// the chunk has no model. Nothing is changed until the command is applied.
std::unique_ptr<AbstractCommand> make_decimate_model_command(const Chunk& chunk,
                                                             const std::string& face_count,
                                                             std::int64_t custom,
                                                             bool preserve_boundary);

class DecimateModelTask : public AbstractTask {
public:
    std::string name() const override { return "DecimateModel"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
