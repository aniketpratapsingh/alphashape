#pragma once

/// @file smooth_task.hpp
/// @brief SmoothModel: implicit cotangent-weighted smoothing of the active model.
///
/// Params: `strength` (0..1, default 0.5; the implicit step size in units of the
/// squared mean edge length), `passes` (1..20, default 1) and `anisotropic`
/// (default true: edge weights fall off with the normal turn across the edge so
/// creases and corners survive; false diffuses everywhere). Only vertex
/// positions change; boundary vertices stay put. See smooth.hpp for the method.
///
/// The edit is a single undoable command (make_smooth_model_command); the task
/// applies it, and a caller that keeps the command can revert it.

#include <memory>
#include <string>
#include <vector>

#include "common/algorithm/mesh/smooth.hpp"
#include "common/commands/command.hpp"
#include "common/tasks/task.hpp"

namespace alphashape {

class Chunk;

/// Smooth a copy of the chunk's active model and wrap the result in a command
/// that installs it. Throws ValueError when the chunk has no model or the
/// options are out of range. Nothing is changed until the command is applied.
std::unique_ptr<AbstractCommand> make_smooth_model_command(const Chunk& chunk,
                                                           const SmoothOptions& options);

class SmoothModelTask : public AbstractTask {
public:
    std::string name() const override { return "SmoothModel"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
