#pragma once

/// @file filter_task.hpp
/// @brief FilterPointCloud: thin the active point cloud to a minimum point spacing.
///
/// Params: `point_spacing` (float, required, > 0; the cell edge in chunk units),
/// `source` (class names whose points are thinned; empty = every point) and
/// `target` (class names that win a cell when present; empty = no preference).
/// Points outside `source` are kept untouched. See sampling.hpp for the rule that
/// picks the survivor of a cell (closest to the cell centre) and merges confidence.
///
/// An explicit user action: nothing runs it implicitly. The edit is one undoable
/// command (make_filter_point_cloud_command).

#include <memory>
#include <string>
#include <vector>

#include "common/commands/command.hpp"
#include "common/tasks/task.hpp"

namespace alphashape {

class Chunk;

/// Thin a copy of the chunk's active point cloud and wrap the result in a command
/// that installs it. `source` / `target` hold class names or indices. Throws
/// ValueError for no cloud, a non-positive spacing, an unknown class, or class
/// filters on a cloud without classes. Nothing is changed until the command runs.
std::unique_ptr<AbstractCommand> make_filter_point_cloud_command(
    const Chunk& chunk, double point_spacing, const std::vector<std::string>& source,
    const std::vector<std::string>& target);

class FilterPointCloudTask : public AbstractTask {
public:
    std::string name() const override { return "FilterPointCloud"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
