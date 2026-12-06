#pragma once

/// @file filter_tiepoints_task.hpp
/// @brief FilterTiePoints: keep only the tie points that match the given cameras and counts.
///
/// An explicit user action: nothing runs it implicitly. The whole edit is one
/// undoable command (see sfm/tiepoint_ops.hpp for the rules).

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class FilterTiePointsTask : public AbstractTask {
public:
    std::string name() const override { return "FilterTiePoints"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
