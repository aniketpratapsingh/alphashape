#pragma once

/// @file clean_tiepoints_task.hpp
/// @brief CleanTiePoints: remove tie points that fail the quality rules.
///
/// An explicit user action: nothing runs it implicitly. The whole edit is one
/// undoable command (see sfm/tiepoint_ops.hpp for the rules).

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class CleanTiePointsTask : public AbstractTask {
public:
    std::string name() const override { return "CleanTiePoints"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
