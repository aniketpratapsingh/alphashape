#pragma once

/// @file thin_tiepoints_task.hpp
/// @brief ThinTiePoints: keep the best tie points of each camera.
///
/// An explicit user action: nothing runs it implicitly. The whole edit is one
/// undoable command (see sfm/tiepoint_ops.hpp for the rules).

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class ThinTiePointsTask : public AbstractTask {
public:
    std::string name() const override { return "ThinTiePoints"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
