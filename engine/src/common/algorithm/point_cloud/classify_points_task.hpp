#pragma once

/// @file classify_points_task.hpp
/// @brief ClassifyPoints: assign point classes with the gradient-boosted model.
///
/// Params: `source` (string, default "Unclassified") names the class whose points are
/// reclassified ("Unclassified" also matches never-classified "Created" points and a
/// cloud without classes; "Any" or an empty string selects every point); `target`
/// (string list, default empty = every class except Created) restricts which classes
/// may be assigned; `confidence` (float in [0, 1], default 0) is the least probability
/// the winning target class needs, else the point keeps its class; `path_to_model`
/// (string, empty = the model in the settings directory, see default_model_path()).
///
/// An explicit action: BuildPointCloud's output is unchanged. The edit is one undoable
/// command. A missing model file is an error naming DownloadModels.

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class ClassifyPointsTask : public AbstractTask {
public:
    std::string name() const override { return "ClassifyPoints"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
