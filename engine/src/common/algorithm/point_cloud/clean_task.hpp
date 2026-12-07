#pragma once

/// @file clean_task.hpp
/// @brief CleanPointCloud, CompactPointCloud and RestorePoints.
///
/// CleanPointCloud removes weak points from the active cloud: those whose
/// confidence is below `min_confidence` (or above `max_confidence` when that is
/// below 1; 1 means no upper bound), and those in connected components of fewer
/// than `min_component_points` points (neighbours within `component_radius`, 0 =
/// twice the estimated point spacing). With `select_only` the weak points are only
/// marked in the `selected` attribute and nothing is removed. Every default
/// removes nothing.
///
/// CompactPointCloud removes the points whose `selected` flag is set and keeps them
/// in an in-memory record on the chunk; RestorePoints puts them back at their
/// original positions, bit for bit, while the compacted cloud is still the active
/// one. Without a record it does nothing; if the cloud changed since, it throws.
///
/// All three are explicit actions; each edit is one undoable command
/// (make_set_point_cloud_command).

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class CleanPointCloudTask : public AbstractTask {
public:
    std::string name() const override { return "CleanPointCloud"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class CompactPointCloudTask : public AbstractTask {
public:
    std::string name() const override { return "CompactPointCloud"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class RestorePointsTask : public AbstractTask {
public:
    std::string name() const override { return "RestorePoints"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
