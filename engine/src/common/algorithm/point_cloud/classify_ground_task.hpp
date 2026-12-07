#pragma once

/// @file classify_ground_task.hpp
/// @brief ClassifyGroundPoints: label the bare-earth points of the active point cloud.
///
/// Params: `max_angle` (degrees, 10), `max_distance` (chunk units, 1), `max_terrain_slope`
/// (degrees, 10), `cell_size` (50), `erosion_radius` (0 = off), `source_class` (the class
/// whose points are tested; "Any" tests every point, default "Unclassified"),
/// `return_number` (0 = all; clouds carry no return numbers yet, so any value tests every
/// point), `keep_existing` (false), and `algorithm` ("axelsson", the default, or "csf").
/// Points found to be ground get class Ground. With keep_existing the points already
/// classed Ground stay ground and shape the surface; without it they are tested again
/// and drop back to Unclassified when the filter does not confirm them.
///
/// An explicit action: no existing task's output changes. The edit is one undoable
/// command (make_set_point_classes_command). See ground_filter.hpp for the algorithms.

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class ClassifyGroundPointsTask : public AbstractTask {
public:
    std::string name() const override { return "ClassifyGroundPoints"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
