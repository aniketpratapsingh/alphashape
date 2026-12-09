#pragma once

// BuildSeamlines: the orthomosaic's seam field as editable vector shapes.
//
// An orthomosaic stores which camera supplies every cell. This task turns that
// label field into polylines in the chunk's shape layer "seamlines" (one per
// boundary between two cameras' regions, attributes `left_camera` and
// `right_camera`, simplified to half a cell), and it closes the loop in the
// other direction: shapes drawn into the same layer are hard constraints.
//
//   * A polygon with attribute `camera` assigns every cell inside it to that
//     camera. A polyline with `left_camera` / `right_camera` pins a seam along
//     itself (vertex order defines left and right on a north-up map).
//   * When such shapes exist and the active orthomosaic does not already obey
//     them, the task rebuilds the orthomosaic with the constraints applied. Only
//     the processing blocks near an edit are re-rectified and re-blended; every
//     other block is copied from the orthomosaic being edited, and the seams
//     outside the edited neighbourhood are frozen, so the edit is local.
//   * `refine_seamlines` = "content" re-solves the seams with the colour-agreement
//     objective (full rebuild); "roof_edges" additionally pulls seams onto DEM
//     discontinuities (building walls and roof borders).
//
// A rebuild appends a new orthomosaic asset and makes it active, exactly like
// BuildOrthomosaic; the seamline shapes then describe that new asset. With
// nothing to apply the task only exports the active orthomosaic's seams.
// Generated polylines carry the attribute generated=BuildSeamlines and are
// replaced on every run; shapes without it are never touched.

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class BuildSeamlinesTask : public AbstractTask {
public:
    std::string name() const override { return "BuildSeamlines"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
