#pragma once

// UpdateOrthomosaic and ResetOrthomosaic: regenerate an existing orthomosaic
// without rebuilding it from scratch.
//
// Both reuse BuildOrthomosaic's block-wise local re-blend (the machinery behind
// seam editing): the orthomosaic is processed in square blocks of output cells,
// a block that nothing touched is copied from the orthomosaic being updated, and
// only the blocks that did change are rectified, seamed and blended again. Like
// BuildOrthomosaic, both append a NEW orthomosaic asset and make it active; the
// asset they started from is left exactly as it was, so removing the new asset
// (an undoable add-asset command in the GUI) restores the previous state.
//
//   * UpdateOrthomosaic -- re-blend after edits. A block is regenerated when a
//     hand-drawn seam constraint of the chosen shape layer reaches it, when its
//     labels name a camera that is no longer enabled, or when a camera named in
//     `changed_cameras` (re-aligned, newly enabled) can see it.
//   * ResetOrthomosaic -- discard the edits. The hand-drawn seam constraints are
//     deleted and the seams around them are solved again automatically (only
//     those blocks are regenerated). With `full` the whole orthomosaic is
//     rebuilt from scratch and the seam labels of the base are dropped.
//
// The grid, surface and projection of the base are kept; the blending, colour
// and hole-fill settings are BuildOrthomosaic's own and should match the run
// that made the base.

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class UpdateOrthomosaicTask : public AbstractTask {
public:
    std::string name() const override { return "UpdateOrthomosaic"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class ResetOrthomosaicTask : public AbstractTask {
public:
    std::string name() const override { return "ResetOrthomosaic"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
