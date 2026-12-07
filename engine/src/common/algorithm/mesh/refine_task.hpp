#pragma once

/// @file refine_task.hpp
/// @brief RefineModel: photoconsistent refinement of the active model.
///
/// Params: `quality` ("low" | "medium" | "high" -> 2 / 4 / 8 iterations,
/// default "medium"), `lambda` (0..1, default 0.5; weight of the neighbour-mean
/// smoothing of the per-vertex shifts), `neighbourhood` (views compared per
/// vertex, default 8) and `min_visibility` (views a vertex needs before it is
/// moved, default 2). Vertices move along their normals; the connectivity, uv
/// layout and texture pages are untouched (re-run BuildTexture after refining
/// a textured model to bake onto the corrected surface).
///
/// The edit is a single undoable command (make_set_model_mesh_command), applied
/// only when the run completes: a cancelled run leaves the chunk unchanged.
/// Every enabled camera of the chunk is used; the photographs are decoded one
/// at a time and kept as reduced luminance planes (see refine_view.hpp).

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class RefineModelTask : public AbstractTask {
public:
    std::string name() const override { return "RefineModel"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
