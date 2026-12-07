#pragma once

// ImportModel: read a mesh from an OBJ or PLY file into a model asset.
//
// Params:
//   path              file to read (required).
//   format            "obj", "ply", or "" to sniff (PLY magic bytes, then the
//                     file extension).
//   replace_asset     true: the active model asset takes the imported payload
//                     (its id stays); false, or when the chunk has no model: a new
//                     asset is added and made active.
//   transfer_texture  true: bring the imported texture image along. When the
//                     chunk's current model has a UV layout over the same faces
//                     (same face count), the image is re-baked onto THAT layout
//                     (see transfer.hpp); otherwise the imported UVs and image are
//                     kept. false: no texture image is imported.
//   transfer_uv       true: always keep the imported UV coordinates, never the
//                     chunk's layout. With transfer_texture false and transfer_uv
//                     false the imported UVs are dropped too.
//   align             "none" (coordinates are chunk-local) or "chunk_transform"
//                     (coordinates are world coordinates; the inverse of the
//                     chunk transform maps them into the chunk).
//
// The edit is one undoable command (replace or add model asset); a new asset's id
// comes from the chunk's id allocator.

#include <memory>
#include <string>
#include <vector>

#include "common/commands/command.hpp"
#include "common/tasks/task.hpp"

namespace alphashape {

class ImportModelTask : public AbstractTask {
public:
    std::string name() const override { return "ImportModel"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
