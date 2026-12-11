#pragma once

// PansharpenOrthomosaic: fuse a multiband multispectral GeoTIFF with a
// panchromatic band and write the fused stack as a GeoTIFF. The pan band is
// either a second GeoTIFF or the chunk's active orthomosaic reduced to grey.
// The algorithm lives in ortho/pansharpen.hpp; this adapter resolves the
// inputs, the output grid and the file options.

#include <string>

#include "common/tasks/task.hpp"

namespace alphashape {

class PansharpenOrthomosaicTask : public AbstractTask {
public:
    std::string name() const override { return "PansharpenOrthomosaic"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
