#pragma once

// ExportRaster / ImportRaster: the unified raster tasks.
//
// ExportRaster writes the active (or a named) elevation or orthomosaic in any
// format the engine supports, with the CRS / region / boundary / block / tile
// options of the shared export layer (raster/export_raster.hpp). ImportRaster
// reads a GeoTIFF or COG back into a new asset on the chunk.
//
// These are new tasks: ExportDem and ExportOrthomosaic keep their own schemas
// and outputs unchanged.

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class ExportRasterTask : public AbstractTask {
public:
    std::string name() const override { return "ExportRaster"; }
    bool read_only() const override { return true; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class ImportRasterTask : public AbstractTask {
public:
    std::string name() const override { return "ImportRaster"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
