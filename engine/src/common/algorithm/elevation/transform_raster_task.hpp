#pragma once

// TransformRaster: reproject / resample / cut a DEM or orthomosaic into a new
// asset (and optionally a GeoTIFF). The raster algorithm is in
// transform_raster.hpp; this adapter resolves the asset, the target CRS and the
// cut polygon from the task parameters.

#include <string>

#include "common/tasks/task.hpp"

namespace alphashape {

/// Appends a NEW elevation or orthomosaic asset (the source is never modified)
/// and makes it active. `raster_type` picks the container; `asset_id` -1 is the
/// active one.
class TransformRasterTask : public AbstractTask {
public:
    std::string name() const override { return "TransformRaster"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
