#pragma once

// GeneratePrescriptionMap: evaluate a vegetation index over a multiband
// GeoTIFF, split it into management zones, write the zone raster as a GeoTIFF
// and add the zone outlines to the chunk's "prescription" shape layer. The
// zoning algorithm lives in raster/prescription.hpp.

#include <string>

#include "common/tasks/task.hpp"

namespace alphashape {

class GeneratePrescriptionMapTask : public AbstractTask {
public:
    std::string name() const override { return "GeneratePrescriptionMap"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
