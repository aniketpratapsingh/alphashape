#pragma once

// ExportOrthophotos: one orthorectified image per camera.
//
// Each enabled camera is rectified on its own over the output grid (the active
// orthomosaic's grid when there is one, otherwise the surface raster's), with the
// same visibility test the mosaic uses, and written as `<stem>_<camera label>.tif`
// (or `.png` with image_format = "png"). The image holds the camera's footprint
// only, RGBA with alpha 255 where the camera sees the surface and 0 elsewhere,
// georeferenced by the GeoTIFF tags or, for a PNG, by the world file next to it.
//
// The surface the rays meet is the DEM (surface_data = "elevation"), or a DSM
// rasterised from the mesh ("model") or the dense cloud ("point_cloud").
// `visibility = "mesh"` additionally hides a surface point behind any mesh
// triangle, so a wall or overhang a height field cannot represent still occludes.
// Read-only with respect to the chunk.

#include <string>

#include "common/tasks/task.hpp"

namespace alphashape {

class ExportOrthophotosTask : public AbstractTask {
public:
    std::string name() const override { return "ExportOrthophotos"; }
    bool read_only() const override { return true; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
