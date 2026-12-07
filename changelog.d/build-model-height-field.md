Added

- **BuildModel height fields and tie-point source.** `chunk.buildModel(surface_type="height_field", height_field_resolution=0, max_height_spread=0.5)` rasterises the source into a DEM grid with the BuildDem rasteriser and meshes the cell centres (two triangles per cell, holes skipped, a wide cell keeps its top height); `source_data="tie_points"` builds from the tracks (screened Poisson with plane-fit normals for `surface_type="arbitrary"`). Both are opt-in: BuildModel's defaults and outputs are unchanged.
