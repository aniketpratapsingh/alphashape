Added

- **Python raster tools.** `Orthomosaic.coverage_area` (and `coverageArea`)
  reports the area of the cells a camera observed; `Orthomosaic.camera(x, y)`
  returns the camera whose seam patch covers a ground point; and
  `Orthomosaic.render_preview(max_side=512)` (and `renderPreview`) returns a
  box-averaged RGBA preview as `(width, height, bytes)` with the long side
  capped at 512, without a NumPy dependency. `Elevation` gains the read-only
  `edited` / `edited_cells` edit-mask views and `palette` / `palettes`.
- **Python task shortcuts.** Every DEM, ortho and raster task now has a
  `Chunk` shortcut with a snake_case name and a camelCase twin: `demFill` /
  `dem_fill`, `demErase` / `dem_erase`, `demClipToPolygon` /
  `dem_clip_to_polygon`, `demUpdate` / `dem_update`, `demMerge` / `dem_merge`,
  `exportRaster` / `export_raster`, `importRaster` / `import_raster`, plus the
  snake_case twins of `buildDem`, `exportDem`, `transformRaster`,
  `buildOrthomosaic` and `exportOrthomosaic`. `Chunk.addShape` /
  `add_shape` and `setShapeVertices` / `set_shape_vertices` add and nudge
  vector features (seam constraints) as undoable edits.
