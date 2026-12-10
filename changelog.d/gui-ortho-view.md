Added

- **Ortho tab: tiled orthomosaic view, seamline editor and DEM edit tools.** A new central
  "Ortho" tab shows the active chunk's orthomosaic as a tiled, level-of-detail 2-D view: tiles
  are decoded on a worker pool and a placeholder is drawn until one arrives, so panning and
  zooming never block, and the DEM (when present) shows as a grey ramp beneath the ortho's
  transparent cells. The seamline editor draws the `seamlines` shape layer over the view and
  moves a vertex as one undoable command (undo restores the exact vertex); "Update orthomosaic"
  runs the existing `UpdateOrthomosaic` task. The DEM tools draw a polygon and run the existing
  `DemFill` (constant / plane / interpolated), `DemErase` and `DemClipToPolygon` edits, each an
  undoable command that restores the previous raster. The tab is opened from View > Orthomosaic
  View; the default startup layout and every existing output are unchanged.
- **Ortho tab: the view loads the raster only while its tab is shown and frees it when hidden.**
  A job that ends with the Ortho tab in the background no longer duplicates a multi-gigabyte
  orthomosaic; the next time the tab is shown it reloads from the active chunk.
