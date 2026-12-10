Added

- **DEM editing.** New tasks `DemFill` (constant, plane or interpolated patches inside polygons), `DemErase`, `DemClipToPolygon`, `DemUpdate` (re-rasterise the DEM's source into its grid, keeping edited patches unless `overwrite_patches`) and `DemMerge` (highest, lowest, average or prefer-new on the union grid). Each in-place edit is one undoable command that stores only the changed tiles, and edited cells are flagged in the project. Opt-in: BuildDem, ExportDem and projects that never edit a DEM are unchanged byte for byte.
