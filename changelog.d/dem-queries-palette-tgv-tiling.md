Added

- **DEM queries, palettes and tiled TGV smoothing.** New read-only DEM queries (bilinear
  altitude, Horn slope and aspect, nearest valid cell, profile along a polyline, volume
  above/below a plane or another DEM inside a polygon, statistics), exposed in C++ and as
  `Chunk.elevation.slope_aspect / pick_point / profile / volume / statistics`. Named colour
  palettes (terrain, grey, viridis, spectral, elevation) and user LUT files with optional
  hillshade, via `Chunk.elevation.render_rgba` and new opt-in `ExportDem` parameters
  (`palette`, `palette_lut`, `palette_min`, `palette_max`, `palette_reverse`, `hillshade`).
  New opt-in `BuildDem` parameters `tgv_tiled`, `tgv_tile`, `tgv_overlap` solve the TGV
  smoothing in overlapping tiles, bounding solver memory on very large DEMs. Observed cells
  start from their own data (so each tile reaches the untiled minimum) and unobserved cells
  from a coarse solve of the whole grid; the tiles are blended with a linear ramp across the
  overlap (64 cells on a 512-cell tile by default), which leaves no visible seam.
  All defaults are unchanged: with none of these set, DEM and export outputs are identical,
  and a grid that fits one tile gives the untiled bytes.
