# Known limitations

## Out-of-core DEM build (`BuildDem` `out_of_core`)

`BuildDem` can build a DEM larger than the memory budget by writing tiles to a
scratch store instead of whole-grid buffers (`out_of_core = "on"`, or `"auto"`
when the estimated working set exceeds 25% of the budget). The store-backed path
reproduces the in-memory product -- the same valid/nodata coverage, the same
support mask, the same confidence normalisation, `cell_spread_max` and
`refine_edges` -- and differs only where a whole-grid operator is approximated
by a tiled one:

- **TGV smoothing runs per tile.** Each tile is solved with the existing tiled
  TGV kernel and its overlap halo, so the surface matches the in-memory solve to
  within the tiled solver's own tolerance (about 1e-3 of the height range on the
  cells both paths mark valid). Seams are blended with the solver's linear ramp.
- **Hole filling runs per tile with a halo, then a coarse pass for large holes.**
  A hole near a tile border sees the data across it through a one-tile halo. A
  hole wider than a tile has no valid cell inside any one tile's halo, so it is
  filled on a downsampled copy of the whole grid (a 2x box downsample per level,
  nodata-aware) and the result is upsampled back into the still-nodata cells.
  That coarse fill is a close approximation of the in-memory whole-grid fill, not
  identical: a very large gap is filled from the coarse grid's nearest data
  rather than the fine grid's, so its surface can differ by up to about 1% of the
  height range.
- **`refine_edges` needs the whole grid.** The step-edge pass region-grows
  aligned gradient evidence and fits one line per segment across the whole grid,
  so it cannot run per tile without breaking segments at tile borders. Under
  `out_of_core = "auto"` the store path therefore steps aside and the in-memory
  path runs (logged), which applies the refinement exactly as before. An explicit
  `out_of_core = "on"` still runs the store path and applies the refinement by
  materialising the grid for that one pass, then dropping the buffer.

A DEM that fits in memory is unaffected: `out_of_core = "auto"` keeps the
in-memory path, whose output is byte-identical to before.

## Store-backed DEM consumers

A store-backed DEM keeps its heights on disk. Consumers that need the whole grid
materialise it on demand (`Elevation::full_raster()` / `materialise()`), which
logs a warning with the size and defeats the out-of-core saving for that call.
The windowed accessor `Elevation::read_window()` avoids this where a window
suffices. A DEM edit materialises the DEM into memory first
(`Elevation::ensure_in_memory()`), so an edit on a store-backed DEM loads the
whole grid.
