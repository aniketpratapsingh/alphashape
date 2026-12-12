# Known limitations

## Out-of-core DEM build (`BuildDem` `out_of_core`)

`BuildDem` can build a DEM larger than the memory budget by writing tiles to a
scratch store instead of whole-grid buffers (`out_of_core = "on"`, or `"auto"`
when the estimated working set exceeds 25% of the budget). The store-backed path
reproduces the in-memory product -- the same valid/nodata coverage, the same
support mask, the same confidence normalisation, `cell_spread_max` and
`refine_edges` -- and differs only where a whole-grid operator is approximated
by a tiled one:

- **TGV smoothing runs per window.** With `tgv_tiled` on, the store path follows
  the in-memory tiled solver window for window (the same partition, overlap
  ramps, warm start and blend), reading each window from the stores and blending
  into a scratch accumulation store, so the two agree within 1e-3 of the height
  range on at least 99.9% of the cells outside holes filled by the coarse pass
  (measured: 100%, worst 0); inside those holes the deviation is the coarse
  fill's, below. With `tgv_tiled` off, the in-memory path
  solves the whole grid at once while the store path solves windows of at most 256
  cells (plus overlap) seeded from a coarse whole-grid solve of at most 128k cells; the two agree within 1e-2 of the range
  on about 97% of cells, the remainder being the seam band.
- **Memory.** Per-cell confidence and the measured / repaired bits live in
  scratch stores, medians are streamed from them, and the measured hull is kept
  as per-row extremes. The remaining whole-grid buffers are one byte per cell:
  the fill region (interpolation `enabled`), the support mask the `Elevation`
  carries, and, for the explicit `refine_edges` pass only, a float copy of the
  grid.
- **Hole filling runs per tile with a halo, then a coarse pass for large holes.**
  A hole near a tile border sees the data across it through a halo of
  min(tile, 128) cells. A hole wider than the tile plus that halo has no valid
  cell inside any one window, so it is
  filled on a downsampled copy of the whole grid (a 2x box downsample per level,
  nodata-aware) and the result is upsampled back into the still-nodata cells.
  That coarse fill is a close approximation of the in-memory whole-grid fill, not
  identical: a very large gap is filled from the coarse grid's nearest data
  rather than the fine grid's, so its surface can differ by about 2% of the
  height range at worst (measured worst 2.0%, 99th percentile 1.4%).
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
