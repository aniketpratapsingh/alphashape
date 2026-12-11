# Known limitations

## Out-of-core DEM build (`BuildDem` `out_of_core`)

`BuildDem` can build a DEM larger than the memory budget by writing tiles to a
scratch store instead of whole-grid buffers (`out_of_core = "on"`, or `"auto"`
when the estimated working set exceeds 25% of the budget). The store-backed path
is a close approximation of the in-memory one, not byte-identical:

- **TGV smoothing runs per tile.** Each tile is solved with the existing tiled
  TGV kernel and its overlap halo, so the surface matches the in-memory solve to
  within the tiled solver's own tolerance (about 1e-3 of the height range on the
  cells both paths mark valid). Seams are blended with the solver's linear ramp.
- **Hole filling runs per tile with a halo.** A hole near a tile border sees the
  data across it through a one-tile halo. A hole larger than a tile is filled
  from the halo's valid cells only, so a very large gap (wider than a tile) is
  filled from its rim rather than from the whole grid's nearest data. The
  in-memory path fills such a gap from the whole grid.
- **The support mask is not built.** The in-memory path records a per-cell
  support mask (measured or interpolated-inside vs extrapolated-beyond) from the
  whole grid's measured hull. The store-backed path leaves the mask empty, which
  reads as "every valid cell supported"; the orthomosaic then rectifies onto
  every filled cell. Build the DEM in memory (or with `out_of_core = "off"`) when
  the support mask matters.
- **The confidence normalisation is unit-weighted.** The in-memory TGV data term
  normalises each cell's confidence to median 1; the store-backed path uses unit
  weights for observed cells, which does not change the surface shape on a
  uniform-confidence DEM but differs on a confidence-varying one.
- **`refine_edges` and `cell_spread_max` are not applied.** The step-edge
  refinement and the wide-cell maximum rule run only on the in-memory path.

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
