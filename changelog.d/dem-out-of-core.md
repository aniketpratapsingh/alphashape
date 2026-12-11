Added

- **BuildDem: out-of-core build.** A new `out_of_core` parameter (`auto`, `off`
  or `on`, default `auto`) builds a DEM larger than the memory budget by writing
  tiles to a scratch store instead of whole-grid buffers: aggregation, TGV
  smoothing and hole filling run tile by tile, and the result is saved and
  loaded through the streaming GeoTIFF path. The store-backed path reproduces
  the in-memory product -- the same valid/nodata coverage, support mask,
  confidence normalisation, `cell_spread_max` and `refine_edges` -- and differs
  only in the tiled TGV seams and a coarse pass for holes wider than a tile.
  `auto` selects it only when the estimated working set exceeds 25% of the
  budget (and steps aside for `refine_edges`, which needs the whole grid), so a
  DEM that fits in memory keeps its byte-identical output. `out_of_core_tile`
  sets the tile edge.
