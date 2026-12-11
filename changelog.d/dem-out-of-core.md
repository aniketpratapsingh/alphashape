Added

- **BuildDem: out-of-core build.** A new `out_of_core` parameter (`auto`, `off`
  or `on`, default `auto`) builds a DEM larger than the memory budget by writing
  tiles to a scratch store instead of whole-grid buffers: aggregation, TGV
  smoothing and hole filling run tile by tile, and the result is saved and
  loaded through the streaming GeoTIFF path. `auto` selects it only when the
  estimated working set exceeds 25% of the budget, so a DEM that fits in memory
  keeps its byte-identical output. `out_of_core_tile` sets the tile edge.
