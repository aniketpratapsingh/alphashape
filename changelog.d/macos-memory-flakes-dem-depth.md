Fixed

- **macOS: DEM sample buffers and depth tiles return their memory when freed.** The
  system allocator keeps the pages of freed buffers between about 128 KB and 8 MB
  mapped, so the resident size measured around an out-of-core DEM build and a
  tiled depth-map run varied from run to run and sometimes passed its limit. The
  DEM sample spool, its per-tile buckets and the per-tile raster buffers, and the
  depth-map tile working buffers now come from page mappings that are unmapped
  when freed. Results are unchanged; Linux and Windows are unchanged.
