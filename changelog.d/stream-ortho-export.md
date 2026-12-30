Changed

- **ExportOrthomosaic: streamed from a store-backed orthomosaic.** A GeoTIFF
  export of an out-of-core orthomosaic no longer loads the whole grid for the
  Cloud-Optimized layout, `cog` or `overview_levels`: the tiles and each reduced
  level are written band by band (peak memory no longer grows with the raster;
  a 21296x19705 export that peaked at 2.4 GB now stays near the build's
  footprint). The file is byte-identical to the one an in-memory orthomosaic
  writes. Overviews with the default tiled layout are now the Cloud-Optimized
  tiled layout on both paths (a store-backed export used to write them as strips
  unless `strip_height` was set). Exports that reproject and the tile formats
  still materialise the grid once.
