Fixed

- **Cloud-Optimized GeoTIFF export: memory no longer grows with the raster's
  height.** The last pass of the streaming writer memory-mapped its scratch
  file, so the resident set grew by about a fifth of the raw raster while the
  tiles were copied into the output. It now reads the scratch file with plain
  reads; the output bytes are unchanged.
