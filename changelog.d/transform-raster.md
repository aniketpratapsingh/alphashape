Added

- **TransformRaster task.** Reprojects, resamples and cuts a DEM or orthomosaic into
  a new asset (and optionally a GeoTIFF): target CRS, per-axis cell size, an output
  window, nearest / bilinear / Catmull-Rom cubic kernels (nodata-aware for DEMs,
  premultiplied-alpha for RGBA orthomosaics) and a polygon cut. New task only: no
  existing task's output changes (the shared reprojector gains an opt-in cubic
  kernel and opt-in 8-bit blending that default to the old behaviour).
