Fixed

- **Python DEM views: store-backed rasters.** On a DEM kept in an on-disk tiled
  store (`BuildDem` with `out_of_core="on"`, or a large DEM loaded from a
  project), `Elevation.data` and `Elevation.heights()` returned empty and
  `Elevation.height_at()` returned `None`. They now read through the store:
  `height_at()` samples a 2x2 window without materialising the DEM, and
  `data` / `heights()` read the full extent into the returned array (with the
  same warning as materialising).
