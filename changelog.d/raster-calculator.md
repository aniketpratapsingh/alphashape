Added

- **Raster calculator, vegetation indices and multiband TIFF ingest.** A small
  expression language (`B1`..`B8`, `+ - * / ^`, `min max abs sqrt log exp clamp
  ndvi`) evaluated per cell over float planes, with parse errors that name the
  character position. Built-in indices NDVI, GNDVI, NDRE, EVI and SAVI (the EVI
  and SAVI constants are inputs). A multiband TIFF reader for 1-8 chunky bands
  at 8/16/32-bit, and opt-in raster transforms (`index`, `pseudocolour`,
  `falsecolour`) over it. A linear grey-panel DN -> reflectance map with an
  optional sun-sensor ratio. New `AddPhotos` parameter `primary_channel`
  (default 0) selects which band of a multiband TIFF feeds the 8-bit pipeline.
  Exposed in Python as `raster_calculator`, `raster_index`, `raster_indices`,
  `raster_index_expression`, `raster_index_bands` and `panel_calibration`. All
  defaults are unchanged: existing ortho/DEM outputs and the 8-bit photo path
  are byte-identical.
