Added

- **Multiband orthomosaic and 16-bit raster export.** `BuildOrthomosaic` gains
  `multiband` (default off). When the source cameras are multiband TIFFs it
  rectifies every band with the same geometry, seam labels and blend weights as
  the 8-bit display mosaic and stores the result as 16-bit bands on the
  orthomosaic (`Orthomosaic.band_count` in Python). `ExportRaster` gains `bands`
  (`display` keeps the current output, `all` writes a multi-band 16-bit
  GeoTIFF) and `split_bands` (one `<stem>_b1.tif` per band). The `index`,
  `pseudocolour` and `falsecolour` transforms read the 16-bit bands when
  present. Ordinary RGB/grey projects are unchanged: no bands are stored and
  the default export is byte-identical.
