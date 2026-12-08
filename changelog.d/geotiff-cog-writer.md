Added

- **GeoTIFF writer: Cloud-Optimized layout, overviews, BigTIFF, compression.**
  `ExportDem` and `ExportOrthomosaic` gain opt-in `compression` (none, deflate,
  lzw, jpeg for 8-bit grey/RGB), `jpeg_quality`, `cog`, `overview_levels`
  (internal 2x2-mean overviews, `-1` = until one tile) and `bigtiff`;
  `ExportDem` also takes `vertical_epsg` (VerticalCSTypeGeoKey). Defaults are
  unchanged and write the same bytes as before, checked by a test against the
  previous writer.
