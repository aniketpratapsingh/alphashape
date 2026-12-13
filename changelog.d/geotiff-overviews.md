Added

- **GeoTIFF export: strip layout, streamed overviews, PackBits, own LZW codec.**
  `ExportDem`, `ExportOrthomosaic` and `ExportRaster` take a new `strip_height`
  (default 0, which keeps the tiled layout) and `compression` accepts `packbits`
  next to `none`, `deflate`, `lzw` and `jpeg`. A positive `strip_height`
  writes a stripped GeoTIFF; combined with `overview_levels` the base image is
  written strip by strip and every overview level (a nodata-aware 2x2 mean of the
  level above, written as a reduced-resolution subfile after the base image) is
  built from the rows of the previous one, so memory does not grow with the
  raster: a 20000 x 20000 float write with overviews stays within a few
  megabytes of working strips. A store-backed orthomosaic exported with
  `overview_levels` now streams from the store instead of being materialised.
  With `overview_levels` of -1 the strip layout stops halving before the smaller
  level drops below 256 pixels (a 5000 x 5000 raster gets four overviews). LZW
  strips are produced by a TIFF 6.0 LZW encoder written for this project. Every
  default is unchanged: with no new option set, the bytes written are identical
  to before.
