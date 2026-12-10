Fixed

- **GeoTIFF header reader: 1-8 bands.** `read_geotiff_info` now reports the
  grid, band count and CRS of a 2-band (or any 1-8 band) raster instead of
  rejecting it, so a pansharpened or prescription output records the source
  frame. The pixel readers keep their existing 1/3/4 (8-bit) and 1-8 (16-bit)
  rules, so their behaviour is unchanged.
