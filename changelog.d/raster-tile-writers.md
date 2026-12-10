Added

- **Tile, grid and contour exports.** `ExportOrthomosaic` and `ExportDem` take a new
  `format` parameter (default `geotiff`, unchanged bytes). Orthomosaics can be written
  as `gpkg` (GeoPackage 1.3 tiles), `mbtiles`, `tiles` (an XYZ or TMS directory with
  optional `scheme.json` / `tilemapresource.xml`) or `kmz` (super-overlay with
  `folder_depth`); elevations as the same tile formats (lossless terrain-RGB PNG), `asc`
  (ESRI ASCII grid), `bil` (+ `.hdr`), `xyz` (x y z text rows) or `contours` (GeoJSON
  from marching squares, with `contour_interval`, `contour_base` and
  `contour_tolerance`). The tile formats share one pyramid generator (`global_profile`
  mercator, geodetic or source, `tile_levels`, `max_zoom`). GeoPackage and MBTiles need
  SQLite3 in the build. Every new behaviour is opt-in through the new parameters.
