Changed

- **ExportOrthomosaic: reprojected and tiled exports stream from the store.**
  A store-backed orthomosaic is no longer loaded whole when the export
  reprojects (`projection`, `crs`, `resolution`) or writes `gpkg`, `mbtiles`,
  `tiles` or `kmz`. The output grid is produced a band of rows at a time from
  windows of the store, and the tile pyramids are cut a row of tiles at a time
  with the coarser zooms built through scratch files; the pixels and the
  GeoTIFF bytes are unchanged. A KMZ keeps its encoded tiles in scratch files
  until the archive is written.
