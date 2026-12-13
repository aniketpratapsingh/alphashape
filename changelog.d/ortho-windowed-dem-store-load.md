Changed

- **BuildOrthomosaic: a store-backed DEM is read window by window.** An
  out-of-core DEM is no longer copied into one raster for the build. Its height
  range, the 99th-percentile height and the median height are taken by streaming
  the store, the automatic output cell is measured through a small tile cache, and
  each processing block reads only the DEM window its rays can reach: the block
  plus the distance an occlusion march toward its cameras can travel, plus four
  cells. The product is the same bytes as with the DEM in memory. Reprojecting the
  DEM into another CRS, `surface_data` of `model` or `point_cloud`, `color_correction`,
  `roof_edge_interpolation` and `seam_roof_edges` still need the whole surface and
  materialise it.
- **Projects: a large orthomosaic loads into a tiled store.** An orthomosaic whose
  RGBA payload is at least the project stream threshold (256 MiB by default) is
  loaded tile by tile into an on-disk store, as the DEM and the point cloud
  already were, instead of one in-memory raster. A smaller one loads as before.
