Fixed

- **ExportPointCloud (LAS/LAZ): world coordinates match the declared CRS.** With
  `world_coordinates` on a georeferenced chunk the file held Earth-centred metres
  while its header declared the chunk's geographic CRS, or the `crs` override, so
  a GIS reader placed the cloud far from where it is. The points are now
  converted into the requested CRS (`crs`, else the chunk CRS) before they are
  quantised, and scale and offset are chosen for that frame. `crs=EPSG:4978`
  writes Earth-centred metres labelled as such; a `crs` that cannot hold the
  points (for example a vertical-only CRS) fails with an error instead of
  writing a mislabelled file. Local-frame output is unchanged.
