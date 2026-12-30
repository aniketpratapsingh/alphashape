Fixed

- **Project open: large DEM and orthomosaic.** Loading a DEM or orthomosaic
  above the streaming threshold wrote every on-disk store tile once for each
  smaller GeoTIFF tile that overlapped it, re-encoding the same tile up to
  four times. The GeoTIFF windows are now gathered into whole store-tile rows
  and each tile is written once. The loaded pixels and every saved file are
  unchanged.
