Added

- **Vertical reference of DEM and LAS outputs.** `ExportDem` and
  `ExportPointCloud` (LAS/LAZ) now state which heights they hold: the vertical
  GeoKeys of the DEM GeoTIFF (4096 type, 4097 citation, 4099 units) and the LAS
  GeoKey or WKT records say "ellipsoidal (WGS 84)", or name the vertical CRS for a
  compound CRS. Pixel values, coordinates and horizontal keys are unchanged.
  `AlignCameras`, `BuildDem` and the export logs print `heights: ...`; Python
  `chunk.heights` and the GUI Properties pane show the same line.
- **Opt-in orthometric export.** `ExportDem` and `ExportPointCloud` take
  `vertical_crs` (an EPSG vertical CRS such as `EGM96`) or `geoid_grid` (a geoid
  GeoTIFF) and write `H = h - N`. A missing grid or a point outside the geoid is
  an error, never `N = 0`. See `engine/docs/vertical-heights.md`.
