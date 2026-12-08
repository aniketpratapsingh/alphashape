Added

- **BuildDem sources: classes, region, boundary; BuildOrthomosaic point-cloud surface.**
  New opt-in BuildDem parameters `classes` (build from points of the named classes,
  point_cloud source), `region` (`"cx,cy,sx,sy"` rectangle), `clip_to_boundary` and
  `boundary_layer` (mask cells outside the layer's polygons, even-odd rule at cell
  centres). BuildOrthomosaic accepts `surface_data="point_cloud"` (a DSM built from the
  dense cloud). All defaults are unchanged: with none of these set the DEM and ortho
  outputs are identical.
