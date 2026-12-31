# Ellipsoidal and orthometric heights

A height only means something with its reference. Two are in common use, and
they differ by tens of metres:

* **Ellipsoidal height `h`**: metres above the WGS 84 reference ellipsoid. This
  is what a GNSS receiver reports and what the EXIF GPS altitude holds.
* **Orthometric height `H`**: metres above the geoid (mean sea level), the
  height of a map or a national survey. `H = h - N`, where `N` is the geoid
  undulation at that place (about -34 m in parts of Europe's south and +47 m near
  the Alps, for example).

Comparing a DEM in one with a reference in the other shows up as a constant-ish
offset of exactly `N`.

## What the engine produces

A georeferenced chunk is placed on the WGS 84 ellipsoid, so **its heights are
ellipsoidal**: the model, the point cloud, the DEM and the LAS/LAZ export. That
holds whatever coordinate system is shown. A vertical datum attached to a chunk
CRS applies to *reference data* (camera and marker heights are converted to
ellipsoidal when the chunk is aligned); it does not turn the pipeline's output
into orthometric heights.

Every output now says which heights it holds:

| Output | Where the statement is |
| --- | --- |
| DEM GeoTIFF (`ExportDem`) | Vertical GeoKeys: `VerticalCSTypeGeoKey` (4096), `VerticalCitationGeoKey` (4097), `VerticalUnitsGeoKey` (4099, metre). Ellipsoidal WGS 84 heights are `5030` (GeoTIFF's "WGS 84 ellipsoid"), citation "WGS 84 ellipsoidal height". A CRS on another datum uses the user-defined value `32767` and names the datum in the citation. A compound CRS or a converted export carries the EPSG vertical code (for example `5773`). A DEM in the local frame has no vertical keys. |
| LAS / LAZ (`ExportPointCloud`) | GeoTIFF-key records (LAS up to 1.3 and the older formats): the same three keys. WKT records (LAS 1.4 formats 6 to 10): a compound CRS when a vertical datum with an EPSG code applies, otherwise a `REMARK["heights: ..."]` on the CRS. |
| Logs | `AlignCameras`, `BuildDem`, `ExportDem` and `ExportPointCloud` print `heights: ellipsoidal (WGS 84)` (or `heights: <vertical CRS name>`). |
| Chunk info | Python `chunk.heights`; the GUI Properties pane, row "Heights". |

This is metadata only: the pixel values, the coordinates and the horizontal CRS
keys are unchanged.

## Getting orthometric heights

Both exports have an opt-in conversion. Each height becomes `H = h - N`.

```python
# An EPSG vertical CRS (the geoid grid is found where PROJ looks for grids):
doc.run_task("ExportDem", path="dem_msl.tif", vertical_crs="EGM96")

# Or your own geoid grid (single-band float32 GeoTIFF of undulations, metres):
doc.run_task("ExportDem", path="dem_local.tif", geoid_grid="/data/my_geoid.tif")

# The same for a point cloud:
doc.run_task("ExportPointCloud", path="cloud.laz", format="laz",
             world_coordinates=True, vertical_crs="EPSG:5773")
```

`vertical_crs` accepts `EPSG:<code>`, a bare code, or the name (`EGM96`,
`EGM2008`, `NAVD88 height`, ...). The output is then labelled with that vertical
CRS instead of the ellipsoidal marker. Notes:

* **A missing grid is an error.** If PROJ cannot find the grid (install
  `proj-data`, or set `PROJ_DATA`), or the geoid does not cover the data, the
  export stops with a message naming the problem. It never falls back to
  `N = 0`, and nothing is downloaded.
* For a DEM, `N` is evaluated on a lattice of up to about 129 x 129 points over
  the grid and interpolated bilinearly (a geoid is smooth at that scale); a
  small DEM is evaluated at every cell.
* The conversion needs a georeferenced result: a DEM or cloud in the local
  frame has no position to take `N` at, and is refused.
* A DEM exported with `palette` is a picture, not heights, and is not labelled.
* The older `vertical_epsg` parameter still sets the vertical code explicitly and
  wins over the automatic one.

## References that carry orthometric heights

Camera and marker references are converted to ellipsoidal heights when the
chunk is aligned or the references are converted, using the vertical datum the
reference CRS declares.

* **Declare the datum.** A reference CRS that is only horizontal (for example
  `EPSG:7854`, or `EPSG:4326`) has no vertical datum, so its heights are read as
  ellipsoidal. If the numbers are really orthometric (AHD, EGM96, NAVD88, ...),
  the label will say ellipsoidal while the values are not, and the whole block
  sits `N` metres off vertically with no message. Give the reference a
  **compound CRS** instead: the horizontal CRS plus the vertical one, for
  example `EPSG:7854+5711` (MGA zone 54 with AHD) or `EPSG:4326+5773` (WGS 84
  with EGM96). In Python, `Chunk.camera_crs` / `marker_crs` take the same text.
* **A missing grid is an error.** Orthometric to ellipsoidal needs the geoid
  grid. PROJ will build the pipeline without it and shift nothing, so the engine
  asks PROJ whether the grid is installed and, if it is not, refuses with a
  message naming the grid. `VerticalTransform`, `ConvertReference` and the
  georeference step all do this; `AlignCameras` logs the reason at warning level
  and leaves the chunk un-georeferenced. Get the grid with
  `projsync --file <grid name>` (or install `proj-data`) and put it in a
  directory on `PROJ_DATA` or in the engine's data directory; nothing is
  downloaded automatically.
