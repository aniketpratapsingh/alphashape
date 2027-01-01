---
description: "Build a digital elevation model from the dense point cloud and export it as a GeoTIFF or a coloured, shaded image."
---

# Elevation model (DEM)

`BuildDem` rasterises heights into a georeferenced grid. **Workflow → Build DEM...** builds it;
**File → Export → Export DEM...** writes it as a GeoTIFF.

| Parameter | Default | Meaning |
|---|---|---|
| `source_data` | `depth_maps` | `depth_maps`, `point_cloud` or `model` |
| `interpolation` | `enabled` | how holes are filled: `disabled` (nodata), `enabled` (holes inside the cameras' ground footprints) or `extrapolated` (every hole) |
| `resolution` | 0 | cell size in projection units; 0 chooses it from the source's sample spacing |
| `crs` | empty | output coordinate system as `EPSG:<code>`, a PROJ string or WKT; empty uses `projection` |
| `projection` | 0 | output EPSG code; 0 selects UTM for a georeferenced chunk, or a chunk-local frame when unreferenced |
| `fill_method` | `natural_neighbour` | `natural_neighbour`, `idw` or `nearest` |
| `fusion` | `median` | per-cell height fusion: `median` or `robust` |
| `smoothing` | `tgv` | `tgv` (TGV²) or `none`; the model source is never smoothed |
| `out_of_core` | `auto` | `auto`, `off` or `on`: build tile by tile from a scratch store when the grid would not fit memory |
| `resume` | off | keep progress so an interrupted run can continue |

Heights are **ellipsoidal** unless you ask for orthometric heights on export; see
[heights and geoids](vertical-heights.md). To choose the coordinate system, read
[coordinate systems](coordinate-systems.md).

## Command line

```sh
alphashape-cli --project site.psx --task BuildDem --set crs=EPSG:32633
alphashape-cli --project site.psx --task ExportDem --set path=dem.tif
```

(`EPSG:32633` is an example; use the code of your site's projected system.)

## Editing a DEM

`DemFill`, `DemErase`, `DemMerge`, `DemUpdate` and `DemClipToPolygon` edit a built DEM.
`ImportRaster`, `ExportRaster` and `TransformRaster` move other rasters in and out, and the
raster calculator is in the **Tools** menu.
