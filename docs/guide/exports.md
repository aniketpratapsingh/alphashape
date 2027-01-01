---
description: "Export models, point clouds, elevation models and orthomosaics as OBJ, PLY, LAS, LAZ and GeoTIFF files."
---

# Exports

**File → Export** in the app, and the `Export*` tasks on the command line and in Python, write
products to disk. Exports leave the project unchanged.

| Menu entry | Task | Formats |
|---|---|---|
| Export Model... | `ExportModel` | `ply` (default) or `obj` (with its material file and texture page) |
| Export Point Cloud... | `ExportPointCloud` | `ply` (default), `las` or `laz` |
| Export DEM... | `ExportDem` | GeoTIFF |
| Export Orthomosaic... | `ExportOrthomosaic` | GeoTIFF |

Other export tasks: `ExportTexture`, `ExportMasks`, `ExportMarkers`, `ExportReference`,
`ExportOrthophotos`, `ExportRaster` and `ExportSTMap`. `alphashape-cli --list-tasks` shows
everything your build ships.

## Model and point cloud

| Parameter | Default | Meaning |
|---|---|---|
| `path` | required | output file |
| `format` | `ply` | `ply`, `obj` (model only), `las` / `laz` (point cloud only) |
| `save_colors` | on | write colours |
| `save_texture` | on | write the texture (model) |
| `save_classes` | on | write point classes (LAS/LAZ) |
| `world_coordinates` | off | write world coordinates |
| `crs`, `vertical_crs`, `geoid_grid` | empty | output coordinate system and height reference |
| `compression` | off | write LAZ even when `format` is `las` (format `laz` always compresses) |
| `asset_id` | -1 | which asset to write; -1 is the active one |

```sh
alphashape-cli --project site.psx --task ExportModel --set path=site.obj --set format=obj
alphashape-cli --project site.psx --task ExportPointCloud --set path=site.laz --set format=laz
```

## DEM and orthomosaic

`ExportDem` and `ExportOrthomosaic` share the GeoTIFF option set documented in
[GeoTIFF options](geotiff-export.md): tiling, compression (`none`, `deflate`, `lzw`, `packbits`,
`jpeg`), `cog` for the Cloud-Optimized layout, overviews and BigTIFF.

| Parameter | Default | Applies to | Meaning |
|---|---|---|---|
| `path` | required | both | output file |
| `nodata` | -32767 | DEM | value written for unmeasured cells |
| `alpha` | on | orthomosaic | write RGBA; off writes RGB with no-data cells black |
| `world_file` | off | both | also write a world file beside the GeoTIFF |
| `crs`, `projection`, `resolution` | empty, 0, 0 | both | reproject or resample on export |
| `vertical_crs` | empty | DEM | write orthometric heights instead of ellipsoidal ones; needs the geoid grid, see [heights](vertical-heights.md) |
| `palette` | empty | DEM | `terrain`, `grey`, `viridis`, `spectral` or `elevation`: write a coloured image instead of float heights |
| `hillshade` | off | DEM | shade the coloured export |

```sh
alphashape-cli --project site.psx --task ExportDem --set path=dem.tif
alphashape-cli --project site.psx --task ExportOrthomosaic --set path=ortho.tif --set cog=true
```
