---
description: "Build a georeferenced orthomosaic from your photographs and the elevation model, and export it as a GeoTIFF."
---

# Orthomosaic

`BuildOrthomosaic` projects the photographs onto a surface and blends them into one
georeferenced image. **Workflow → Build Orthomosaic...** builds it; **File → Export → Export
Orthomosaic...** writes a GeoTIFF.

| Parameter | Default | Meaning |
|---|---|---|
| `surface_data` | `elevation` | the surface the images are projected onto: `elevation` (the chunk's DEM, so build it first), `model` (a surface rasterised from the mesh) or `point_cloud` |
| `blending_mode` | `mosaic` | `mosaic` (multiresolution spline), `average` (score-weighted mean) or `disabled` (seam labels as they are) |
| `refine_seamlines` | on | optimise the seam paths; off takes the best-scoring camera per cell |
| `color_correction` | `affine` | per-camera colour compensation before seams are chosen: `affine`, `gain` or `none` |
| `fill_holes` | on | fill interior holes of the colour image |
| `hole_fill_method` | `smooth` | `smooth` or `texture` (copies texture from the surroundings) |
| `ghosting_filter` | off | remove moving objects seen by only a minority of the overlapping views |
| `resolution` | 0 | cell size in the output system's units; 0 uses the ground sample distance of the photographs |
| `crs` / `projection` | empty / 0 | output coordinate system, as for [the DEM](dem.md) |
| `block_size` | 0 | processing block side in cells; 0 chooses the largest that fits half the memory budget |
| `out_of_core` | `auto` | `auto`, `off` or `on`: keep the mosaic in an on-disk tiled store |
| `resume` | off | keep progress so an interrupted run can continue |

## Command line

```sh
alphashape-cli --project site.psx --task BuildDem
alphashape-cli --project site.psx --task BuildOrthomosaic
alphashape-cli --project site.psx --task ExportOrthomosaic --set path=ortho.tif
```

## Seams and updates

`BuildSeamlines` writes the seam lines to a shape layer; `UpdateOrthomosaic` and
`ResetOrthomosaic` apply seam edits or changed cameras without rebuilding everything. The
behaviour and limits of these are described on the
[known limitations](../limitations/known-limitations.md) page.

## Exporting

See [exports](exports.md) and [GeoTIFF options](geotiff-export.md) for tiling, compression,
Cloud-Optimized layout and overviews. `ExportOrthophotos` writes one rectified image per camera.
