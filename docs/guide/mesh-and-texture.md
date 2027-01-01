---
description: "Build a triangle mesh from the point cloud, lay out UV charts and bake a texture from the photographs."
---

# Mesh and texture

## `BuildModel`

Builds a triangle mesh.

| Parameter | Default | Meaning |
|---|---|---|
| `source_data` | `depth_maps` | `depth_maps` (TV-L1 fusion), `point_cloud` (screened Poisson, needs cloud normals) or `tie_points` (screened Poisson on the triangulated tie points) |
| `surface_type` | `arbitrary` | `arbitrary`, or `height_field` (one height per grid cell) |
| `algorithm` | `auto` | `auto` chooses by source; `poisson`, `tvg` or `graph_cuts` select one explicitly |
| `face_count` | `medium` | decimation target: `low`, `medium`, `high` or `custom` (with `face_count_custom`) |
| `interpolation` | `enabled` | how far the surface may bridge unmeasured space: `disabled`, `enabled` or `extrapolated` |
| `vertex_colors` | on | store a colour per vertex |
| `out_of_core` | `auto` | `auto`, `off` or `on` |
| `resume` | off | keep progress so an interrupted run can continue |

## `BuildUV`

Unwraps the mesh and packs it into texture pages.

| Parameter | Default | Meaning |
|---|---|---|
| `mapping_mode` | `generic` | `generic` (per-chart flattening), `orthophoto` (top-down), `adaptive_orthophoto` (top-down for near-horizontal faces, charts for walls), `spherical` or `camera` (projection through `camera_label`) |
| `page_count` | 1 | number of texture pages, 1 to 100 |
| `texture_size` | 4096 | texture page side in pixels |

## `BuildTexture`

Bakes the photographs onto the UV layout.

| Parameter | Default | Meaning |
|---|---|---|
| `blending_mode` | `mosaic` | how views combine on a texel: `mosaic`, `average`, `disabled`, `natural`, `min` or `max` |
| `texture_size` | 4096 | texture page side in pixels |
| `texture_type` | `diffuse` | `diffuse` (colour from the photographs), `normal`, `occlusion`, `displacement`, or `multispectral` (needs `texture_bands`) |
| `fill_holes` | on | fill texels no photograph covers from the surrounding texels |
| `remove_ghosts` | off | remove ghosts (moving objects that appear in only some views); `ghost_threshold` (default 0.25) tunes it |
| `color_correction` | on | level each view's gain before the views are mixed |
| `out_of_core` | `auto` | `auto`, `off` or `on` |

Pass the page size with `--set texture_size=4096`. The mesh must have UV coordinates first, which
is why **Build UV** comes before **Build Texture** in the menu (a greyed-out entry says so).

## Other mesh tasks

`DecimateModel`, `SmoothModel`, `CloseHoles`, `CleanModel`, `FixTopology`, `RefineModel`,
`ColorizeModel`, `ImportModel`, `ImportTexture`, `ExportTexture` and `ResizeTexture` are available
as tasks; `alphashape-cli --list-params <Task>` shows the parameters of each.

## Command line

```sh
alphashape-cli --project site.psx --task BuildModel --set face_count=medium
alphashape-cli --project site.psx --task BuildUV --set texture_size=4096
alphashape-cli --project site.psx --task BuildTexture
alphashape-cli --project site.psx --task ExportModel --set path=site.obj --set format=obj
```
