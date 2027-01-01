---
description: "Compute a depth map for every photograph and fuse them into a dense point cloud, with memory and quality settings."
---

# Depth maps and point cloud

## `BuildDepthMaps`

Builds a depth map for each aligned photograph with multi-view stereo (PatchMatch), using
neighbouring photographs as the other views. The GPU is used when Vulkan is available.

| Parameter | Default | Meaning |
|---|---|---|
| `downscale` | 4 | image downscale factor, a power of two; depth maps are built at the reduced resolution (1 is full resolution) |
| `filter_mode` | `moderate` | `disabled`, `mild`, `moderate` or `aggressive`; stronger modes keep fewer but more reliable pixels |
| `max_neighbors` | 8 | neighbour cameras per reference camera, 1 to 255 |
| `reuse_depth` | on | reuse maps already built at this downscale against the current alignment |
| `replace_active` | off | replace the active depth-map set instead of adding a new one |
| `apply_masks` | on | honour photograph masks |
| `resume` | off | keep progress so an interrupted run can continue; see [large projects](large-projects.md) |
| `depth_storage` | `auto` | `memory`, `disk` or `auto` (disk when the set would take more than a quarter of the memory limit) |

A smaller `downscale` gives more detail at a higher cost in time and memory. Each run creates a
new depth-map set unless `replace_active` is on.

## `BuildPointCloud`

Fuses the depth maps into one dense point cloud.

| Parameter | Default | Meaning |
|---|---|---|
| `source_data` | `depth_maps` | `depth_maps`, or `tie_points` for a fast sparse preview that needs no depth maps |
| `point_colors` | on | store colour per point |
| `point_confidence` | on | store confidence per point |
| `min_confidence` | 0 | drop points below this confidence |
| `uniform_sampling` | off | thin to a uniform spacing |
| `points_spacing` | 0 | cell edge for `uniform_sampling`; 0 chooses automatically |
| `out_of_core` | `auto` | `auto`, `off` or `on`: write the fused points to a disk store when they would not fit memory |

## Editing the cloud

Further tasks work on a point cloud: `CleanPointCloud`, `FilterPointCloud`, `SmoothPointCloud`,
`CompactPointCloud`, `ColorizePointCloud`, `CalculatePointNormals`, the classification tasks
(`ClassifyGroundPoints`, `ClassifyPoints`, `AssignClass`) and the selection tasks
(`SelectPointsByColor`, `SelectPointsByHeight`, `SelectPointsByRegion` and others). Run
`alphashape-cli --list-tasks` for the full set in your build.

## Command line

```sh
alphashape-cli --project site.psx --task BuildDepthMaps --set downscale=4
alphashape-cli --project site.psx --task BuildPointCloud
alphashape-cli --project site.psx --task ExportPointCloud --set path=site.ply
```
