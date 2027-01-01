---
description: "One page per stage of the photogrammetry workflow, from importing photographs to exporting maps and 3D models."
---

# User guide

alphashape works in stages. Each stage is a *task* that reads what the earlier ones produced and
adds a new product to the active chunk of the project. The same task runs from the **Workflow**
menu, from `alphashape-cli --task`, and from `Document.run_task()` in Python, with the same
parameter names.

```text
photos -> matches -> aligned cameras -> depth maps -> point cloud -> mesh -> texture
                                              \-> DEM -> orthomosaic
```

| Page | Tasks |
|---|---|
| [Importing photos](photos.md) | `AddPhotos`, `AnalyzeImages`, `GenerateMasks` |
| [Alignment](alignment.md) | `MatchPhotos`, `AlignCameras`, `OptimizeCameras` |
| [Markers and ground control](markers-and-gcps.md) | markers, reference data, control and check points |
| [Depth maps and point cloud](dense.md) | `BuildDepthMaps`, `BuildPointCloud` |
| [Mesh and texture](mesh-and-texture.md) | `BuildModel`, `BuildUV`, `BuildTexture` |
| [Elevation model (DEM)](dem.md) | `BuildDem` |
| [Orthomosaic](orthomosaic.md) | `BuildOrthomosaic` |
| [Exports](exports.md) | `ExportModel`, `ExportPointCloud`, `ExportDem`, `ExportOrthomosaic` |

Cross-cutting topics:

- [Coordinate systems](coordinate-systems.md), [heights and geoids](vertical-heights.md) and
  [GeoTIFF options](geotiff-export.md)
- [Ground-control validation](gcp-validation.md)
- [Large projects](large-projects.md) and [memory and scratch space](memory-and-scratch.md)
- [Keyboard shortcuts](keyboard-shortcuts.md)

Reference pages: [command line](../reference/cli.md), [Python scripting](../reference/python.md)
and the [project format](../reference/project-files.md).

## Parameters

Every task documents its parameters in the program itself, and that is always the authoritative
list for the version you run:

```sh
alphashape-cli --list-params BuildDepthMaps
```

The pages in this guide describe the parameters that matter most. Where a page says a parameter
is a choice, the values listed are the ones the task accepts; anything else is rejected before the
task starts.

## Chunks

A project holds one or more *chunks*. A chunk owns a set of photographs and every product built
from them. Tasks run on the active chunk. `DuplicateChunk`, `MergeChunks`, `AppendProject` and
`AlignChunks` work across chunks.
