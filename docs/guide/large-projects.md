---
description: "Process big photograph sets within your memory limit with out-of-core switches, resumable tasks and time budgets."
---

# Large projects

Big photograph sets make the dense stages, the DEM and the orthomosaic the expensive steps. Four
mechanisms keep a run inside the machine's memory and make an interrupted run cheap to continue.

## The memory limit

Each job plans its memory use against a limit. **Edit → Preferences → Advanced** sets it
(Automatic takes a share of the machine's memory), and the environment variable
`ALPHASHAPE_MEMORY_LIMIT_MB` overrides the setting. The **Queue** pane shows the estimate for a
job and how far the process's memory has grown while it runs; see
[memory and scratch space](memory-and-scratch.md).

## Out-of-core switches

These tasks can keep their big intermediate data in an on-disk scratch store instead of memory.

| Task | Parameter | Values |
|---|---|---|
| `BuildDepthMaps` | `depth_storage` | `auto`, `memory`, `disk` |
| `BuildPointCloud` | `out_of_core` | `auto`, `off`, `on` |
| `BuildModel` | `out_of_core` | `auto`, `off`, `on` |
| `BuildDem` | `out_of_core` | `auto`, `off`, `on` |
| `BuildTexture` | `out_of_core` | `auto`, `off`, `on` |
| `BuildOrthomosaic` | `out_of_core`, `block_size` | `auto`, `off`, `on`; block side in cells (0 = automatic) |

`auto` switches to the disk path only when the estimated working set exceeds a share of the memory
budget (a quarter for the point cloud, DEM and orthomosaic), so a small project behaves exactly as
it would without the feature. A job that fails with "memory budget exceeded" can be rerun with
**Retry with lower settings...** in the Queue pane, which opens the task's dialog with the
out-of-core switch turned on.

The store-backed paths are close approximations in a few places. Each is described with its
measured difference on the
[out-of-core and resume](../limitations/large-projects.md) page.

## Resuming an interrupted build

`BuildDepthMaps`, `BuildModel`, `BuildDem` and `BuildOrthomosaic` take a `resume` parameter
(default off). With it on, the task records its progress in a folder under the project's scratch
directory, and a later run with the same settings on the same inputs continues from the last
finished unit, also after the application was restarted. A resumed result is byte-identical to an
uninterrupted run. In the Queue pane a cancelled job shows **Resume** while its checkpoint exists.
The granularity per task and the conditions for a checkpoint to be accepted are on the
[out-of-core and resume](../limitations/large-projects.md) page.

## Command-line budgets

```sh
alphashape-cli --project site.psx --task BuildDepthMaps --set resume=true \
  --time-budget 3600 --save-on-cancel
```

`--time-budget <seconds>` cancels the task when the wall-clock time elapses. With
`--save-on-cancel` (also triggered by SIGINT and SIGTERM) the partial results are saved and the
tool exits with code 3, so a scheduler can run the same command again to continue.

## Reproducibility

Results are deterministic for a given seed and thread count; results across machines are
discussed under [reproducibility](../limitations/large-projects.md#reproducibility-across-machines).
