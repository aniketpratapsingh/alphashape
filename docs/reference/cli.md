---
description: "Every option, mode and exit code of the alphashape-cli command-line tool."
---

# Command line

The command-line tool is `alphashape-cli` (`alphashape-cli.exe` on Windows). Where it lives
depends on the package; see [Install](../getting-started/install.md). The tool's own usage text is
printed by `alphashape-cli --help`.

```text
alphashape-cli --list-tasks
alphashape-cli --gpu-info
alphashape-cli --proj-info
alphashape-cli --ml-status
alphashape-cli --list-params <Task>
alphashape-cli --project <file.psx> --task <Task> [--set key=value ...]
    [--save-layout dir|psz] [--chunks <id,id,...>] [--python-path <dir>]
    [--time-budget <seconds>] [--save-on-cancel]
alphashape-cli --new <file.psx> --add-images <img> [<img> ...]
    [--save-layout dir|psz] [--chunks <id,id,...>]
alphashape-cli --make-sheet <type> --out <file.pdf|file.png>
    [--paper A4|Letter] [--size-mm 25] [--first-code N] [--count N]
    [--dpi 300] [--cols 9 --rows 6 --square-mm 25]
alphashape-cli --fetch-sample <dir>
alphashape-cli --version
alphashape-cli --help
```

Exactly one primary mode is allowed per invocation. `--task` needs `--project` and the other way
round.

## Modes

| Option | What it does |
|---|---|
| `--list-tasks` | lists every task the build ships; a task that is not available is marked `(disabled)` |
| `--list-params <Task>` | one line per parameter: name, type, default, description (tab-separated) |
| `--project <file> --task <Task>` | loads the project, runs the task, saves the project |
| `--new <file> --add-images <img>...` | creates a project with one chunk and runs `AddPhotos` on the images; every following argument that does not start with `--` is an image path |
| `--fetch-sample <dir>` | downloads the sample project (18 real drone photographs, about 70 MB) from the release of this version (else the newest release), checks it against the `SHA256SUMS` of the release that served it, unpacks it into `<dir>` and prints the commands to run next; the only option that uses the network, see [Try the sample project](../getting-started/sample-project.md) |
| `--make-sheet <type> --out <file>` | writes a printable marker sheet (see below) |
| `--gpu-info` | lists the Vulkan devices the engine can use; exits 1 with the reason when there is none |
| `--proj-info` | prints the PROJ version and the database it resolved; exits 1 when none is found |
| `--ml-status` | reports whether ONNX Runtime was found and where; exits 1 when it is missing |
| `--version`, `-V` | prints `alphashape-cli <version>` |
| `--help`, `-h` | prints the usage text |

## Running a task

`--set key=value` may be repeated. The value is parsed against the parameter's declared type, so
a mistyped name or an out-of-range value is refused before anything runs. List values and the
other parameter types are shown by `--list-params`.

| Option | Meaning |
|---|---|
| `--save-layout dir\|psz` | layout to write: `dir` (`.psx` + `.files/`) or `psz`; it must match the extension of the project path |
| `--chunks <id,id,...>` | save only these chunks; also forces a save when the task changed nothing |
| `--python-path <dir>` | directory holding the Python module, used by the `RunScript` task |
| `--time-budget <seconds>` | cancel the task when this much wall-clock time has elapsed |
| `--save-on-cancel` | when a task is cancelled (by the budget, SIGINT or SIGTERM), save the partial results and exit 3 |

A command that changes nothing, such as an export, leaves the project file alone.

## Marker sheets

`--make-sheet` takes one of `circular12`, `circular14`, `circular16`, `circular20`, `cross`,
`apriltag36h11` or `chessboard`, and needs `--out` with a `.pdf` or `.png` path. The options
`--paper` (`A4` or `Letter`), `--size-mm`, `--first-code`, `--count`, `--dpi`, and, for a
chessboard, `--cols`, `--rows` and `--square-mm` adjust the sheet. A PNG holds a single page; a
sheet that needs several pages must be written as a PDF. See
[markers and ground control](../guide/markers-and-gcps.md).

## Exit codes

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | engine error |
| 2 | the task is not in the registry |
| 3 | the task was cancelled and `--save-on-cancel` saved its partial results |
| 64 | bad usage |

## Environment variables

| Variable | Effect |
|---|---|
| `ALPHASHAPE_LOG_LEVEL` | `debug` or `trace` prints finer diagnostics; anything else keeps the default |
| `ALPHASHAPE_MEMORY_LIMIT_MB` | overrides the memory limit jobs plan against |
| `ALPHASHAPE_PROJ_DATA` | a directory with `proj.db` (and grids) that outranks the bundled PROJ data |
| `ALPHASHAPE_NO_UPDATE_CHECK` | `1` disables the app's update check |

## Tasks

`alphashape-cli --list-tasks` is the authoritative list. The tasks behind the main stages are:

| Stage | Tasks |
|---|---|
| Import and analysis | `AddPhotos`, `AnalyzeImages`, `GenerateMasks`, `ConvertImages` |
| Alignment | `DetectFeatures`, `MatchPhotos`, `AlignCameras`, `OptimizeCameras`, `BuildTiePoints`, `CleanTiePoints`, `ThinTiePoints` |
| Markers and reference | `DetectMarkers`, `RefineMarkers`, `ImportReference`, `ExportReference`, `ImportMarkers`, `ExportMarkers`, `UpdateTransform` |
| Dense | `BuildDepthMaps`, `BuildPointCloud` |
| Mesh and texture | `BuildModel`, `DecimateModel`, `SmoothModel`, `BuildUV`, `BuildTexture` |
| Raster | `BuildDem`, `BuildOrthomosaic`, `BuildSeamlines`, `UpdateOrthomosaic`, `ResetOrthomosaic` |
| Export | `ExportModel`, `ExportPointCloud`, `ExportDem`, `ExportOrthomosaic`, `ExportOrthophotos`, `ExportRaster`, `ExportTexture`, `ExportMasks` |
| Chunks | `DuplicateChunk`, `MergeChunks`, `AppendProject`, `AlignChunks` |
| Scripting | `RunScript` |
