---
description: "Run the whole photogrammetry pipeline from the command line, task by task, and export the results."
---

# First project on the command line

`alphashape-cli` runs one task per invocation and saves the project after each, so a script can
stop between stages and resume. It is on `PATH` for the `.deb` package. On macOS, Windows and with
the AppImage, use the full path from [Install](install.md), for example
`/Applications/alphashape.app/Contents/MacOS/alphashape-cli`, or
`./alphashape-linux-x86_64.AppImage cli`.

## Discover what is available

```sh
alphashape-cli --list-tasks                    # every task this build ships
alphashape-cli --list-params BuildDepthMaps    # one task's parameters, types, defaults and help
```

`--list-params` prints one tab-separated line per parameter: name, type, default, description.

## Run the pipeline

No photographs yet? `alphashape-cli --fetch-sample DIR` downloads 18 real drone photographs and
prints the commands for them; see [Try the sample project](sample-project.md).

```sh
# Create a project from photographs, then run the pipeline task by task.
alphashape-cli --new site.psx --add-images photos/*.jpg
alphashape-cli --project site.psx --task MatchPhotos --set keypoint_limit_per_mpx=10000
alphashape-cli --project site.psx --task AlignCameras
alphashape-cli --project site.psx --task BuildDepthMaps --set downscale=4
alphashape-cli --project site.psx --task BuildPointCloud
alphashape-cli --project site.psx --task BuildModel --set face_count=medium
alphashape-cli --project site.psx --task BuildUV --set texture_size=4096
alphashape-cli --project site.psx --task BuildTexture
alphashape-cli --project site.psx --task ExportModel --set path=site.obj --set format=obj
```

For a mapping project, continue with the raster stages:

```sh
alphashape-cli --project site.psx --task BuildDem
alphashape-cli --project site.psx --task BuildOrthomosaic
alphashape-cli --project site.psx --task ExportDem --set path=dem.tif
alphashape-cli --project site.psx --task ExportOrthomosaic --set path=ortho.tif
```

`--set key=value` is parsed against the parameter's declared type, so a mistyped name or an
out-of-range value fails before anything is computed. Progress goes to stderr.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | engine error |
| 2 | unknown task |
| 3 | cancelled, with partial results saved (`--save-on-cancel`) |
| 64 | bad usage; the usage text is printed |

The full option list is in the [command-line reference](../reference/cli.md). To continue the
same project in the app, open `site.psx` there; to script it further, see
[Python scripting](../reference/python.md).
