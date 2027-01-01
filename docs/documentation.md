---
description: "Overview of the alphashape manual: what the photogrammetry pipeline does, where to download it and where to find each guide."
---

# Documentation

**An open-source photogrammetry engine: photos in, 3D models and maps out.**

alphashape turns overlapping photographs into camera poses, dense point clouds, textured
meshes, digital elevation models (DEMs) and orthomosaics. It comes as a desktop application
(Qt 6), a command-line tool and a Python module. All three drive the same processing tasks, so
a project built in one can be continued in another. It uses Vulkan compute on GPUs that support
it and runs every task on the CPU otherwise.

![The alphashape main window](assets/screenshots/main-window-dark.png)

!!! note "Early development"
    The whole pipeline runs end to end, but formats, APIs and results still change between
    versions, and alphashape is not yet suitable for production surveys. What is missing or
    approximate is listed on the [limitations](limitations/known-limitations.md) page.

## Download

The latest release is always at
[github.com/aniketpratapsingh/alphashape/releases/latest](https://github.com/aniketpratapsingh/alphashape/releases/latest).
These links always point at the newest installer:

| Platform | Download |
|---|---|
| macOS (Apple silicon) | [alphashape-macos-arm64.dmg](https://github.com/aniketpratapsingh/alphashape/releases/latest/download/alphashape-macos-arm64.dmg) |
| Windows 10/11 (x86-64) | [alphashape-windows-x86_64.exe](https://github.com/aniketpratapsingh/alphashape/releases/latest/download/alphashape-windows-x86_64.exe) |
| Linux, any distribution | [alphashape-linux-x86_64.AppImage](https://github.com/aniketpratapsingh/alphashape/releases/latest/download/alphashape-linux-x86_64.AppImage) |
| Ubuntu 24.04 (x86-64) | [alphashape-linux-amd64.deb](https://github.com/aniketpratapsingh/alphashape/releases/latest/download/alphashape-linux-amd64.deb) |

The builds are not code-signed, so macOS and Windows ask for your approval on first launch.
[Install](getting-started/install.md) explains each step and how to verify the download.

## What it does

| Stage | Task | What you get |
|---|---|---|
| Import | `AddPhotos` | cameras from JPEG, PNG or TIFF photographs, with EXIF focal length and GPS |
| Alignment | `MatchPhotos`, `AlignCameras`, `OptimizeCameras` | camera positions and orientations and a sparse point cloud |
| Dense | `BuildDepthMaps`, `BuildPointCloud` | a depth map per photograph, fused into a dense point cloud |
| Mesh | `BuildModel` | a triangle mesh |
| Texture | `BuildUV`, `BuildTexture` | texture coordinates and a baked texture |
| Raster | `BuildDem`, `BuildOrthomosaic` | an elevation model and a georeferenced mosaic |
| Export | `ExportModel`, `ExportPointCloud`, `ExportDem`, `ExportOrthomosaic` | OBJ, PLY, LAS/LAZ and GeoTIFF files |

Every task declares its parameters once. The command line, the Python module, the desktop
dialogs and the project file all read that one declaration, so they cannot drift apart. Edits
that change a project can be undone.

## Where to go next

<div class="grid cards" markdown>

- **[Install](getting-started/install.md)** the app for your system and open it the first time.
- **[First project in the app](getting-started/first-project-gui.md)** from photographs to an export.
- **[First project on the command line](getting-started/first-project-cli.md)** the same pipeline, scripted.
- **[User guide](guide/index.md)** one page per stage, plus coordinate systems and large projects.
- **[Command-line reference](reference/cli.md)** every option and exit code.
- **[Python scripting](reference/python.md)** the module and its task calls.
- **[Limitations](limitations/known-limitations.md)** what is missing or approximate today.
- **[Changelog](changelog.md)** what changed in each release.

</div>

## Project links

- Source code and issue tracker: [github.com/aniketpratapsingh/alphashape](https://github.com/aniketpratapsingh/alphashape)
- Licence: GNU General Public License, version 3 or later
- Support the project: [Buy me a coffee](support.md)
- Security reports: see
  [SECURITY.md](https://github.com/aniketpratapsingh/alphashape/blob/main/SECURITY.md)
