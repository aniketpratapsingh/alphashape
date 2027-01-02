---
description: "Go from a folder of photographs to an exported model or map in the alphashape desktop app."
---

# First project in the app

This walk-through takes a set of photographs of one site to a textured model, an elevation model
and an orthomosaic. A small synthetic sample set is described at the end if you have no photographs
at hand.

![The start screen](../assets/screenshots/start-screen-dark.png)

!!! info "About the screenshots"
    The screenshots on these pages are rendered by the project's automated build from the
    application's own window. The 3-D view is empty in them because the build machine has no
    graphics device for it.

## 1. Start a project

Launch alphashape. The start screen offers **New project**, **Open...** and **Add photos...**,
and lists your recent projects. You can also drag photographs, or a folder of them, onto it.

## 2. Add photos

Choose the images of one site. Every part of the subject should appear in several photographs;
60-80 % overlap between neighbours is a good starting point. JPEG, PNG and TIFF files are read,
with focal length and GPS taken from EXIF where present.

## 3. Run the Workflow menu from top to bottom

Each entry asks for its parameters in a dialog built from the task's own declaration, then runs
the task on a worker thread with progress, an estimated time and a **Cancel** button.

![The Workflow menu](../assets/screenshots/workflow-menu.png)

| Menu entry | What it produces |
|---|---|
| Add Photos | imports the photographs (the start screen's **Add photos...** does the same) |
| Match Photos | keypoints, matches and tracks |
| Align Cameras | camera positions and orientations, and the sparse point cloud |
| Optimize Cameras | refines the alignment; optional and can be re-run |
| Build Depth Maps | a depth map per photograph |
| Build Point Cloud | the dense point cloud |
| Build Model | a triangle mesh |
| Build UV | texture coordinates on the mesh |
| Build Texture | a baked texture page |
| Build DEM | an elevation model over the site |
| Build Orthomosaic | a georeferenced mosaic of the photographs |

Align Cameras needs the matches from Match Photos, so run them in this order. While a stage's
input is missing, its entry is greyed out with the reason, for example "Build depth maps first".
The menu also holds **Analyze Images**, **Generate Masks** and **Remove Lighting**.

## 4. Look at the result

In the 3-D view, drag to orbit, drag with the right button to pan, scroll to zoom, press **F** to
frame the whole scene and **5** to switch between perspective and orthographic projection. The
panes around it (Workspace, Photos, Log, Console, Queue, Properties and Reference) are toggled
from the **View** menu. See [keyboard shortcuts](../guide/keyboard-shortcuts.md).

![The main window](../assets/screenshots/main-window-light.png)

## 5. Export

Use **File → Export**: **Export Model** (OBJ with its material and texture page, or PLY),
**Export Point Cloud**, **Export DEM** and **Export Orthomosaic** (GeoTIFF). The DEM and the
orthomosaic are *built* from the Workflow menu and *exported* from this menu.
See [exports](../guide/exports.md).

## 6. Save

**File → Save** writes a `.psx` file plus a `.files/` folder next to it. Reopen it later and every
product is still there. **Edit → Undo** reverts edits that changed the project.

## No photographs at hand?

**Help → Try the Sample Project...** downloads 18 real drone photographs and starts a project with
them; see [Try the sample project](sample-project.md).

For testing rather than for looking at, the project's `sample` workflow builds a small synthetic data set: twelve aerial photographs with
GPS, plus a manifest of the true camera poses. It is published as a downloadable Actions
artifact named `alphashape-sample` on the
[workflow's page](https://github.com/aniketpratapsingh/alphashape/actions/workflows/sample.yml)
(open the latest run and look under **Artifacts**), or with the GitHub CLI:

```sh
gh run download --repo aniketpratapsingh/alphashape --workflow sample.yml --name alphashape-sample
```

It is not attached to releases. The data set is dedicated to the public domain (CC0-1.0).
