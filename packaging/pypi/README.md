# alphashape-photogrammetry

Python bindings for the [alphashape](https://aniketpratapsingh.github.io/alphashape/)
photogrammetry engine: image matching, camera alignment, dense reconstruction, meshes,
DEMs and orthomosaics, driven by the same tasks and parameter names as the command-line
tool and the desktop app.

```sh
pip install alphashape-photogrammetry
```

The distribution is called `alphashape-photogrammetry`; the module you import is
`alphashape` (the name `alphashape` on PyPI is a different, unrelated project).

```python
import alphashape

doc = alphashape.Document()
chunk = doc.add_chunk("Site")
doc.active_chunk = chunk

doc.run_task("AddPhotos", filenames=["photos/IMG_0001.jpg", "photos/IMG_0002.jpg"])
doc.run_task("MatchPhotos")
doc.run_task("AlignCameras")
print(chunk.aligned_camera_count, "of", chunk.camera_count, "cameras aligned")

print(alphashape.list_tasks())
```

## What the wheels contain

- Wheels for CPython 3.10 to 3.13 on Linux (x86-64, manylinux 2.28), macOS (Apple silicon,
  macOS 15 or newer) and Windows (x86-64). Their native libraries (Ceres, PROJ, libtiff and
  the rest) are bundled; nothing else needs installing.
- The module runs every task on the CPU. The Vulkan compute backend, the desktop app and
  the command-line tool are in the [release downloads](https://github.com/aniketpratapsingh/alphashape/releases),
  not in the wheel.
- PROJ's coordinate database (`proj.db`) ships in the wheel under `share/proj`. PROJ's
  optional datum-shift grids do not; see the documentation for fetching them.

## Links

- Documentation: <https://aniketpratapsingh.github.io/alphashape/>
- Source and issues: <https://github.com/aniketpratapsingh/alphashape>
- Changelog: <https://github.com/aniketpratapsingh/alphashape/blob/main/CHANGELOG.md>

Licensed under the GNU General Public License, version 3 or (at your option) any later
version. Third-party libraries keep their own licences.
