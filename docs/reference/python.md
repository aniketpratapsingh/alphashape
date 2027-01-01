---
description: "Install the alphashape Python module with pip and script the same tasks as the command line and the app."
---

# Python scripting

The `alphashape` module drives the same tasks as the app and the command line, with the same
parameter names.

## Where the module is

| Package | Location |
|---|---|
| Ubuntu `.deb` | installed for the system `python3` (`/usr/lib/python3/dist-packages`) |
| macOS | `/Applications/alphashape.app/Contents/Resources/python`; set `PYTHONPATH` to it |
| Windows | `%LOCALAPPDATA%\Programs\alphashape\python` (or under `%ProgramFiles%\alphashape` for a per-machine install); set `PYTHONPATH` to it |
| AppImage | not included |

A compiled module loads only into the CPython minor version it was built against. The Linux and
Windows packages are built against 3.12. The macOS module's file name names its version, for
example `alphashape.cpython-313-darwin.so`.

```sh
PYTHONPATH=/Applications/alphashape.app/Contents/Resources/python python3 -c "import alphashape; print(alphashape.__version__)"
```

## A whole pipeline

```python
import alphashape

doc = alphashape.Document()
chunk = doc.add_chunk("Site")
doc.active_chunk = chunk

doc.run_task("AddPhotos", filenames=["photos/IMG_0001.jpg", "photos/IMG_0002.jpg"])
doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
doc.run_task("AlignCameras")
doc.run_task("BuildDepthMaps", downscale=4)
doc.run_task("BuildPointCloud")
doc.run_task("BuildModel", face_count="medium")
doc.run_task("BuildUV")
doc.run_task("BuildTexture")

print(chunk.aligned_camera_count, "of", chunk.camera_count, "cameras aligned")
doc.save("site.psx")

# Later:
doc = alphashape.load_project("site.psx")
print(alphashape.list_tasks())
```

`run_task(name, **parameters)` takes the task name and the parameters of
`alphashape-cli --list-params <name>` as keyword arguments, using Python values (`True`, `4`,
`"medium"`, a list of strings).

## Errors

A mistake surfaces at the call, not in the middle of a run:

| Mistake | Exception |
|---|---|
| unknown keyword | `InvalidArgumentError` |
| argument of the wrong Python type | `TypeError` |
| out-of-range or unaccepted value | `ValueError` |
| unknown task | `UnsupportedTaskError` |

## Markers, references and calibration

Markers, reference import and export, ground control, scale bars, calibration and film
fiducials are methods and properties of `alphashape.Chunk`, `alphashape.Marker`,
`alphashape.Sensor` and `alphashape.Calibration`; see
[markers and ground control](../guide/markers-and-gcps.md) for the full surface.

## Scripts in the app

- **Tools → Run Script...** runs a Python script against the open project (the `RunScript` task,
  which passes `--project <path>` and the `ALPHASHAPE_PROJECT` environment variable to the
  script; the project must be saved first).
- The **Console** pane is an interactive Python console inside the app.
- `alphashape-gui -r script.py` runs a script and exits without a window (the exit status is the
  script's); add `--gui` to open the window and run the script in its console.
- `alphashape-cli --project site.psx --task RunScript --set path=script.py` does the same from
  the command line; `--python-path <dir>` says where the module is.
