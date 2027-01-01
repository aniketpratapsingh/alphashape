---
description: "How an alphashape project is saved: the .psx file, its files folder and the archive layouts."
---

# Project format

A project is saved as a `.psx` manifest plus a `.files/` folder next to it, or as a single `.psz`
file. Both hold the same data.

```text
myproject.psx              text manifest
myproject.files/
    project.zip            doc.xml plus binary chunk sidecars
    cache/                 scratch: undo spill, GeoTIFF codec files
    lock                   present only while a writer holds the project
```

- **Directory form** (`.psx` + `.files/`) is the default. Saving writes `project.zip` through a
  temporary file and a rename, so a failed save never truncates the previous project.
- **Single-file form** (`.psz`) is one zip with the same entries. The archive is held in memory
  while it is written or read, so a `.psz` is bounded by RAM during I/O.
- On the command line, `--save-layout dir|psz` chooses the layout; it must match the extension of
  the `--project` path.
- Photographs are referenced by path, not copied in: paths are stored relative to the project file
  when the photograph is on the same drive, and absolute otherwise.
- Two saves of the same document are byte-identical.

The details are in the [container description](project-format.md) and the
[`doc.xml` vocabulary](project-format-v2.md).
