Changed

- **`alphashape-cli` opens and closes large projects cheaply.** The CLI now
  loads a project lazily: doc.xml and the small containers are read, while tie
  points, depth-map sets, dense clouds, meshes with their texture pages, DEMs,
  orthomosaics and tiled models stay in the project archive and are decoded the
  first time a task reads them, so every task sees identical data. A save
  writes a payload that was never read by copying its stored (compressed) bytes
  instead of decoding and re-encoding it, and the CLI no longer rewrites the
  project after a task that does not modify it (the exports): tasks report this
  through a new `read_only()` flag and `Document::revision()` tells a front end
  whether anything changed. A damaged payload is now reported when it is first
  read rather than while opening. Library callers (Python, GUI) keep the eager
  load; they opt in with `ProjectIO::set_lazy_load(true)` or
  `ALPHASHAPE_LAZY_LOAD=1`, and then must keep the project file in place while
  the document is in use.
