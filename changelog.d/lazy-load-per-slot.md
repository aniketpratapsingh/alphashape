Changed

- **Lazy project loading: per-slot decoding.** Opening a project with
  `alphashape-cli` (or `ALPHASHAPE_LAZY_LOAD=1`) no longer decodes every DEM,
  orthomosaic, dense cloud, model or depth-map set of a chunk when a command
  needs one of them. New `Chunk::elevation_slot(id)` and kin (and the
  `active_*_slot()` forms) decode just that slot; the active-asset accessors
  (`elevation()`, `point_cloud()`, `model()`, ...) and the export, DEM and
  orthomosaic tasks use them. The whole-vector accessors still decode
  everything. A store-backed depth-map set now extracts its tiles from the
  project when they are first read instead of at open (the scratch layout is
  unchanged once extracted); a save extracts the rest first. Copying a payload
  on save now cross-checks its local header against the central directory and
  verifies its CRC-32. Eager loading (the library default) is unchanged.
