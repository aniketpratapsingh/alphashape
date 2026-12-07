Added

- **Python: point-cloud and model surface completed.** `Chunk.point_cloud` now
  reports `selected`, `selected_count` and `statistics`, `Chunk.model` reports
  `statistics`, and `Chunk.buildModel` and `Chunk.compactPoints` shortcuts
  join the existing editing methods. New Python tests cover point-cloud
  classification, selection, removal, undo and save/load, and model
  decimation, smoothing, hole closing, selection edits, vertex transforms and
  textured import. No default output changes.
