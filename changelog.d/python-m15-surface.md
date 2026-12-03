Added

- **Python surface for the M15 features.** `alphashape.ModelManager` (list, entry, status,
  licence accept/revoke, download from a mirror or `file://` directory, remove) and
  `alphashape.application().models` / `.modelManager`; `Chunk.locateReflectancePanels` and
  `Chunk.calibrateReflectance`; `Chunk.assignClass`, `resetClassification` and
  `classifyPoints` (LightGBM text model) with `point_cloud["classes"]`. New `python_ml` test
  and extra `python_masks` cases; the M15 limitations are recorded in `LIMITATIONS.md`.
