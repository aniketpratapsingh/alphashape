Added

- **ColorizeModel and mesh metrics.** New `ColorizeModel` task (`chunk.colorizeModel`)
  colours the model's vertices from the photographs (z-buffer occlusion, the three
  best views blended, masks honoured with `apply_masks`), the dense point cloud, or
  the orthomosaic (vertices are converted into the orthomosaic's CRS through the
  chunk transform). `chunk.modelArea()`, `chunk.modelVolume(open_surface=False)` and
  `chunk.modelStatistics()` report surface area, signed volume and mesh statistics.
  Both are new, explicit actions; no existing default output changes.
