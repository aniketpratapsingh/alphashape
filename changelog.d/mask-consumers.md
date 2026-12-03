Added

- **Mask invariant test and Python mask views.** `Masks.AffectsPointCloud` runs
  AddPhotos, GenerateMasks, MatchPhotos, AlignCameras, BuildDepthMaps and
  BuildPointCloud and checks the fused cloud back-projects outside every mask.
  `Chunk.masks` and `Camera.mask` now return `MaskView` objects (width, height,
  coverage, source, `data` as bytes, `image(as_list=False)`), and the chunk gains
  `generateMasks`, `invertMasks` and `resetMasks`.
