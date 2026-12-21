Fixed

- **DetectFeatures: keypoint caps are spread over the frame when the cap is
  the limiting factor.** When the keypoint limit (including
  `keypoint_limit_per_mpx`) cuts the detections, the selection coverage — the
  fraction of detected keypoints the cap keeps, minus the mean of the normalised
  entropy of their counts and the occupied-cell fraction over the 192-cell
  grid — decides, and only when the cap is sparse (under 32 keypoints per grid
  cell). Below the threshold
  the budget is dealt round-robin over a grid of square cells, strongest first
  within each cell, then re-sorted strongest-first; above it, or when the cap is
  dense, the global strongest-first selection stays exactly as before. On an 18 MP block at 250
  keypoints per megapixel this raised the verified pairs from 229 to 370 and the
  largest connected view-graph component from 70 to 98 of 100 photographs.
- **MatchPhotos: pair verification for an unknown lens.** When a sensor's focal
  came from the AddPhotos fallback, pairs on it are checked with a fundamental
  matrix on the pixel coordinates and an angular epipolar threshold (0.004 rad,
  about 2 px at a 500 px focal) instead of an essential matrix with a fixed 2 px
  threshold. With a guessed focal the essential residual grows with the pair's
  relative rotation and good matches were rejected on 18 MP frames. Calibrated
  sensors keep the essential-matrix check unchanged.
- **AlignCameras: an unknown lens is self-calibrated during alignment.** AddPhotos
  marks the cameras of a sensor whose focal came from the unknown-lens fallback;
  AlignCameras refines that sensor's calibration during alignment even with
  `fit_intrinsics` off. The wider divergence limits (50% focal change and a 25%
  RMS rise) apply only to such estimated-focal sensors; calibrated sensors keep
  the original 30% and 5% guards. On an 18 MP block seeded at 1.2 times the long
  edge the refined focal converged to the lens's true focal and the georeferencing
  RMS dropped from tens of metres to under a metre.
- **Alignment starts from the largest connected block of cameras.** The
  incremental solver only reaches the cameras connected to its initial pair, and
  it used to pick that pair by match count alone, so a small, tightly matched
  cluster could win over the block it was not part of (a 100-photograph subset of
  a drone block registered 5 cameras where the largest connected block holds 53).
  The pair is now chosen inside the connected set with the most cameras.
- **BuildOrthomosaic: a coarse seam pass with no labels falls back to fine
  rectification.** Label-first chooses seams on a stride-4 grid, then rectifies
  each camera at full resolution only near the cells it won. A camera reaching
  a window as a thin sliver can miss every coarse cell, so the coarse pass named
  no camera and the window was left empty. When the coarse pass covers no cell,
  the block now rectifies every reaching camera at full resolution, preserving
  the coverage the previous path produced.
- **Orthorectify: the stretch limit is the incidence against the surface
  normal.** A separate view-vs-vertical floor also rejected cells on steep ground
  that the camera faced squarely, where the footprint is not stretched at all.
  Grazing views are still rejected by the incidence test against the local DEM
  normal (cosine at least 0.25, a footprint stretched no more than 4x).
