Fixed

- **MatchPhotos: pair verification for an unknown lens.** When a sensor's focal
  came from the AddPhotos fallback, pairs on it are checked with a fundamental
  matrix on the pixel coordinates and an angular epipolar threshold (0.004 rad,
  about 2 px at a 500 px focal) instead of an essential matrix with a fixed 2 px
  threshold. With a guessed focal the essential residual grows with the pair's
  relative rotation and good matches were rejected on 18 MP frames. Calibrated
  sensors keep the essential-matrix check unchanged.
