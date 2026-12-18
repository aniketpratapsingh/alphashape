Fixed

- **MatchPhotos: pair verification is independent of the lens seed.** A pair is
  now checked with a fundamental matrix on the pixel coordinates, using an
  angular epipolar threshold (0.004 rad, about 2 px at a 500 px focal) instead
  of an essential matrix with a fixed 2 px threshold. With an unknown lens seeded
  from the fallback focal, the essential residual grows with the pair's relative
  rotation and good matches were rejected on 18 MP frames.
