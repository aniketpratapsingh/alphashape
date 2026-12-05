Added

- **GPU feature detection.** The Gaussian pyramid and the difference-of-Gaussians
  levels are now built on the GPU, one octave at a time, when a device is
  available and the image is at most 24 megapixels. Extremum search, refinement
  and orientation stay on the CPU and produce the same keypoints. A device
  failure falls back to the CPU build and is counted and logged.
