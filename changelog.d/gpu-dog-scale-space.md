Added

- **GPU feature detection (opt-in).** The Gaussian pyramid and the
  difference-of-Gaussians levels can be built on the GPU, one octave at a time,
  for images up to 24 megapixels. It is off by default: the device result is
  within float tolerance of the CPU build but not bit-identical, so keypoints
  could differ between machines with and without a GPU. Set
  `ALPHASHAPE_GPU_DOG=1` (or `DogParams::use_gpu`) to enable it. A device
  failure falls back to the CPU build and is counted and logged.
