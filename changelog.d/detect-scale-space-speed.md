Changed

- **Feature detection: faster scale-space build.** The Gaussian pyramid blur
  now works on whole rows with vector instructions (AVX2 on x86-64, chosen at
  run time from the CPU; the compiler's vectoriser elsewhere), reuses the
  first level of each octave without copying it and walks the difference
  images and the octave downsample through plain row pointers. Every pyramid
  level, keypoint and descriptor is bit-for-bit unchanged.
