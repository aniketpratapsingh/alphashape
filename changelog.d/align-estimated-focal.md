Fixed

- **AlignCameras: an unknown lens is self-calibrated during alignment.** AddPhotos
  marks the cameras of a sensor whose focal came from the unknown-lens fallback; AlignCameras
  refines that sensor's calibration during alignment even with `fit_intrinsics`
  off (calibrated sensors stay fixed). On an 18 MP block seeded at 1.2 times the
  long edge the refined focal converged to the lens's true focal and the
  georeferencing RMS dropped from tens of metres to under a metre.
