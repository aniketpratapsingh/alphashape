Fixed

- **AlignCameras: by-reference start and component persistence.** Camera
  components recorded by a hierarchical alignment are now saved with the
  project (older projects load with none). A by-reference alignment no longer
  seeds a nadir rotation guess, which never converged on a block that is not
  shot straight down; without measured attitudes it carries the rotations of an
  ordinary solve into the reference frame and refines from there, and it
  records `align/by_reference_start` (`used` or `fallback`) in the chunk meta.
  Default alignment output is unchanged.
