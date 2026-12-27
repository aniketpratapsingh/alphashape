Fixed

- **AddPhotos: focal length from a camera sensor-width table when EXIF carries
  only the focal length in millimetres.** A compact camera can write
  `FocalLength` but neither `FocalPlaneXResolution`/`ResolutionUnit` nor
  `FocalLengthIn35mmFilm` (a Sony DSC-WX220 does). AddPhotos then fell back to
  1.2 times the long edge, 5875 px for a 4896-pixel frame where the lens is
  about 3530 px. A built-in table of published sensor widths now converts the
  EXIF focal length to pixels for listed models; the result is still flagged as
  an estimated focal so alignment may refine it, and unlisted models keep the
  fallback unchanged. The table width is the sensor's long side, so a
  portrait-stored frame divides by `max(width, height)`. Cameras with
  focal-plane resolution or a 35 mm equivalent tag keep their existing routes.
- **MatchPhotos: the estimated-lens epipolar threshold is a pixel value tied to
  image size, not the focal estimate.** The fundamental-matrix check for a
  guessed lens used 0.004 rad times the focal. The fallback focal was 1.2 times
  the longer side, so the effective tolerance was 0.0048 times the longer side
  (23.5 px on a 4896 px frame); correcting the sensor prior to 3531 px silently
  shrank it to 14.1 px and cost seven cameras on the full block. The threshold
  is now 0.0040 times the frame's longer side (19.6 px), chosen by measuring
  the 524-photo block and 60-photo strip: 0.0048 gave 502/524, 0.0040 gave
  507/524, 0.0035 gave 501/524 and 0.0029 gave 500/524, with every strip run
  at 45/60.
- **One shared sparse-block predicate for MatchPhotos and AlignCameras.** A
  block is sparse when the mean number of verified pairs incident to each
  estimated-lens camera is below eight (each pair touches two cameras, so
  "fewer than four pairs per camera" is eight pair incidences per camera).
  MatchPhotos uses it to re-verify estimated-lens pairs at the tight 4 px cap
  without keeping a copy of every pair's putative matches (the sparse branch
  recomputes them deterministically, saving peak memory on dense blocks), and
  the incremental builder uses the same function for early self-calibration and
  resected-camera outlier removal.
- **AlignCameras: sparse blocks use the estimated-lens protections.** A block
  with fewer than eight verified pair incidences per estimated camera cannot
  tolerate a guessed lens held until ten cameras or a bad observation left in a
  track. On such a block an estimated lens is freed from three registered
  cameras, and the outlier observations of a newly resected camera are removed
  from the in-memory tracks for that run so the point filter does not discard
  the whole track the next camera needs (the chunk's tie points are unchanged).
  A dense block keeps the ten-camera gate and the historical track policy;
  calibrated sensors keep both everywhere.
- **Scale validation: `select` input chooses how `max_images` picks
  photographs.** `nearest` (the default) takes the N nearest the first
  photograph by GPS, a compact patch; `first` takes the first N in filename
  order, one flight line of the block. `fetch_images.py` accepts
  `--selection nearest|first`.
