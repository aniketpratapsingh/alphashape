Fixed

- **AddPhotos: focal length from a camera sensor-width table when EXIF carries
  only the focal length in millimetres.** A compact camera can write
  `FocalLength` but neither `FocalPlaneXResolution`/`ResolutionUnit` nor
  `FocalLengthIn35mmFilm` (a Sony DSC-WX220 does). AddPhotos then fell back to
  1.2 times the long edge, 5875 px for a 4896-pixel frame where the lens is
  about 3530 px. A built-in table of published sensor widths now converts the
  EXIF focal length to pixels for listed models; the result is still flagged as
  an estimated focal so alignment may refine it, and unlisted models keep the
  fallback unchanged. Cameras with focal-plane resolution or a 35 mm equivalent
  tag keep their existing routes.
- **MatchPhotos: a sparse estimated-lens block re-verifies its pairs at a 4 px
  epipolar cap.** The fundamental-matrix check for a guessed lens used 0.004 rad
  times the focal: 2 px at a 500 px focal, but 14 px at an 18 MP frame's
  3531 px focal. The fundamental matrix absorbs the focal, so its residual does
  not grow with the focal; the loose threshold admitted weak pairs whose noisy
  matches then starved incremental alignment on a sparse block. When fewer than
  four pairs verify per estimated camera, the estimated-lens pairs are
  re-verified at the 4 px cap; a dense block keeps the angular threshold.
- **AlignCameras: sparse blocks use the estimated-lens protections.** A block
  with fewer than four verified pairs per camera cannot tolerate a guessed lens
  held until ten cameras or a bad observation left in a track. On such a block
  an estimated lens is freed from three registered cameras, and the outlier
  observations of a newly resected camera are removed from their tracks so the
  point filter does not discard the whole track the next camera needs. A dense
  block keeps the ten-camera gate and the historical track policy; calibrated
  sensors keep both everywhere.
- **Scale validation: `select` input chooses how `max_images` picks
  photographs.** `nearest` (the default) takes the N nearest the first
  photograph by GPS, a compact patch; `first` takes the first N in filename
  order, one flight line of the block. `fetch_images.py` accepts
  `--selection nearest|first`.
