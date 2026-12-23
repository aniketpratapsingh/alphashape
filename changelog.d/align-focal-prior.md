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
- **MatchPhotos: the estimated-lens epipolar threshold is capped at 4 px for
  far pairs.** The fundamental-matrix check for a guessed lens used 0.004 rad
  times the focal: 2 px at a 500 px focal, but 14 px at an 18 MP frame's
  3531 px focal. The fundamental matrix absorbs the focal, so its residual does
  not grow with the focal; the loose threshold admitted false long-baseline
  pairs whose tracks then starved incremental alignment on a single flight
  line. A pair whose reference cameras are more than 4.5 median
  consecutive-camera spacings apart is verified at no more than 4 px; local
  pairs keep the angular threshold, and pairs without references keep it too.
- **AlignCameras: an estimated lens is freed from three registered cameras.**
  The ten-camera self-calibration gate could not be reached on a single flight
  line whose chain starved first; a guessed focal is now refined from three
  cameras instead. Calibrated sensors keep the ten-camera gate.
- **AlignCameras: outlier observations of a resected estimated-lens camera are
  dropped.** One bad observation made the point filter discard the whole track
  that the next camera needed to resect. The outliers are removed from their
  tracks when the camera is accepted, so the valid observations survive.
  Calibrated sensors keep the historical resection behaviour.
- **Scale validation: `select` input chooses how `max_images` picks
  photographs.** `nearest` (the default) takes the N nearest the first
  photograph by GPS, a compact patch; `first` takes the first N in filename
  order, one flight line of the block. `fetch_images.py` accepts
  `--selection nearest|first`.
