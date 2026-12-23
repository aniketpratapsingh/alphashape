Fixed

- **AddPhotos: focal length from a camera sensor-width table when EXIF carries
  only the focal length in millimetres.** A compact camera can write
  `FocalLength` but neither `FocalPlaneXResolution`/`ResolutionUnit` nor
  `FocalLengthIn35mmFilm` (a Sony DSC-WX220 does). AddPhotos then fell back to
  1.2 times the long edge, 5875 px for a 4896-pixel frame where the lens is
  about 3530 px, and a single flight line of such photographs starved during
  alignment. A built-in table of published sensor widths now converts the EXIF
  focal length to pixels for listed models; the result is still flagged as an
  estimated focal so alignment may refine it, and unlisted models keep the
  fallback unchanged. Cameras with focal-plane resolution or a 35 mm equivalent
  tag keep their existing routes.
- **Scale validation: `select` input chooses how `max_images` picks
  photographs.** `nearest` (the default) takes the N nearest the first
  photograph by GPS, a compact patch; `first` takes the first N in filename
  order, one flight line of the block. `fetch_images.py` accepts
  `--selection nearest|first`.
