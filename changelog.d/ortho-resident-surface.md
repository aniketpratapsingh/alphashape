Changed

- **BuildOrthomosaic: a colour-corrected ortho no longer holds the DEM for the whole run.**
  With the default affine (or the gain) colour model, a store-backed DEM was
  materialised, copied into the run's surface and kept, together with the
  max-height pyramid built from it (about 2.3x the DEM, 686 MB for a
  10984 x 6700 DEM), from the first block to the last. The colour model, which
  needs random access to the DEM, now works on a temporary whole copy that is freed
  before the first block, and the blocks read DEM windows exactly as an ortho
  without a colour model does; the product is byte-identical. The block plan
  charges the surface a run keeps resident, and the transient copy of the colour
  pass, so the predicted peak and the block size account for them.
- **BuildOrthomosaic: faster rectification and block set-up.** The rectifier hands
  rows to threads dynamically (a camera's tile has many cheap off-image rows and
  many expensive covered ones, which a static split left unbalanced), reads the
  four bilinear taps of a colour sample once for its three channels, and the
  plane-to-local node map of each block is computed by all threads. Every output
  byte is unchanged.
