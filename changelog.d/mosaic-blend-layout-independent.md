Fixed

- **BuildOrthomosaic: mosaic blending no longer depends on the block layout.**
  The blend's pyramid planes were not a multiple of 2^levels wide or tall, so
  the expand step between levels drifted by a fraction of a coarse cell that
  depended on the plane's own size. The same cell then came out differently in
  a whole grid and in a block window of it (about half of the covered pixels,
  by up to 6 grey levels, spread evenly rather than at block borders), so the
  result changed with the memory budget. The planes are now padded to a
  multiple of 2^levels, and no further, so a window at the output border
  clamps at the same coarse cell the whole grid does, and the output is
  identical for any block layout. A mosaic whose size is not a multiple of
  2^levels therefore differs slightly from earlier releases (it is the drift
  that is gone).
