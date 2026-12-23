Changed

- **BuildDepthMaps: whole-map depth searches on disk-stored sets.** A depth map
  is now searched in tiles only when `tile_size` is set explicitly or when its
  whole-map working set (reference and neighbour images plus the search's
  hypothesis buffers) does not fit its share of the memory budget. A set written
  to an on-disk store whose maps fit is searched whole in memory and then written
  to the store tile by tile, bit-identical to the in-memory path and faster on
  large blocks.
