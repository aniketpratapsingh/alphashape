Fixed

- **BuildDepthMaps: the disk-backed depth-map filter keeps its neighbourhood
  tiles cached.** The cross-view filter reads each reference map against its
  neighbour maps from the on-disk store, but the store's decoded-tile cache was
  capped at 16 MiB, which held fewer tiles than the neighbourhood touches at
  the default tile size. With four worker threads the cache thrashed and a
  1224 x 918 map at downscale 4 took hours to filter. The raw store now uses a
  512 MiB cache (the store's cache cap may be raised as well as lowered), so
  the filter reads its neighbourhood from memory and finishes in seconds.
