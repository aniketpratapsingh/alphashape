Added

- **BuildDepthMaps: spatial neighbour prefilter for large blocks.** Choosing each
  camera's neighbours used to score every pair of cameras that share a tie point,
  which grows with the square of the number of cameras seeing each point. With
  `spatial_prefilter` on, each reference camera first takes the `candidate_pool`
  (default 30) cameras closest to it, measured by centre distance relative to the
  capture distance and the angle between the viewing directions, and only those are
  scored by shared tie points. The default `auto` turns it on above 200 aligned
  cameras, so smaller projects pick exactly the neighbours they always did; `on`
  and `off` force the choice. With it on, a tiled search also drops, tile by tile,
  the neighbours that cannot see the tile (falling back to the camera's full set
  when fewer than two can).
