Added

- **BuildDepthMaps: tiled search and on-disk depth maps for large projects.**
  Depth maps no longer have to fit in memory. `depth_storage` (`auto`, `memory`
  or `disk`) chooses where the finished set lives: with `auto` (the default) a
  set estimated at more than a quarter of the memory limit is written, tile by
  tile, to an on-disk store under the project's scratch area, and everything
  that reads depth maps (point cloud, DEM, orthomosaic, project save) reads it
  from there. `tile_size` (default 512) is the edge of the tiles a map is stored
  in and, on disk or when set explicitly, searched in: a tiled search holds one
  tile and its border at a time, draws each pixel's random hypotheses from the
  pixel's position in the whole map, and agrees with the whole-map search to
  within the search's own noise. A cancelled run keeps the finished maps in the
  store and the next run resumes from them. Small projects keep searching whole
  maps in memory and are unchanged.

Changed

- **BuildDepthMaps: images are decoded already reduced.** The working-resolution
  luminance is read straight from the file at the requested downscale, so the
  full-resolution colour frame is never held. The result is bit-identical to the
  previous decode-then-box-reduce path.
- **BuildModel: TV-L1 fusion accepts an on-disk depth-map set.** The maps are
  read into memory for the fusion under a reservation from the memory budget; a
  set that does not fit is refused with the size needed and the alternatives
  (`depth_storage` "memory" with a larger limit, a point cloud source or a height
  field), instead of the previous blanket refusal.
