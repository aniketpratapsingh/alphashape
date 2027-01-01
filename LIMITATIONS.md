# Known limitations

## Resuming interrupted builds (`resume`)

`BuildDepthMaps`, `BuildModel`, `BuildDem` and `BuildOrthomosaic` take a `resume`
parameter (default off). With it on, the task keeps its progress in a folder under
the project's scratch directory (the system temporary directory for an unsaved
project) named `resume-<task>-c<chunk id>-<settings hash>` (an unsaved project's
folder also carries the process id, so only that session finds it; save the project
to resume it after a restart), with a `progress.json` listing the finished units. A
cancelled run flushes the file and keeps the folder; a run killed outright keeps
what the last write recorded. A later run with the same settings on the same inputs
picks the folder up, also after the application was restarted, and skips the
finished units. Different settings select a different folder; the old folder stays
until the stale-scratch sweep removes it. If the inputs (camera poses, sensors, the
input files, the assets the task reads, shapes in the layer the task uses) changed
or the file is damaged, the checkpoint is rejected with a logged warning and the
run starts clean in that folder. A successful run removes the progress file and,
for `BuildDepthMaps` and `BuildModel`, the folder; a DEM's or orthomosaic's folder
stays as the product's own store, without the file. With `resume` off nothing is
written and nothing is polled: output and timing are as before. Resumed output is
byte-identical to an uninterrupted run (tested for every task below).

Granularity per task:

- **`BuildDepthMaps`: one camera.** It reuses the mechanism that already kept the
  finished maps after a cancel (the partial depth-map set in the chunk, matched by
  each map's fingerprint); `resume` forces `reuse_depth` on and records every finished
  camera in the progress file. A resumed run searches only the cameras that were not
  finished. The finished maps live in the chunk, so the project has to be saved to
  carry them across an application restart.
- **`BuildModel`, out-of-core path: one phase, then one block of 32 sweeps.** The
  histogram volume and the solver-state volume are kept on disk until the surface is
  extracted. A resumed run skips the histogram if it finished, skips the initial field
  if it finished, and continues the sweeps from the last recorded count (a cancel
  stops between two sweeps, so the count is exact). A process killed inside a sweep
  leaves the state half updated; the progress file notes that and the sweeps restart
  from the kept histogram. Extraction and decimation are not resumable (they repeat).
  The histogram volume is kept while the sweeps run, so a resumable run uses more
  scratch space than a plain one. The in-memory path starts over.
- **`BuildDem`, out-of-core path: one tile of the aggregation and of the hole fill.**
  The samples are gathered again; aggregation of the tiles still to be filled is repeated
  from them, and filled tiles are read from the stores. The wide-hole fill and the
  smoothing rewrite the stores in place and run to the end once begun: a cancel is taken
  between tiles of the first two passes and not after, and a process killed inside the
  later passes restarts the build from the first tile. The in-memory path starts over.
- **`BuildOrthomosaic`, out-of-core path: one block.** The seam labels are saved
  every 32 blocks and when the run is cancelled; the output store keeps the blocks
  already written. A run killed while a block was being written, or inside the final
  hole fill, restarts from the first block. A cancel also now ends such a job as
  Cancelled rather than Failed. The in-memory path starts over.

The folder of an interrupted run is exempt from the startup sweep of stale scratch
while its progress file is younger than seven days; after that it is removed like any
other stale tree. "Clear scratch" in the preferences ignores the seven-day keep time
and removes such a folder with the other stale trees.

In the Queue dock a cancelled job whose task takes `resume` shows **Resume** when its
checkpoint folder exists, which queues it again with the same settings and `resume`
on. A failed job keeps **Retry** and is not resumed.

## Out-of-core DEM build (`BuildDem` `out_of_core`)

`BuildDem` can build a DEM larger than the memory budget by writing tiles to a
scratch store instead of whole-grid buffers (`out_of_core = "on"`, or `"auto"`
when the estimated working set exceeds 25% of the budget). The store-backed path
reproduces the in-memory product -- the same valid/nodata coverage, the same
support mask, the same confidence normalisation, `cell_spread_max` and
`refine_edges` -- and differs only where a whole-grid operator is approximated
by a tiled one:

- **TGV smoothing runs per window.** With `tgv_tiled` on, the store path follows
  the in-memory tiled solver window for window (the same partition, overlap
  ramps, warm start and blend), reading each window from the stores and blending
  into a scratch accumulation store, so the two agree within 1e-3 of the height
  range on at least 99.9% of the cells outside holes filled by the coarse pass
  (measured: 100%, worst 0); inside those holes the deviation is the coarse
  fill's, below. With `tgv_tiled` off, the in-memory path
  solves the whole grid at once while the store path solves windows of at most 256
  cells (plus overlap) seeded from a coarse whole-grid solve of at most 128k cells; the two agree within 1e-2 of the range
  on about 97% of cells, the remainder being the seam band.
- **Memory.** Per-cell confidence and the measured / repaired bits live in
  scratch stores, medians are streamed from them, and the measured hull is kept
  as per-row extremes. The remaining whole-grid buffers are one byte per cell:
  the fill region (interpolation `enabled`), the support mask the `Elevation`
  carries, and, for the explicit `refine_edges` pass only, a float copy of the
  grid.
- **Hole filling runs per tile with a halo, then a coarse pass for large holes.**
  A hole near a tile border sees the data across it through a halo of
  min(tile, 128) cells. Each tile's window uses only MEASURED cells as data:
  the distance transform and interpolation ignore values an earlier tile wrote
  into the halo. A filled cell whose nearest measured cell inside its
  window is farther than that halo is left for the coarse pass rather than
  filled from a partial rim, so a hole wider than the tile plus the halo goes
  entirely to the coarse pass. That pass builds a coarse copy of the whole grid
  from the MEASURED cells alone, averaging at least 2x2 fine cells per coarse
  cell (more on very large grids, keeping the coarse grid at most 512x512
  cells), fills the remaining holes there and upsamples the result into the
  still-nodata fine cells. It is a close approximation of the in-memory
  whole-grid fill, not identical: a very large gap is filled from the coarse
  grid's nearest data rather than the fine grid's, so its surface can differ by
  about 2% of the height range at worst (measured worst 1.03% on the
  large-hole test scene).
- **`refine_edges` needs the whole grid.** The step-edge pass region-grows
  aligned gradient evidence and fits one line per segment across the whole grid,
  so it cannot run per tile without breaking segments at tile borders. Under
  `out_of_core = "auto"` the store path therefore steps aside and the in-memory
  path runs (logged), which applies the refinement exactly as before. An explicit
  `out_of_core = "on"` still runs the store path and applies the refinement by
  materialising the grid for that one pass, then dropping the buffer.

A DEM that fits in memory is unaffected: `out_of_core = "auto"` keeps the
in-memory path, whose output is byte-identical to before. Loading a saved DEM
whose height payload is at least the project stream threshold (256 MiB by
default) streams it into a store too; a smaller one loads into memory.

## Out-of-core orthomosaic (`BuildOrthomosaic` `out_of_core`)

`out_of_core = "on"` (or `"auto"` when the whole-grid working set exceeds 25% of
the memory budget) keeps the assembled RGBA in an on-disk tiled store. The block
loop, seam pinning and blend are the existing blocked build; only the sink
changes. The store-backed product is byte-identical to the in-memory blocked
build at the same block size (asserted in `OrthoTiled.TiledMatchesWhole`). When
the grid fits the budget and the plan would run one piece, a store-backed run
uses the largest power-of-two block side that fits its estimate (up to 4096,
which is one block over the grid and equals the whole-grid output) unless
`band_rows` is set explicitly to a non-zero side. The output store's tile edge is
chosen as the largest multiple-of-16 divisor of the block side up to 512, so a
block writes whole tiles without a tile read-modify-write.

- **Mosaic blending with more than one block differs from a single whole-grid
  blend.** This is a property of the existing blocked path, not of the store.
  Measured on the 800x600 test scene (12 nadir cameras, 192-cell blocks): labels
  and valid coverage are identical, 89.5% of pixels are within 1 level of the
  whole-grid run, and the worst difference is 6 levels. One block over the grid
  and the `average` blend are byte-identical to the whole grid.
- **Memory.** A store-backed run plans against the normal budget share. Beyond
  the per-stage window model it charges the cameras' summed footprints clipped
  to the busiest window with about 30 B per footprint cell
  (`kStoreBytesPerCameraWindowCell`) and a fixed 112 MiB for the store cache and
  staging, and plans to 90% of the budget (the model's measured run-to-run error
  is about 5%). Using the clipped footprint area rather than every reaching
  camera times the whole window is the same charge when the cameras cover the
  window (the calibration scene) and avoids forcing a sparse/high-overlap
  flight (many small footprints in one window) into needlessly tiny blocks. The
  30 B is a calibration:
  on the 8200x8200, 16-camera build (window reached by up to 6 cameras, their
  footprints covering the window) the
  window model alone ran 1.3-1.5x low. Measured on macOS CI with the plan it now picks (256-cell blocks, predicted
  423 MB): growth 384, 486 and 510 MB across identical runs (the spread is the
  runner's, not the model's), 373 MB on the same flight at 4100x4100. Earlier
  512-cell plans grew 505-520 MB. The spread tracks the OpenMP worker count (each worker keeps its own
  allocator cache), so `MemoryBounded` pins two workers and asserts the
  measured peak is within 1.25x of the plan's prediction; about 350 MB is a window-independent term
  that is not accounted for byte by byte. The term scales with the total tile
  footprint in the busiest window, not with the output size. 256-cell blocks
  are allowed for a store-backed run.
- **The hole fill runs window by window from the store.** A hole deeper than a
  window's reach is completed from a coarse level capped at about 1 M cells
  (the in-memory fill allows 16 M), so such a hole is filled from a coarser
  source. Measured on a 2700x2700 grid with a 1200x1200 hole: the same 1,441,600
  cells are filled, all within 8 levels of the in-memory fill, worst difference
  1, mean 0.16.
- **Unsupported together with the store:** `multiband` and
  `hole_fill_method = "texture"` need the whole grid; `"on"` refuses them and
  `"auto"` stays in memory.
- **Consumers that need every pixel materialise the grid** (with a logged
  warning): colourisation from the orthomosaic, pansharpening, raster
  transforms, the `ExportRaster` task's orthomosaic export, the Python `data`
  and `pixels()` accessors, the GUI preview and raster calculator.
  `ExportOrthomosaic` streams from the store in every format and with every
  option, so its memory does not grow with the orthomosaic:
  - A GeoTIFF streams whatever the layout (tiled or strips, any compression,
    alpha or RGB, `cog`, `overview_levels`, `bigtiff`, world file) and writes
    the same bytes as an in-memory orthomosaic; the Cloud-Optimized layout
    holds one band of `tile_size` rows per level and spills the reduced levels
    to scratch files next to the output.
  - An export that reprojects (`projection` / `crs` / `resolution`) produces
    its output grid one 256-row band at a time: each band takes the source
    pixels it needs from the store (in 512 x 512-pixel blocks, so a rotated
    grid does not pull in a skewed window the size of the raster) and uses the
    same per-band lattice of exact transforms as the in-memory reprojection, so
    the pixels, and the bytes of a GeoTIFF, are the same. A band costs about
    16 bytes per pixel of its width (the source pixel index of each output
    pixel plus a sort key), two bands are kept, so memory grows with the width
    of the output grid, not its area.
  - The tile formats (`gpkg`, `mbtiles`, `tiles`, `kmz`) cut the highest zoom
    one row of tiles at a time and build each coarser zoom from the finer one
    through a scratch file in the system scratch directory (about a third more
    disk than the highest zoom's raw RGBA, and the finer file is deleted as
    soon as the next is built). The tiles reach the container writer in the
    same order as before. A KMZ keeps its encoded tiles in scratch files until
    the archive is written. The pyramid still refuses a highest zoom of more
    than 2 billion cells, as the in-memory one does.
  - Still held in memory: the width of one row of tiles at the highest zoom
    (`tile_size` rows of that zoom's RGBA, so a very wide pyramid costs
    `tile_size` x width x 4 bytes), a tile pyramid on a global profile of a
    reprojected export reads the reprojection's full-width rows 512 at a time,
    and a GeoPackage or MBTiles container is a SQLite database that grows to
    the size of its tiles on disk.
  Project save streams from the store too; loading a saved orthomosaic whose RGBA
  payload is at least the project stream threshold (256 MiB by default) streams
  it into a store too, and a smaller one loads into memory.
- **A store-backed DEM is read window by window, with exceptions.** The build
  streams the store for the height range, the 99th-percentile height and the
  median height, measures the automatic cell through a 16 MiB tile cache, and
  reads for each block the DEM window the block's rays can touch: the block's
  window (margin included) grown by how far an occlusion march toward each of its
  cameras can travel, plus four DEM cells. The march covers at most the fraction
  `(highest + tolerance - lowest) / (camera height - lowest)` of the way to a
  camera that flies above the DEM's highest point, so a nadir flight over modest
  relief adds a few cells, while a camera at or below the DEM's highest point adds
  the whole distance to it. Each window gets its own occlusion pyramid. Window
  grids are shifted onto the window origin, so a sample's cell coordinates can
  differ from the whole raster's in the last bit of a double; the test scene
  (dyadic cell and origin) is byte-identical, and a real DEM can only differ where
  a colour sits within about 1e-12 pixels of a rounding boundary. Outside this
  build, the consumers that need the whole grid under *Store-backed DEM
  consumers* still materialise the DEM (with the logged warning); within the
  build those are reprojecting the DEM into another CRS, `surface_data` of
  `model` or `point_cloud`, `color_correction` of `gain` or `affine` (the
  estimators rectify the whole grid at a coarse step), `roof_edge_interpolation`
  and `seam_roof_edges`.

## Out-of-core point cloud (`BuildPointCloud` `out_of_core`)

`out_of_core = "on"` (or `"auto"` when the estimated point data exceeds 25% of the
memory budget) fuses the depth maps into an on-disk `PointCloudStore` instead of
one in-memory cloud. `auto` estimates 240 bytes per depth pixel (the voxel grid
entry plus the result point, one point per pixel at worst) and keeps the
in-memory path when the budget is unlimited or the estimate is below a quarter of
it, so a cloud that fits is byte-identical to before.

- **The store holds the same cloud.** Samples are back-projected band by band,
  keyed by the same voxel cell as the in-memory decimation and spooled to an
  external sort that keeps them in the order the in-memory fusion accumulates
  them; each cell is then reduced with the same arithmetic. The points,
  attributes and order are equal, not merely close (asserted with `==` in
  `PointCloudStore.MatchesInMemoryFusion`).
- **Disk cost.** The sort spools every back-projected sample before decimation, 80
  bytes each, plus the 96-byte records of the result. A run over N depth pixels
  can write up to about 80 N bytes of scratch (deleted when the fusion ends).
- **Record layout.** 96 bytes: a 24-byte cell key, then position, normal, colour,
  confidence, class, selection flag, source camera and the ten LAS-only
  attributes. A store carries only the attribute blocks the cloud has. Files are
  little-endian and not portable to big-endian hosts. A point cloud file saved
  in a project (APC1/APC2) does not carry the LAS-only attributes, so a project
  save and reload drops them for a store-backed cloud exactly as it does for an
  in-memory one.
- **`uniform_sampling` needs the whole cloud.** `"on"` refuses it and `"auto"`
  stays in memory.
- **Memory.** The sort run is an eighth of the budget, the sample bands a sixteenth (measured: 6.1 M points under a 512 MiB budget grew the resident set by 418 MB with a quarter-budget run, in 7.6 s);
  the depth map and, with `point_colors`, the photograph being read are held whole
  (one map and one photograph at a time).
- **The automatic voxel size** is the median pixel footprint, found with two
  histogram passes over the depth buffers, so it equals the in-memory value
  without holding the footprints.

Consumers of a store-backed cloud:

- **Streamed (never resident):** `ExportPointCloud` to PLY and LAS/LAZ (a first
  pass finds the bounds the LAS scale and offset resolve from), project save (one
  pass per attribute block, byte-identical to the in-memory encoding), project
  load (a cloud file at or above the streaming threshold loads into a store in
  insertion order), and the Python `Chunk.point_cloud_chunks(max_points)`
  iterator.
- **Materialised with a logged warning:** everything that reads the vectors
  through `Chunk::point_cloud()`: the const accessor caches one materialisation,
  the mutable accessor converts the asset to an in-memory cloud first. This covers
  point cleaning, filtering, selection, normals, smoothing, colourisation,
  classification (ground, overlap, points), meshing from the cloud, DEM and
  orthomosaic from the cloud, marker refinement, merge and split, the point-cloud
  undo commands, the Python `point_cloud` property, and the GUI viewer and brush
  (no decimated preview yet). None of these is converted to `foreach_chunk` in
  this change; each loads the cloud it works on.
- **Equality** of two clouds, where either is store-backed, materialises both.

## Out-of-core texture baking (`BuildTexture` `out_of_core`)

`out_of_core = "on"` (or `"auto"` when one page's in-memory bake would take more
than 25% of the memory budget: about 64 bytes per texel, so a 4096 x 4096 page is
1 GiB and `auto` switches on at a 4 GiB budget) bakes each diffuse page tile by
tile into an on-disk page store (`bake_tile`, default 1024 texels). The per-texel
colour code is the single-pass baker's, called over a window instead of the page.
A bake that fits keeps the in-memory, byte-identical path.

- **Halo.** A tile is baked over the tile grown by `fill passes + dilation_px`
  texels (plus 3 when `sharpening` is on), then cropped. The hole fill runs 32
  Jacobi passes in the window; errors from the window's cut edge travel inward
  one texel per pass, so the tile itself is exact. A tile whose hole fill leaves
  chart texels uncoloured is repeated with twice the passes, up to 256. A chart
  hole deeper than 256 texels from any coloured texel stays partly empty in the
  tiled page, where the single-pass fill would still reach it.
- **Not tiled: natural blending** (the multi-band blend is page-wide): `"on"`
  refuses it and `"auto"` stays in memory. **Multispectral** textures, the
  normal, occlusion and displacement maps, texture transfer and `ImportTexture`
  always work in memory; `out_of_core` does not apply to them.
- **The GPU bake is not used** by the tiled path (it needs the whole page on the
  device); the CPU code runs.
- **Per-face views** are written to a table in the scratch tree
  (`face_views.bin`, one `{camera id, score}` record per face plus the visible
  list) and read per tile. The view selection itself (`select_face_views`) still
  builds the whole per-face assignment in memory before the table is written, so
  its peak is unchanged; the table lets the baker release it before the tiles.
- **Memory.** Each tile reserves its window (about 45 bytes per texel, 93 with
  sharpening) from the budget. The photographs stay resident for the bake, as in
  the in-memory path.
- **Consumers.** `ExportTexture` and the project save compose one page at a time
  (page-sized, with the usual page-sized encode), never every page at once; the
  OBJ/model export composes the pages it writes. Everything that reads
  `Chunk::model_textures()` (the GUI viewport and texture tools, the Python
  `model_texture` / `texture_pages`, `ResizeTexture`, `RemoveLighting`,
  `RenderImages`, `ImportTexture`, the XML v1 loader) composes every disk-backed
  page into memory first, with a logged warning, and the model then holds
  in-memory pages. Opening a project loads pages into memory; a saved page is not
  turned back into a store on load. The GUI uploads a composed page; it does not
  upload per tile.

## Store-backed DEM consumers

A store-backed DEM keeps its heights on disk and exposes
`Elevation::read_window()` for windowed reads. `BuildOrthomosaic` reads it window
by window (see above), project save streams it tile by tile, and loading a saved
DEM whose height payload is at least the project stream threshold streams it into
a store. Other consumers that need the whole grid materialise it on demand
(`Elevation::full_raster()` / `materialise()`), which logs a warning with the
size and defeats the out-of-core saving for that call: these are `ExportDem`
(including its palette and reprojection paths), the whole-grid DEM queries
(`slope_aspect`, `pick_point`, `volume`, `statistics`) and palette render,
`TransformRaster`, reprojecting the DEM into another CRS, `surface_data`
of `model` or `point_cloud`, `color_correction` of `gain` or `affine`, and
`roof_edge_interpolation` / `seam_roof_edges`. The point height query
(`elevation::altitude()`, used by the Python `Elevation.height_at()` and
`profile()`) reads only the 2x2 window around the point through the store, and
the Python `Elevation.data` and `heights()` read the full extent through the
store into the returned array (with the same logged warning, without keeping a
cache). A DEM edit materialises the DEM
into memory first (`Elevation::ensure_in_memory()`), so an edit on a store-backed
DEM loads the whole grid, and comparing two DEMs where either is store-backed
materialises both.


## Scale validation

The out-of-core pipeline is exercised by a dataset-gated scale run on a
524-photograph, 18 MP block; the harness, budgets and workflow are in
`engine/docs/scale-validation.md`. Measured stage peaks (workflow run
51938347877, depth stage run as five chained links): align 3.5 GB (507 of 524
photographs registered), depth maps 1.6 GB (505 maps), point cloud 2.9 GB
(82.5 million points), mesh 1.0 GB (322,037 faces). Run against that project,
the DEM stage peaked at 593 MB (budget 1.5 GB, run 52180559833) and the
orthomosaic stage at 1.6 GB (budget 2 GB, run 52297643636), so every stage is
within its budget on the full block. The depth stage needs several chained
jobs (about 24 h in total) because one job is limited to 6 h.

## Reproducibility across machines

Results are bit-reproducible on the same machine and CPU model: running the same
project twice, or with a different number of threads, gives byte-identical depth
maps, point clouds and exports. `BuildDepthMaps` and `BuildPointCloud` are tested
for this at 1, 2 and the full thread count, with a repeat.

They are not guaranteed to be bit-identical between different CPU models. The fixture
photo set (18 photographs, default pipeline) gave two different exported point
clouds on GitHub's runners, and which one depended only on the CPU model of the
runner (older AMD EPYC parts gave one, newer AMD and Intel parts the other). Both
clouds have the same number of points, the same per-camera depth-map statistics and
the same registered-camera count; the coordinates differ in the last bits. The cause
is numeric code whose instruction selection depends on the CPU, so the low bits of
some floating-point results differ. It is not the linear-algebra library (the
runners use the reference BLAS, and pinning its core type changed nothing), and it
is not thread scheduling. The exact function has not been identified.

To compare two runs of the product, compare them on the same CPU model; the fixture
report prints the CPU model next to the product hashes for that reason.
