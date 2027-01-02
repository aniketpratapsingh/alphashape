# Changelog

All notable changes to alphashape are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.10.1] - 2027-01-02

### Added

- **User manual and landing page.** A documentation site built with MkDocs and the Material
  theme (`mkdocs.yml`, `docs/`, pinned in `docs/requirements.txt`) and published to GitHub
  Pages by the new `docs.yml` workflow: installing on each operating system, a first project in
  the app and on the command line, one page per processing stage, the command-line and Python
  references, and the existing engine guides, limitations and changelog. Its screenshots are
  rendered in CI by the new opt-in `DocsScreenshots` GUI test (it does nothing unless
  `ALPHASHAPE_DOCS_SCREENSHOT_DIR` is set). `release.yml` and `preview.yml` now wait for a strict
  manual build and link check (`docs-build.yml`) before publishing.

- **Python wheels on PyPI.** `pip install alphashape-photogrammetry` installs the
  `alphashape` module (import name unchanged) as a prebuilt wheel for CPython
  3.10 to 3.13 on Linux x86-64, macOS arm64 and Windows x86-64, with its native
  libraries and PROJ's database bundled. The wheels run every task on the CPU.
  They are built and published by a new opt-in workflow, `wheels.yml`; the
  release downloads are unchanged.

- **Documentation: landing page and search metadata.** The site root is now a landing page
  (downloads per system, a showcase of real engine output, how it works, features, FAQ and a
  support link); the manual overview moved to Documentation. Every page has a description,
  the site has Open Graph and Twitter cards, `SoftwareApplication` and `FAQPage` structured
  data, `robots.txt`, a sitemap, `llms.txt` and `llms-full.txt`. The opt-in "Docs showcase"
  workflow renders the showcase images from a released build.

### Fixed

- **BuildOrthomosaic keeps full resolution on low-memory machines.** On macOS the available
  memory now counts what the system can reclaim (free pages plus the inactive queue or the file
  cache and purgeable pages, and never less than the kernel's own free percentage), instead of
  only free pages plus the file cache; a 16 GB machine reported as half free by the system no
  longer looks like it has under 3 GB. Before coarsening the output cell, the planner now tries
  128- and 64-cell blocks and, as a last resort, charges the rectified tiles at what the
  label-first path actually holds, so a block with many overlapping photographs no longer forces
  a much coarser orthomosaic. Runs that fitted before are planned exactly as before. Linux and
  Windows memory readings are unchanged.

- **GPU: crash after the GPU stops responding.** When a device-lost or fence timeout
  ended a GPU batch (seen as a SIGSEGV in MatchPhotos on a software Vulkan driver),
  the fallback unwind freed buffers and images, and then the device, while the
  driver's worker threads could still be reading them. Memory the queue is not
  confirmed to be done with is now parked until the device is idle and is left
  allocated when it never goes idle, so the CPU fallback finishes with the same
  results as a CPU-only run. The brute-force matcher no longer sends work to a
  software Vulkan driver (it runs on the same CPU, slower; on a hosted runner it
  stopped signalling fences and stalled MatchPhotos for ten minutes). The docs showcase workflow now runs the pipeline on
  the CPU and fails the job when a pipeline step fails.

- **Documentation: stale limitations and version text.** `LIMITATIONS.md` no longer
  says the window cannot place markers, import reference coordinates or choose a
  coordinate system, and the README status line no longer names an old release.

## [0.10.0] - 2027-01-01

### Changed

- **BuildDepthMaps: faster patch-match search (performance).** The per-neighbour
  correlation kernel works on four window samples at a time with AVX2 on x86-64
  and NEON on arm64 (chosen at run time from the CPU), takes the floor of a
  sample position without a library call and skips the edge clamps for samples
  whose four taps are inside the image. Every depth, normal and confidence value
  is bit-for-bit unchanged. With `ALPHASHAPE_LOG_LEVEL=debug` the task now prints
  per-stage and per-phase wall times (view selection, decode, search
  setup/init/sweeps, filter, repair).

- **Lazy project loading: per-slot decoding.** Opening a project with
  `alphashape-cli` (or `ALPHASHAPE_LAZY_LOAD=1`) no longer decodes every DEM,
  orthomosaic, dense cloud, model or depth-map set of a chunk when a command
  needs one of them. New `Chunk::elevation_slot(id)` and kin (and the
  `active_*_slot()` forms) decode just that slot; the active-asset accessors
  (`elevation()`, `point_cloud()`, `model()`, ...) and the export, DEM and
  orthomosaic tasks use them. The whole-vector accessors still decode
  everything. A store-backed depth-map set now extracts its tiles from the
  project when they are first read instead of at open (the scratch layout is
  unchanged once extracted); a save extracts the rest first. Copying a payload
  on save now cross-checks its local header against the central directory and
  verifies its CRC-32. Eager loading (the library default) is unchanged.

- **MatchPhotos: faster descriptor matching (identical results).** The
  brute-force Hamming scan now works on cache-sized blocks of train descriptors,
  runs a single chunk when it is already inside a parallel region instead of
  repeating per-thread column state, and pair batches are four per thread so the
  schedule balances uneven pairs. The sparse estimated-lens re-verification
  pass runs its pairs in parallel. Matches, inliers and registration are
  unchanged.

- **ExportOrthomosaic: reprojected and tiled exports stream from the store.**
  A store-backed orthomosaic is no longer loaded whole when the export
  reprojects (`projection`, `crs`, `resolution`) or writes `gpkg`, `mbtiles`,
  `tiles` or `kmz`. The output grid is produced a band of rows at a time from
  windows of the store, and the tile pyramids are cut a row of tiles at a time
  with the coarser zooms built through scratch files; the pixels and the
  GeoTIFF bytes are unchanged. A KMZ keeps its encoded tiles in scratch files
  until the archive is written.

- **Reproducibility is documented and tested.** Depth maps and the fused point
  cloud are bit-identical across thread counts and repeat runs on one machine; a
  new test guards this, and the quality-fixture workflow now rebuilds the cloud at
  several thread counts and fails if any export differs from the run's own.
  Results can still differ in the last bits between CPU models (see
  `LIMITATIONS.md`).

### Fixed

- **Cloud-Optimized GeoTIFF export: memory no longer grows with the raster's
  height.** The last pass of the streaming writer memory-mapped its scratch
  file, so the resident set grew by about a fifth of the raw raster while the
  tiles were copied into the output. It now reads the scratch file with plain
  reads; the output bytes are unchanged.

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

- **BuildOrthomosaic: full resolution kept under a tight memory budget.** The
  memory plan charged the colour-correction pass as if every photograph saw
  every sampled point (about 2 GB for a 214-photograph survey), which used up
  most of a small machine's budget and made the automatic resolution fall back
  to a coarser cell, or refuse the run. The charge now follows how deeply the
  photograph footprints overlap, but only for a run that the old charge would
  have coarsened or refused (a run that already fitted keeps its block layout
  exactly), so a run the tiled pipeline can build keeps the
  requested or default resolution. When the last-resort coarsening is still
  needed, the warning now names the largest part of the plan and gives the
  predicted peak and the budget.

## [0.9.0] - 2026-12-31

### Added

- **AlignCameras: re-resect or disable cameras with an outlier pose (opt-in).**
  Two new parameters, `fix_pose_outliers` and `disable_pose_outliers`, both off
  by default so default outputs are unchanged. In a small, weakly connected
  block a camera can register with a grossly wrong pose (a reference residual
  of tens of metres) and its depth map then pollutes the dense cloud. A camera
  is a pose outlier when its median reprojection error exceeds
  `max(8 px, median + 5 * 1.4826 * MAD)` of the per-camera errors (no
  reprojection action is taken when more than a quarter of the block exceeds
  it), or when the georeference screen flagged its reference and its pose is
  not supported by the images either (it reprojects over the bound, has too few
  tie points to verify, or re-resection finds a clearly better pose). A flagged
  camera whose pose reprojects well is a bad tag, not a bad pose: it is left
  as it is and logged at info level. `fix_pose_outliers` re-resects an outlier
  from its tie points triangulated from the other cameras (robust PnP, then a
  local refinement) and keeps the new pose only if the error at least halves
  and the inlier count clearly grows; `disable_pose_outliers` disables an
  outlier that was not repaired, so depth maps, the dense cloud, the mesh and
  the ortho leave it out. Tracks the camera sees are triangulated again from
  the remaining cameras. Every action is logged at warning level and recorded
  in the chunk meta as `align/pose_outlier/<label>`. Available in the CLI
  (`--set`), Python (`run_task` keywords) and the Align Cameras dialog.

- **`alphashape-cli --version` / `-V` and `alphashape.__version__`.** The CLI prints
  `alphashape-cli <version>` and exits 0 (it used to print the usage text and
  exit 64); the Python module exposes the same string as `alphashape.__version__`
  (equal to `alphashape.app.version`).

- **CLI: `ALPHASHAPE_LOG_LEVEL`.** Set it to `debug` (or `trace`) to print the
  engine's finer diagnostics. MatchPhotos now logs, at Debug level, the wall time
  of each of its stages and a split of detection (decode, scale space, extrema,
  selection, description) and of matching (descriptor matching, geometric
  verification). Unset, the output and the results are unchanged.

- **Vertical reference of DEM and LAS outputs.** `ExportDem` and
  `ExportPointCloud` (LAS/LAZ) now state which heights they hold: the vertical
  GeoKeys of the DEM GeoTIFF (4096 type, 4097 citation, 4099 units) and the LAS
  GeoKey or WKT records say "ellipsoidal (WGS 84)", or name the vertical CRS for a
  compound CRS. Pixel values, coordinates and horizontal keys are unchanged.
  `AlignCameras`, `BuildDem` and the export logs print `heights: ...`; Python
  `chunk.heights` and the GUI Properties pane show the same line.

- **Opt-in orthometric export.** `ExportDem` and `ExportPointCloud` take
  `vertical_crs` (an EPSG vertical CRS such as `EGM96`) or `geoid_grid` (a geoid
  GeoTIFF) and write `H = h - N`. A missing grid or a point outside the geoid is
  an error, never `N = 0`. See `engine/docs/vertical-heights.md`.

### Changed

- **Feature detection: faster scale-space build.** The Gaussian pyramid blur
  now works on whole rows with vector instructions (AVX2 on x86-64, chosen at
  run time from the CPU; the compiler's vectoriser elsewhere), reuses the
  first level of each octave without copying it and walks the difference
  images and the octave downsample through plain row pointers. Every pyramid
  level, keypoint and descriptor is bit-for-bit unchanged.

- **`alphashape-cli` opens and closes large projects cheaply.** The CLI now
  loads a project lazily: doc.xml and the small containers are read, while tie
  points, depth-map sets, dense clouds, meshes with their texture pages, DEMs,
  orthomosaics and tiled models stay in the project archive and are decoded the
  first time a task reads them, so every task sees identical data. A save
  writes a payload that was never read by copying its stored (compressed) bytes
  instead of decoding and re-encoding it, and the CLI no longer rewrites the
  project after a task that does not modify it (the exports): tasks report this
  through a new `read_only()` flag and `Document::revision()` tells a front end
  whether anything changed. A damaged payload is now reported when it is first
  read rather than while opening. Library callers (Python, GUI) keep the eager
  load; they opt in with `ProjectIO::set_lazy_load(true)` or
  `ALPHASHAPE_LAZY_LOAD=1`, and then must keep the project file in place while
  the document is in use.

- **Photo matching: faster descriptor matching.** The brute-force matcher
  now uses hardware popcount (AVX2 or popcnt on x86-64, NEON on arm64),
  chosen at run time from the CPU, so release binaries still run on older
  processors. The forward and cross-check searches also share one pass over
  the distance matrix instead of computing it twice. Every match list, its
  order and every tie-break are unchanged.

- **Photo matching: faster geometric verification.** The fundamental and
  essential RANSAC loops used to verify each candidate pair now stop scoring a
  hypothesis as soon as it can no longer beat the best one so far, skip the
  second-view error for points already rejected by the first, and draw samples
  without re-initialising the index table on every iteration. The chosen model,
  inlier set and iteration count for a given seed are unchanged.

- **Reference conversion from the local engineering frame.** Converting the
  references of a chunk that is not georeferenced still fails, but the message now
  says what to do: georeference the chunk first, or set the camera/marker
  reference CRS.

- **ExportOrthomosaic: streamed from a store-backed orthomosaic.** A GeoTIFF
  export of an out-of-core orthomosaic no longer loads the whole grid for the
  Cloud-Optimized layout, `cog` or `overview_levels`: the tiles and each reduced
  level are written band by band (peak memory no longer grows with the raster;
  a 21296x19705 export that peaked at 2.4 GB now stays near the build's
  footprint). The file is byte-identical to the one an in-memory orthomosaic
  writes. Overviews with the default tiled layout are now the Cloud-Optimized
  tiled layout on both paths (a store-backed export used to write them as strips
  unless `strip_height` was set). Exports that reproject and the tile formats
  still materialise the grid once.

### Fixed

- **No abort at exit when a project outlives `main()`.** The process-wide memory
  budget was an ordinary function-local static, so a document or store that was
  destroyed during static destruction (a fixture or application singleton that
  first used the budget after it was created) handed its cache permit back to a
  budget that was already gone and the process died with `mutex lock failed:
  Invalid argument` after all work had finished. The budget now lives for the
  whole process.

- **A missing geoid grid is now an error everywhere.** PROJ builds a compound
  (horizontal + vertical) pipeline without the geoid grid and then applies no
  height shift, so camera and marker references in orthometric heights (for
  example EPSG:7854 + AHD, or WGS 84 + EGM96) were silently read as ellipsoidal,
  putting a block tens of metres off. `VerticalTransform::compound`,
  `ConvertReference` and the georeference step now fail with a message naming
  the grid and how to get it; `AlignCameras` logs it as a warning and leaves the
  chunk un-georeferenced. Behaviour with the grid installed is unchanged.

- **Project open: large DEM and orthomosaic.** Loading a DEM or orthomosaic
  above the streaming threshold wrote every on-disk store tile once for each
  smaller GeoTIFF tile that overlapped it, re-encoding the same tile up to
  four times. The GeoTIFF windows are now gathered into whole store-tile rows
  and each tile is written once. The loaded pixels and every saved file are
  unchanged.

## [0.8.0] - 2026-12-29

### Added

- **BuildDem: out-of-core build.** A new `out_of_core` parameter (`auto`, `off`
  or `on`, default `auto`) builds a DEM larger than the memory budget by writing
  tiles to a scratch store instead of whole-grid buffers: aggregation, TGV
  smoothing and hole filling run tile by tile, and the result is saved and
  loaded through the streaming GeoTIFF path. The store-backed path reproduces
  the in-memory product -- the same valid/nodata coverage, support mask,
  confidence normalisation, `cell_spread_max` and `refine_edges` -- and differs
  only in the tiled TGV seams and a coarse pass for holes wider than a tile.
  Holes wider than a per-tile window can see go wholly to a whole-grid coarse
  pass instead of having their rim filled from one partial window; smaller
  holes still fill per tile with the halo. The coarse pass averages at least
  2x2 fine cells per coarse cell and uses only measured cells, and the per-tile
  fill masks its window to measured cells, so a fill written by an earlier tile
  cannot seed a cascade into later tiles. On steep relief with large holes
  spanning tile borders the store-backed DEM agrees with the in-memory one: at
  least 99.9% of cells outside the holes within 1e-3 of the height range, and
  the hole fill within the documented bound. `auto` selects it only when the
  estimated working set exceeds 25% of the budget (and steps aside for
  `refine_edges`, which needs the whole grid), so a DEM that fits in memory
  keeps its byte-identical output. `out_of_core_tile` sets the tile edge.
  Python `Elevation.data`, `heights()` and `height_at()` read a store-backed DEM
  (including a large one loaded from a project): `height_at()` samples a 2x2
  window without materialising the DEM, and `data` / `heights()` read the full
  extent into the returned array with the same warning as materialising.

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

- **GeoTIFF export: strip layout, streamed overviews, PackBits, own LZW codec.**
  `ExportDem`, `ExportOrthomosaic` and `ExportRaster` take a new `strip_height`
  (default 0, which keeps the tiled layout) and `compression` accepts `packbits`
  next to `none`, `deflate`, `lzw` and `jpeg`. A positive `strip_height`
  writes a stripped GeoTIFF; combined with `overview_levels` the base image is
  written strip by strip and every overview level (a nodata-aware 2x2 mean of the
  level above, written as a reduced-resolution subfile after the base image) is
  built from the rows of the previous one, so memory does not grow with the
  raster: a 20000 x 20000 float write with overviews stays within a few
  megabytes of working strips. A store-backed orthomosaic exported with
  `overview_levels` now streams from the store instead of being materialised.
  With `overview_levels` of -1 the strip layout stops halving before the smaller
  level drops below 256 pixels (a 5000 x 5000 raster gets four overviews). LZW
  strips are produced by a TIFF 6.0 LZW encoder written for this project. Every
  default is unchanged: with no new option set, the bytes written are identical
  to before.

- **GUI: memory and scratch in the job queue and preferences.** A new Queue pane
  lists the session's jobs with a RAM column (the running job's resident-memory
  growth, its estimate and whether that estimate is measured or from the cold
  model, and a note when the task would work out of core under the current
  limit) and a Scratch column (the size of the job's scratch folders, measured
  off the GUI thread). A job that fails on the memory budget reads "memory
  budget exceeded: need X GB, budget Y GB", taken from the figures the error now
  carries, and offers "Retry with lower settings" with the task's out-of-core
  switch on. Preferences > Advanced gains the memory limit (the
  `ALPHASHAPE_MEMORY_LIMIT_MB` variable still overrides it), a scratch soft
  limit, and a Clear scratch button that removes only stale scratch folders.
  BuildDem, BuildPointCloud, BuildDepthMaps and BuildOrthomosaic share one
  sizing rule for their out-of-core choice; their output is unchanged.

- **BuildModel: out-of-core TV-L1 meshing.** New `out_of_core` parameter (`auto`,
  `off` or `on`, default `auto`) for the depth-map source. With it on, the fusion
  volume lives in bricks on disk: the depth histograms are accumulated through
  the depth-map reader (so a store-backed set no longer has to fit in memory),
  the primal-dual sweeps stream over the bricks, and the surface is extracted
  brick by brick with the same marching-tetrahedra routine, merged on exact
  lattice edges, and decimated (as one mesh when it fits the memory budget,
  otherwise brick by brick with the seam vertices pinned). `auto` switches on
  only when the in-memory volume would exceed a quarter of the memory budget, so
  a model that fits keeps its byte-identical in-memory result. `ooc_functional`
  other than `tv`, `volumetric_masks` and `ooc_tgv_mesh` need the whole volume:
  `on` refuses them and `auto` stays in memory.

- **BuildOrthomosaic: out-of-core output.** New `out_of_core` (`auto`, `off` or
  `on`, default `auto`) and `band_rows` parameters. With the store on, every
  processing block's result is written to an on-disk tiled store instead of one
  grid-sized RGBA buffer, the hole fill runs window by window from the store, and
  the finished orthomosaic keeps the store as its backing: `ExportOrthomosaic`
  streams a plain GeoTIFF from it tile by tile, and a project save streams it
  into the project archive. `auto` switches on only when the whole-grid working
  set exceeds a quarter of the memory budget, so an orthomosaic that fits keeps
  its byte-identical in-memory output. `band_rows` defaults to 0, which picks
  the largest block side that fits the budget (up to one block over the whole
  grid); an explicit non-zero value forces that side. The store memory model
  charges the cameras' summed footprints clipped to the busiest window instead
  of each reaching camera times the whole window, and the output store's tile
  edge follows the block side so a block writes aligned whole tiles. The task
  honours `ALPHASHAPE_MEMORY_LIMIT_MB` and reports it in its error messages; a
  resumed run keeps the block and store-tile layout the interrupted run was
  written with even if the memory limit changed. Out-of-core output uses these
  larger blocks, so pixels at block seams can differ slightly from smaller-block
  runs and sit closer to the whole-grid in-memory result. `multiband` and
  `hole_fill_method="texture"` need the whole grid: `on` refuses them and `auto`
  stays in memory. Consumers that need every pixel (colourisation, pansharpening,
  raster transforms, the Python `data` accessor, the GUI preview) materialise the
  grid on demand with a logged warning.

- **BuildPointCloud: out-of-core fusion.** A new `out_of_core` parameter
  (`auto`, `off` or `on`, default `auto`) fuses the depth maps into an on-disk
  point cloud store instead of one in-memory cloud, so a dense cloud larger than
  the memory budget can be built. The back-projected samples go through an
  external sort keyed by voxel cell and each cell is reduced with the in-memory
  arithmetic, so the stored cloud has the same points, attributes and order as
  the in-memory result. `auto` switches on only when the estimated point data
  exceeds a quarter of the memory budget, so a cloud that fits keeps its
  byte-identical output. `ExportPointCloud` (PLY, LAS, LAZ) and project save
  stream from the store, a large point cloud in a project loads as a store, and
  the Python `Chunk.point_cloud_chunks(max_points)` iterator walks it in slices.
  Tasks that read the point vectors load the cloud they work on, with a logged
  warning; `uniform_sampling` needs the whole cloud, so `on` refuses it and `auto`
  stays in memory.

- **Resume interrupted builds.** `BuildDepthMaps`, `BuildModel`, `BuildDem` and
  `BuildOrthomosaic` take a new `resume` parameter (default off). A cancelled or
  killed run keeps a progress file in a scratch folder named after the project, the
  chunk, the task and its settings, and a later run with `resume` on continues from
  the finished cameras, phases and sweep blocks, tiles, or blocks instead of starting
  over, with the same output as an uninterrupted run. The folder survives an
  application restart (the startup sweep keeps it while its progress file is under
  seven days old). A run with different settings uses a different folder and leaves
  the old one for that stale-scratch sweep; a run whose inputs changed, or whose
  file is damaged, logs a warning and starts clean in its existing folder. On success
  the progress file is removed and the folder is removed, except that a DEM or
  orthomosaic keeps it as the product's own store. The Queue dock offers **Resume**
  for a cancelled job of such a task when its checkpoint folder exists, which queues
  it again with the same settings. The per-task granularity is in LIMITATIONS.md.

- **Developer tooling: scale validation on a 524-photograph block.** A manually
  dispatched workflow (`scale.yml`) runs the whole pipeline, one job per stage,
  on the OpenDroneMap data-zoo block (18 MP frames, CC0-1.0) under a 12 GB
  memory limit. `tools/scale_run.sh` runs one stage and appends its time, peak
  resident memory (sampled by `tools/measure_rss.sh`), leftover scratch and
  product counts to a results CSV; `tools/scale/check_results.py` fails the
  run when a stage exceeds its memory budget or leaves scratch files behind.
  The `scale`-labelled `Scale.*` tests judge the same CSV and skip without
  `ALPHASHAPE_SCALE_DATA`. No product behaviour changes. See
  `engine/docs/scale-validation.md`.

- **BuildTexture: out-of-core page baking.** New `out_of_core` (`auto`, `off` or
  `on`, default `auto`) and `bake_tile` (default 1024) parameters. With it on,
  each diffuse page is baked tile by tile into an on-disk page store, using the
  same per-texel colour code as the in-memory baker over a window with a halo, so
  no page-sized buffer is held; the per-face view assignment is read per tile
  from a table in scratch. `auto` switches on only when one page's in-memory bake
  would exceed a quarter of the memory budget, so a page that fits keeps its
  byte-identical in-memory result. Natural blending needs the whole page: `on`
  refuses it and `auto` stays in memory. `ExportTexture` and project save compose
  one page at a time; other consumers compose the pages into memory with a logged
  warning (see LIMITATIONS.md).

- **CLI: `--time-budget` and `--save-on-cancel` for resumable long tasks.**
  `alphashape-cli` can cancel a task when a wall-clock budget elapses (or on
  SIGINT/SIGTERM when either opt-in flag is given) and, with
  `--save-on-cancel`, save the project and exit with code 3 (partial,
  resumable) so a later run with `resume=true` continues from the finished work.
  Both flags default off; without them a cancelled task still fails with exit
  code 1. The scale-validation workflow now chains the depth-maps stage across
  up to six jobs using these flags, judging the stage by summed wall time and
  maximum peak memory.

- **Developer tooling: scale-run measurements recorded.** The scale
  validation page now lists the first run's per-stage time, peak memory and
  scratch (only 13 of the 524 photographs registered), and the full-block
  results (507 registered, depth stage chained over five jobs): every stage,
  including the DEM (593 MB) and orthomosaic (1.6 GB) stages, is within its
  memory budget.

### Changed

- **CI: sanitizer test shards are balanced by duration.** The light tests of the
  sanitizer workflow are packed into eight shards from recorded test times
  instead of a fixed stride, so no shard runs far longer than the others.

- **CI: Coverity capture uploads use the large-file flow.** The weekly scan
  compresses the capture with xz and uploads it through the init, signed-URL
  upload and enqueue steps, avoiding the request-size limit of the old
  single-request endpoint.

- **BuildDepthMaps: images are decoded already reduced.** The working-resolution
  luminance is read straight from the file at the requested downscale, so the
  full-resolution colour frame is never held. The result is bit-identical to the
  previous decode-then-box-reduce path.
- **BuildModel: TV-L1 fusion accepts an on-disk depth-map set.** The maps are
  read into memory for the fusion under a reservation from the memory budget; a
  set that does not fit is refused with the size needed and the alternatives
  (`depth_storage` "memory" with a larger limit, a point cloud source or a height
  field), instead of the previous blanket refusal.

- **BuildOrthomosaic: a store-backed DEM is read window by window.** An
  out-of-core DEM is no longer copied into one raster for the build. Its height
  range, the 99th-percentile height and the median height are taken by streaming
  the store, the automatic output cell is measured through a small tile cache, and
  each processing block reads only the DEM window its rays can reach: the block
  plus the distance an occlusion march toward its cameras can travel, plus four
  cells. The product is the same bytes as with the DEM in memory. Reprojecting the
  DEM into another CRS, `surface_data` of `model` or `point_cloud`, `color_correction`,
  `roof_edge_interpolation` and `seam_roof_edges` still need the whole surface and
  materialise it.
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
- **BuildOrthomosaic: less time and memory on a block of several hundred photographs.**
  The rectifier now projects a cell into the photograph before it marches the
  occlusion ray, so a tile cell outside the frame (the tile is the bounding box of
  the camera's footprint) no longer pays for a march that was discarded; the
  coloured cells and their bytes are unchanged. The tile cache of the disk spill
  is sized to the crops one window reads instead of half the memory limit, and the
  full-frame reads of the colour pass no longer pass through it. The per-block log
  line reports the cells each test dropped, the phase times, the tile reads and the
  peak resident set.
- **BuildOrthomosaic: faster rectification and block set-up.** The rectifier hands
  rows to threads dynamically (a camera's tile has many cheap off-image rows and
  many expensive covered ones, which a static split left unbalanced), reads the
  four bilinear taps of a colour sample once for its three channels, and the
  plane-to-local node map of each block is computed by all threads. Every output
  byte is unchanged.

- **Projects: a large orthomosaic loads into a tiled store.** An orthomosaic whose
  RGBA payload is at least the project stream threshold (256 MiB by default) is
  loaded tile by tile into an on-disk store, as the DEM and the point cloud
  already were, instead of one in-memory raster. A smaller one loads as before.

- **BuildOrthomosaic: cancelling now ends the job as Cancelled.** The block loop threw
  a plain error on a cancel request, so the job queue showed it as Failed.

- **Tiled raster store: concurrent tile writes.** `write_tile()` now encodes,
  deflates and writes each tile outside any store-wide lock, so several threads
  can write distinct tiles at once; only the decoded-tile cache and the
  per-directory creation are synchronised. Writing the same tile from two
  threads at once remains unsupported.

- **Large projects save and load with bounded memory.** A dense product
  (depth-map set, point cloud or mesh) whose encoded size reaches 256 MiB is
  now written to a scratch file and streamed into the project archive, and
  extracted the same way on load, instead of being built as a second full-size
  in-memory copy. Smaller products keep the in-memory path, so an ordinary
  project's bytes and peak memory are unchanged. The threshold is adjustable
  through `ProjectIO::set_stream_threshold`.

- **BuildDepthMaps: whole-map depth searches on disk-stored sets.** A depth map
  is now searched in tiles only when `tile_size` is set explicitly or when its
  whole-map working set (reference and neighbour images plus the search's
  hypothesis buffers) does not fit its share of the memory budget. A set written
  to an on-disk store whose maps fit is searched whole in memory and then written
  to the store tile by tile, bit-identical to the in-memory path and faster on
  large blocks.

- **Scale validation: `max_images` selects a compact GPS patch.** A small
  scale run used to take the first N photographs in filename order, which for
  this block is one flight line with little forward overlap. The fetch script
  now chooses the N photographs nearest the block's first photograph by EXIF
  GPS position, reading the positions while it streams the source tarball, so a
  smoke run is a spatially compact, overlapping patch. The full 524-photograph
  run is unchanged.

- **Scale validation: `stages=dem` re-runs the DEM stage from an earlier run.**
  With `-f stages=dem -f from_run=<run id>` the workflow skips every earlier
  stage and starts the DEM stage from the `scale-project-mesh` artifact of the
  named run (kept 3 days), so a DEM change can be measured in under an hour.
  The default `all` is unchanged.
- **Scale-validation workflow: the orthomosaic stage can start from an earlier run.**
  Dispatch `scale.yml` with `stages=ortho` and `from_run=<run id>` to run that stage
  alone on the DEM-stage project the earlier run uploaded; the stage is judged
  against its own budget in the run summary.

### Fixed

- **DetectFeatures: keypoint caps are spread over the frame when the cap is
  the limiting factor.** When the keypoint limit (including
  `keypoint_limit_per_mpx`) cuts the detections, the selection coverage — the
  fraction of detected keypoints the cap keeps, minus the mean of the normalised
  entropy of their counts and the occupied-cell fraction over the 192-cell
  grid — decides, and only when the cap is sparse (under 32 keypoints per grid
  cell). Below the threshold the budget is dealt round-robin over a grid of
  square cells, strongest first within each cell, then re-sorted
  strongest-first; above it, or when the cap is dense, the global
  strongest-first selection stays exactly as before. On an 18 MP block at 250
  keypoints per megapixel this raised the verified pairs from 229 to 370 and the
  largest connected view-graph component from 70 to 98 of 100 photographs.
- **MatchPhotos: pair verification for an unknown lens.** When a sensor's focal
  came from the AddPhotos fallback, pairs on it are checked with a fundamental
  matrix on the pixel coordinates and an angular epipolar threshold (0.004 rad,
  about 2 px at a 500 px focal) instead of an essential matrix with a fixed 2 px
  threshold. With a guessed focal the essential residual grows with the pair's
  relative rotation and good matches were rejected on 18 MP frames. Calibrated
  sensors keep the essential-matrix check unchanged.
- **AlignCameras: an unknown lens is self-calibrated during alignment.** AddPhotos
  marks the cameras of a sensor whose focal came from the unknown-lens fallback;
  AlignCameras refines that sensor's calibration during alignment even with
  `fit_intrinsics` off. The wider divergence limits (50% focal change and a 25%
  RMS rise) apply only to such estimated-focal sensors; calibrated sensors keep
  the original 30% and 5% guards. On an 18 MP block seeded at 1.2 times the long
  edge the refined focal converged to the lens's true focal and the georeferencing
  RMS dropped from tens of metres to under a metre.
- **AlignCameras resects a camera of a guessed lens from 6 triangulated points
  and validates the fit.** P3P is determined by 3 points; 6 gives the RANSAC
  room to reject an outlier while letting a camera resect in sparse-overlap
  areas where neighbouring views share only a handful of triangulated tracks. A
  camera of a sensor whose focal came from the AddPhotos fallback is registered
  only when at least 6 observations are inliers, the inliers have positive
  depth, project within the resection pixel bound and their reprojection RMS
  stays within it. An explicit caller `min_resection_points` (e.g. a stricter
  20) still binds these sensors: the 6-point default applies only when the
  calibrated minimum was left at its built-in value. Calibrated sensors keep
  the historical 12-point acceptance. On the 524-photograph block this takes
  registration from 492 to over 500 cameras.
- **`bridge_registration` for AlignCameras (opt-in, off by default).** When no
  camera can be resected (each camera is verified against its neighbours but no
  point is seen by three views, as on a block with little overlap) the solver
  used to stop after the initial pair. With the option on, a camera verified
  against at least two registered cameras is placed from those pair geometries,
  then refined by bundle adjustment; the pair orientations must agree across all
  registered pairs and the candidate pose must reproduce the pair matches before
  it is accepted. Estimated lenses use the fundamental-matrix check for pairs,
  fitted on the normalized coordinates the working calibration unprojects each
  pixel to (so a self-calibrated distortion term cannot bias the pair pose).
  The log reports how many cameras were placed this way. Pass
  `bridge_registration=on` to enable it.
- **Alignment starts from the largest connected block of cameras.** The
  incremental solver only reaches the cameras connected to its initial pair, and
  it used to pick that pair by match count alone, so a small, tightly matched
  cluster could win over the block it was not part of (a 100-photograph subset of
  a drone block registered 5 cameras where the largest connected block holds 53).
  The pair is now chosen inside the connected set with the most cameras.
- **Alignment logs a summary of why cameras were or were not registered.**
  MatchPhotos reports keypoints per image, the candidate pairs before and after
  the prematch, why pairs were rejected and the connected components of the
  verified view graph; AlignCameras reports the initial pair search and why the
  cameras left over could not be registered. The scale-validation workflow can
  run the alignment stage alone and accepts extra AlignCameras settings.
  MatchPhotos records the DetectFeatures spatial-cull state as `unknown` when it
  reuses keypoint sets with no recorded state instead of falsely `0`.
- **BuildOrthomosaic: a coarse seam pass with no labels falls back to fine
  rectification.** Label-first chooses seams on a stride-4 grid, then rectifies
  each camera at full resolution only near the cells it won. A camera reaching
  a window as a thin sliver can miss every coarse cell, so the coarse pass named
  no camera and the window was left empty. In that block only, the block now
  rectifies every reaching camera at full resolution, preserving the coverage
  the previous path produced; blocks whose coarse pass carried coverage keep
  their label-first regions, and the fallback stays within the block plan's
  estimated peak (its tiles are the summed footprints the window estimate
  charges).
- **Orthorectify: the stretch limit is the incidence against the surface
  normal.** A separate view-vs-vertical floor also rejected cells on steep ground
  that the camera faced squarely, where the footprint is not stretched at all.
  Grazing views are still rejected by the incidence test against the local DEM
  normal (cosine at least 0.25, a footprint stretched no more than 4x); the
  colour-model point projection uses the same incidence rule (with a cheap
  direction-only pre-filter before the DEM normal read), so it admits the same
  steep, well-faced surfaces as the rectifier.

- **PROJ no longer prints missing-grid warnings during a transform.** Listing the
  candidate datum operations for a pair instantiates grid-based operations a
  curated `proj-data` bundle may omit (for WGS 84 / GDA2020 it tries
  `au_icsm_GDA94_GDA2020_conformal_and_distortion.tif`, which the selected
  grid-free operations do not need). The engine already diagnoses a missing grid
  with an actionable error, so PROJ's default stderr messages for those expected
  probes are suppressed. A run on EPSG:7854 (GDA2020 / MGA zone 54) is quiet.

- **Scratch trees: two live trees with one job id no longer share a directory.**
  Two out-of-core products held at once in one process (a second orthomosaic or
  DEM built or loaded while the first is still open) used the same
  `<job-id>-<pid>` scratch tree, so the later one overwrote the earlier one's
  tiles and the first to be released removed the other's. A taken name now gets a
  numeric suffix.

- **AddPhotos: zeroed XMP optical-centre placeholders keep the principal point
  centred.** Some cameras (an Autel XT705 packet) write
  `CalibratedOpticalCenterX`/`Y` as `0` beside a valid
  `CalibratedFocalLength`. Reading 0 as an absolute pixel coordinate moved the
  principal point to the image corner (`cx = -width/2`), breaking matching and
  alignment on the RTK block (21 of 176 cameras registered instead of 169). An
  optical centre outside the image is now ignored for that axis; the focal
  length still applies.

- **AddPhotos: focal length from a camera sensor-width table when EXIF carries
  only the focal length in millimetres.** A compact camera can write
  `FocalLength` but neither `FocalPlaneXResolution`/`ResolutionUnit` nor
  `FocalLengthIn35mmFilm` (a Sony DSC-WX220 does). AddPhotos then fell back to
  1.2 times the long edge, 5875 px for a 4896-pixel frame where the lens is
  about 3530 px. A built-in table of published sensor widths now converts the
  EXIF focal length to pixels for listed models; the result is still flagged as
  an estimated focal so alignment may refine it, and unlisted models keep the
  fallback unchanged. The table width is the sensor's long side, so a
  portrait-stored frame divides by `max(width, height)`. Cameras with
  focal-plane resolution or a 35 mm equivalent tag keep their existing routes.
- **MatchPhotos: the estimated-lens epipolar threshold is a pixel value tied to
  image size, not the focal estimate.** The fundamental-matrix check for a
  guessed lens used 0.004 rad times the focal. The fallback focal was 1.2 times
  the longer side, so the effective tolerance was 0.0048 times the longer side
  (23.5 px on a 4896 px frame); correcting the sensor prior to 3531 px silently
  shrank it to 14.1 px and cost seven cameras on the full block. The threshold
  is now 0.0040 times the frame's longer side (19.6 px), chosen by measuring
  the 524-photo block and 60-photo strip: 0.0048 gave 502/524, 0.0040 gave
  507/524, 0.0035 gave 501/524 and 0.0029 gave 500/524, with every strip run
  at 45/60.
- **One shared sparse-block predicate for MatchPhotos and AlignCameras.** A
  block is sparse when the mean number of verified pairs incident to each
  estimated-lens camera is below eight (each pair touches two cameras, so
  "fewer than four pairs per camera" is eight pair incidences per camera).
  MatchPhotos uses it to re-verify estimated-lens pairs at the tight 4 px cap
  without keeping a copy of every pair's putative matches (the sparse branch
  recomputes them deterministically, saving peak memory on dense blocks), and
  the incremental builder uses the same function for early self-calibration and
  resected-camera outlier removal.
- **AlignCameras: sparse blocks use the estimated-lens protections.** A block
  with fewer than eight verified pair incidences per estimated camera cannot
  tolerate a guessed lens held until ten cameras or a bad observation left in a
  track. On such a block an estimated lens is freed from three registered
  cameras, and the outlier observations of a newly resected camera are removed
  from the in-memory tracks for that run so the point filter does not discard
  the whole track the next camera needs (the chunk's tie points are unchanged).
  A dense block keeps the ten-camera gate and the historical track policy;
  calibrated sensors keep both everywhere.
- **Scale validation: `select` input chooses how `max_images` picks
  photographs.** `nearest` (the default) takes the N nearest the first
  photograph by GPS, a compact patch; `first` takes the first N in filename
  order, one flight line of the block. `fetch_images.py` accepts
  `--selection nearest|first`.

- **BuildDepthMaps: the disk-backed depth-map filter keeps its neighbourhood
  tiles cached.** The cross-view filter reads each reference map against its
  neighbour maps from the on-disk store, but the store's decoded-tile cache was
  capped at 16 MiB, which held fewer tiles than the neighbourhood touches at
  the default tile size. With four worker threads the cache thrashed and a
  1224 x 918 map at downscale 4 took hours to filter. The raw store now uses a
  512 MiB cache (the store's cache cap may be raised as well as lowered), so
  the filter reads its neighbourhood from memory and finishes in seconds.

- **BuildDem: memory no longer grows with the number of depth pixels or cloud
  points.** The builder gathered every plane-frame sample (40 bytes each) into
  one array before choosing the extent and resolution, so a 524-photo block
  reached 12.4 GB resident in the DEM stage against a 1.5 GB budget even
  though the raster itself was already built tile by tile. Samples are now kept
  in memory up to a cap derived from the memory limit (about 2%, 16 to 256 MiB)
  and the rest are written to a scratch file. The robust extent and the
  automatic resolution are computed from streamed passes that give exactly the
  values the in-memory code gives, and the store-backed build redistributes the
  samples into one file per output tile and reads one tile's samples at a time.
  A build whose samples fit under the cap, and every build without a memory
  limit, runs the previous code unchanged. A build whose samples spill always
  uses the store-backed path unless `out_of_core=off` is set, which reads them
  back.
- **Georeferencing no longer lets one gross camera reference dominate the fit.**
  The camera-reference screen was bounded only by the declared accuracy
  (5 x the median horizontal accuracy, 70 m at the default 10 m), so a camera
  tens of metres from its tag passed as an inlier and could drive the fit. After
  the declared-accuracy fit, the worst residual is now removed while it exceeds
  the median plus 5 x 1.4826 x MAD of the retained residuals (at least 0.5 m),
  and the fit is redone without it; at most a quarter of the block is removed
  and the screen needs 8 retained references. Only the reference is left out of
  the similarity fit: the camera stays registered, and AlignCameras logs a
  warning with the camera label and its residual. Blocks without an outlier give
  the same result as before.

- **ExportPointCloud (LAS/LAZ): world coordinates match the declared CRS.** With
  `world_coordinates` on a georeferenced chunk the file held Earth-centred metres
  while its header declared the chunk's geographic CRS, or the `crs` override, so
  a GIS reader placed the cloud far from where it is. The points are now
  converted into the requested CRS (`crs`, else the chunk CRS) before they are
  quantised, and scale and offset are chosen for that frame. `crs=EPSG:4978`
  writes Earth-centred metres labelled as such; a `crs` that cannot hold the
  points (for example a vertical-only CRS) fails with an error instead of
  writing a mislabelled file. Local-frame output is unchanged.

## [0.7.0] - 2026-12-12

### Added

- **GUI texture tools.** The viewport has a texture layer combo (Diffuse, Normal, Occlusion, Displacement, taken from the model's texture maps and composited into the displayed page on the CPU) and a UV overlay (chart outlines, texel-density heat map, fill ratio and overlap readout; View > Show UV Layout). Model > Assign Images... pins faces to a camera through the `AssignImage/<faces>` entries that `use_assigned_images` reads, as one undoable edit. Remove Lighting is not part of this change. Defaults and saved projects are unchanged.

- **Python texture API.** `Chunk.texture_pages`, `texture_page_count`,
  `texture_maps` (kind, pages, range) and `uv_stats()` expose the baked pages and
  UV layout statistics, and `build_uv`, `build_texture`, `export_texture`,
  `import_texture` and `resize_texture` (plus camelCase twins) run the texture
  tasks. Purely additive; no default output changes.

- **RemoveLighting task (texture delighting).** Fits a second-order spherical-harmonic
  shading model to each diffuse page against mesh-derived world normals, divides it out,
  mattes hard cast shadows with a Poisson solve over the shadow boundary, and blends the
  result by `strength` (default 0.5; 0 leaves the pages byte-identical). Available as
  `chunk.remove_lighting()` / `chunk.removeLighting()` and as Workflow > Remove Lighting.
  New task only: no existing output changes.

- **BuildTexture: per-image radiometry (opt-in) and CalibrateColors.** New `calibrate_colors` (default false) and `brightness_tolerance` parameters replace the gain-only levelling with a per-view, per-channel gain and offset found by a seeded RANSAC line fit over readings of the same surface points in overlapping views, then a global least-squares solve. The new `CalibrateColors` task stores each enabled camera's levels in the chunk meta as `CalibrateColors/gain/<camera_id>` ("gR gG gB oR oG oB"). `calibrate_colors` defaults to off and runs on the CPU path only (the GPU bake declines), so default texture output is unchanged and project files are unchanged unless the new task is run (older versions read them and ignore the extra meta entries).

- **DEM editing.** New tasks `DemFill` (constant, plane or interpolated patches inside polygons), `DemErase`, `DemClipToPolygon`, `DemUpdate` (re-rasterise the DEM's source into its grid, keeping edited patches unless `overwrite_patches`) and `DemMerge` (highest, lowest, average or prefer-new on the union grid). Each in-place edit is one undoable command that stores only the changed tiles, and edited cells are flagged in the project. Opt-in: BuildDem, ExportDem and projects that never edit a DEM are unchanged byte for byte.

- **DEM queries, palettes and tiled TGV smoothing.** New read-only DEM queries (bilinear
  altitude, Horn slope and aspect, nearest valid cell, profile along a polyline, volume
  above/below a plane or another DEM inside a polygon, statistics), exposed in C++ and as
  `Chunk.elevation.slope_aspect / pick_point / profile / volume / statistics`. Named colour
  palettes (terrain, grey, viridis, spectral, elevation) and user LUT files with optional
  hillshade, via `Chunk.elevation.render_rgba` and new opt-in `ExportDem` parameters
  (`palette`, `palette_lut`, `palette_min`, `palette_max`, `palette_reverse`, `hillshade`).
  New opt-in `BuildDem` parameters `tgv_tiled`, `tgv_tile`, `tgv_overlap` solve the TGV
  smoothing in overlapping tiles, bounding solver memory on very large DEMs. Observed cells
  start from their own data (so each tile reaches the untiled minimum) and unobserved cells
  from a coarse solve of the whole grid; the tiles are blended with a linear ramp across the
  overlap (64 cells on a 512-cell tile by default), which leaves no visible seam.
  All defaults are unchanged: with none of these set, DEM and export outputs are identical,
  and a grid that fits one tile gives the untiled bytes.

- **BuildDem sources: classes, region, boundary; BuildOrthomosaic point-cloud surface.**
  New opt-in BuildDem parameters `classes` (build from points of the named classes,
  point_cloud source), `region` (`"cx,cy,sx,sy"` rectangle), `clip_to_boundary` and
  `boundary_layer` (mask cells outside the layer's polygons, even-odd rule at cell
  centres). BuildOrthomosaic accepts `surface_data="point_cloud"` (a DSM built from the
  dense cloud). All defaults are unchanged: with none of these set the DEM and ortho
  outputs are identical.

- **GeoTIFF writer: Cloud-Optimized layout, overviews, BigTIFF, compression.**
  `ExportDem` and `ExportOrthomosaic` gain opt-in `compression` (none, deflate,
  lzw, jpeg for 8-bit grey/RGB), `jpeg_quality`, `cog`, `overview_levels`
  (internal 2x2-mean overviews, `-1` = until one tile) and `bigtiff`;
  `ExportDem` also takes `vertical_epsg` (VerticalCSTypeGeoKey). Defaults are
  unchanged and write the same bytes as before, checked by a test against the
  previous writer.

- **BuildOrthomosaic: `gpu_blend` (opt-in).** Runs the mosaic blend's per-tile pyramid construction and weighted accumulation on the GPU; colour extension, coverage normalisation and the final collapse stay on the CPU. Off by default, so default output and file bytes are unchanged; with it on, the result agrees with the CPU path to within a few grey levels and any device failure falls back to the CPU. Average and disabled blending always stay on the CPU.

- **Mesh visibility for the orthomosaic; per-camera orthophotos.** BuildOrthomosaic has a
  new opt-in `visibility` parameter (`"surface"` default, `"mesh"`): with `"mesh"` the
  chunk's mesh is rasterised into a per-camera depth buffer and a ground point hidden
  behind any triangle (a wall or overhang a height field lacks) is left uncovered, on
  top of the surface occlusion test. New task ExportOrthophotos writes one orthorectified
  image per camera, `<stem>_<camera label>.tif` (or `.png` with `image_format="png"`),
  cropped to the camera's footprint, RGBA with alpha 0 where the camera does not see the
  surface, plus a world file. It takes the surface from the DEM, the mesh or the dense
  cloud (`surface_data`) and accepts the same `visibility` option. Defaults are
  unchanged: with `visibility` unset BuildOrthomosaic output is byte-identical.

- **UpdateOrthomosaic and ResetOrthomosaic tasks.** `chunk.updateOrthomosaic()` re-blends an existing orthomosaic after seam edits or camera changes: it reuses the block-wise local re-blend of `seamlines_base`, so only the processing blocks a hand-drawn constraint, a changed camera (`changed_cameras`) or a camera that is no longer enabled can reach are rectified and re-blended; every other block is copied from the orthomosaic being updated. `chunk.resetOrthomosaic()` deletes the hand-drawn constraints of the seamline layer and re-solves only the blocks around them automatically (`full` rebuilds everything, `rebuild=false` only deletes the shapes). Both append a new orthomosaic asset and leave the one they started from untouched. `BuildOrthomosaic` gains the opt-in parameters `update_cameras` and `seamlines_release` (both inert unless `seamlines_base` is set) and the engine reports how many blocks a run rewrote. The default `BuildOrthomosaic` output and existing projects are byte-identical.

- **Tile, grid and contour exports.** `ExportOrthomosaic` and `ExportDem` take a new
  `format` parameter (default `geotiff`, unchanged bytes). Orthomosaics can be written
  as `gpkg` (GeoPackage 1.3 tiles), `mbtiles`, `tiles` (an XYZ or TMS directory with
  optional `scheme.json` / `tilemapresource.xml`) or `kmz` (super-overlay with
  `folder_depth`); elevations as the same tile formats (lossless terrain-RGB PNG), `asc`
  (ESRI ASCII grid), `bil` (+ `.hdr`), `xyz` (x y z text rows) or `contours` (GeoJSON
  from marching squares, with `contour_interval`, `contour_base` and
  `contour_tolerance`). The tile formats share one pyramid generator (`global_profile`
  mercator, geodetic or source, `tile_levels`, `max_zoom`). GeoPackage and MBTiles need
  SQLite3 in the build. Every new behaviour is opt-in through the new parameters.

- **BuildSeamlines task and seamline editing.** `BuildSeamlines` writes the orthomosaic's
  seams to the shape layer "seamlines" as polylines (one per boundary between two
  cameras' regions, attributes `left_camera` / `right_camera`, simplified to half a cell),
  as `chunk.buildSeamlines()`. Shapes drawn into the same layer are hard constraints: a
  polygon with a `camera` attribute assigns its interior to that camera, a polyline with
  `left_camera` / `right_camera` pins a seam along itself, and the task re-blends only
  the processing blocks near the edit (new `BuildOrthomosaic` parameters
  `seamlines_layer`, `seamlines_base`, `seamlines_edit_radius`). `refine_seamlines`
  "content" / "roof_edges" re-solves the seams at full resolution, the latter pulling
  them onto DEM discontinuities (`seam_roof_edges`, `roof_gradient_threshold`);
  `roof_edge_interpolation` straightens building tops in the working DEM copy. All new
  behaviour is opt-in and off by default: the default `BuildOrthomosaic` output is
  byte-identical.

- **BuildDem: `tgv_gpu` (GPU TGV smoothing).** New opt-in boolean, default off. When on, the TGV^2 smoothing pass runs as Vulkan compute kernels (the same Chambolle-Pock iteration and stopping rule as the CPU, in float32), falling back to the CPU on any device failure, an oversize grid (above 4096 x 4096) or a device without enough memory. The default CPU path, its outputs and saved projects that do not use the parameter are unchanged.

- **TransformRaster task.** Reprojects, resamples and cuts a DEM or orthomosaic into
  a new asset (and optionally a GeoTIFF): target CRS, per-axis cell size, an output
  window, nearest / bilinear / Catmull-Rom cubic kernels (nodata-aware for DEMs,
  premultiplied-alpha for RGBA orthomosaics) and a polygon cut. New task only: no
  existing task's output changes (the shared reprojector gains an opt-in cubic
  kernel and opt-in 8-bit blending that default to the old behaviour).

- **ExportRaster / ImportRaster tasks.** One `ExportRaster` task writes the active
  elevation or orthomosaic in any supported format (GeoTIFF, COG, GeoPackage,
  MBTiles, KMZ, XYZ/TMS tiles, ASC, BIL, contours, PNG/JPEG/BMP), with a target
  CRS, cell size, region window, boundary clip, split-in-blocks, world file, KML
  overlay, palette and tile zoom levels; the format is inferred from the path
  extension when `format` is empty. `ImportRaster` reads a GeoTIFF or COG back
  into a new chunk asset. New tasks only: ExportDem and ExportOrthomosaic keep
  their schemas and outputs unchanged.

- **Basemap under the 2-D views (opt-in).** View > Basemap draws a map beneath the georeferenced
  orthomosaic, reprojected from Web Mercator into the chunk's CRS. The layer is off by default
  and makes no network request until it is turned on; the setting is remembered. Providers come
  from a built-in list (OpenStreetMap the only bundled entry, with its attribution and a polite
  User-Agent), at most two requests run at once, responses are cached on disk under the
  application cache directory with a size cap and the HTTP cache headers are honoured. A provider
  that does not answer shows an "unavailable" chip; the GUI thread is never blocked on the
  network.
- **Matching graph: force-directed layout.** The matching-graph dialog now draws the cameras as a
  deterministic force-directed layout (fixed seed, 200 iterations, edge weight = match count) with
  click-through selection, alongside the existing edge table and component list.

- **Ortho tab: tiled orthomosaic view, seamline editor and DEM edit tools.** A new central
  "Ortho" tab shows the active chunk's orthomosaic as a tiled, level-of-detail 2-D view: tiles
  are decoded on a worker pool and a placeholder is drawn until one arrives, so panning and
  zooming never block, and the DEM (when present) shows as a grey ramp beneath the ortho's
  transparent cells. The seamline editor draws the `seamlines` shape layer over the view and
  moves a vertex as one undoable command (undo restores the exact vertex); "Update orthomosaic"
  runs the existing `UpdateOrthomosaic` task. The DEM tools draw a polygon and run the existing
  `DemFill` (constant / plane / interpolated), `DemErase` and `DemClipToPolygon` edits, each an
  undoable command that restores the previous raster. The tab is opened from View > Orthomosaic
  View; the default startup layout and every existing output are unchanged.
- **Ortho tab: the view loads the raster only while its tab is shown and frees it when hidden.**
  A job that ends with the Ortho tab in the background no longer duplicates a multi-gigabyte
  orthomosaic; the next time the tab is shown it reloads from the active chunk.

- **Raster calculator, transform raster dialog and DEM measurement tools.** Tools > Raster
  Calculator... opens an expression editor over the active orthomosaic's bands (B1..B8) with
  vegetation-index presets (NDVI, GNDVI, NDRE, EVI, SAVI) that fill the expression and the band
  selectors, a live preview on a window of at most 1024 px computed off the GUI thread from a
  downsampled copy of the bands, a palette choice, a min/max readout, and inline parse errors
  with the character position; Apply runs the `TransformRaster` task with the chosen transform
  (index, pseudocolour or false colour). Tools > Transform Raster... exposes the same task's
  parameters as a form with a source-asset selector. The Ortho tab gains Profile and Volume
  measurement tools: Profile samples the active DEM along a drawn polyline at the DEM's cell
  size and shows distance vs height with length and height range; Volume integrates the DEM
  against a constant or best-fit base plane and shows cut/fill/area. Both save the gesture as a
  shape with its attributes as one undoable command. The `TransformRaster` task gains opt-in
  band-transform parameters (`transform`, `expression`, `index_name`, `band_map`, `palette`,
  `reverse_palette`, `min_value`, `max_value`, `nir_band`, `red_band`, `green_band`); the
  default `none` leaves every existing output byte-identical. The default startup layout and
  every existing output are unchanged.

- **Tiled raster and photo views with a bounded tile cache.** The Ortho and Photo tabs now
  read through a shared level-of-detail tile cache (256 px tiles, least-recently-used, 512 MB
  byte budget) instead of holding a full-resolution copy of the orthomosaic, DEM or photo. The
  tiles are cut from the document inside the read lock on a worker thread, so no raster copy
  and no chunk pointer ever leaves the lock; the view keeps only the cache and an overview of
  at most 2048 px for the zoomed-out state. A frame larger than the GPU's maximum texture size
  therefore tiles correctly, which is the default path rather than a fallback.
- **Ortho tab: DEM hillshade, pointer readouts and zoom shortcuts.** The DEM can be drawn as a
  grey ramp or a hillshade; the status strip shows the world coordinate under the pointer and
  the pixel value there (the DEM height, or the ortho's RGB); sampling is nearest at 1:1 and
  above and linear below; F fits, 1 is 1:1, and plus/minus zoom in and out.
- **Photo tab: display rotation, mask overlay toggle, marker crosshairs and pick point.** The
  photo can be turned by 0/90/180/270 degrees, the mask overlay toggles, the marker flags carry
  their labels, and `pickPoint` returns the full-resolution pixel under the pointer and the 3-D
  point it reprojects to (the marker's estimated position on a flag, else the ray through the
  pixel intersected with the DEM height or the marker plane). The same zoom shortcuts apply.

- **Multispectral texture pages.** `BuildTexture` gains
  `texture_type="multispectral"`, which bakes one page group per spectral band
  instead of a single colour page. The bands are named in `texture_bands` (up to
  8) and reuse the base band's UV layout and per-face view selection, so every
  band's page covers the same faces and the pages stack texel for texel. Page
  ids are `band * page_count + page`. `band_palettes` optionally colours each
  band's grey page through a named ramp. `ExportTexture` writes a multispectral
  model as `<stem>_b<band>_<page>.<ext>`. The bands are streamed one group at a
  time under the memory budget, so only one band's photographs are resident.
  An ordinary diffuse bake is unchanged and byte-identical.

- **Multiband orthomosaic and 16-bit raster export.** `BuildOrthomosaic` gains
  `multiband` (default off). When the source cameras are multiband TIFFs it
  rectifies every band with the same geometry, seam labels and blend weights as
  the 8-bit display mosaic and stores the result as 16-bit bands on the
  orthomosaic (`Orthomosaic.band_count` in Python). `ExportRaster` gains `bands`
  (`display` keeps the current output, `all` writes a multi-band 16-bit
  GeoTIFF) and `split_bands` (one `<stem>_b1.tif` per band). The `index`,
  `pseudocolour` and `falsecolour` transforms read the 16-bit bands when
  present. Ordinary RGB/grey projects are unchanged: no bands are stored and
  the default export is byte-identical.

- **Pansharpening and prescription maps.** `PansharpenOrthomosaic` fuses a
  multiband multispectral GeoTIFF with a panchromatic band (a second GeoTIFF,
  or the chunk's orthomosaic reduced to grey) by Brovey, Gram-Schmidt or PCA,
  with optional phase-correlation co-alignment and a configurable blur for the
  simulated low-resolution pan. The fused stack is written as a multiband
  float32 GeoTIFF. A QNR quality metric (D_lambda, D_s) measures the fusion.
  `GeneratePrescriptionMap` evaluates a vegetation index (a built-in preset or
  a calculator expression) over a multiband GeoTIFF, splits it into management
  zones by quantile or explicit breaks, writes a palette-coloured zone raster,
  and adds the zone outlines to the chunk's "prescription" shape layer with
  `zone` and `mean_index` attributes. Exposed in Python as
  `pansharpen_orthomosaic` / `pansharpenOrthomosaic` and
  `generate_prescription_map` / `generatePrescriptionMap`. Both are new tasks;
  no existing output changes.

- **Python raster tools.** `Orthomosaic.coverage_area` (and `coverageArea`)
  reports the area of the cells a camera observed; `Orthomosaic.camera(x, y)`
  returns the camera whose seam patch covers a ground point; and
  `Orthomosaic.render_preview(max_side=512)` (and `renderPreview`) returns a
  box-averaged RGBA preview as `(width, height, bytes)` with the long side
  capped at 512, without a NumPy dependency. `Elevation` gains the read-only
  `edited` / `edited_cells` edit-mask views and `palette` / `palettes`.
- **Python task shortcuts.** Every DEM, ortho and raster task now has a
  `Chunk` shortcut with a snake_case name and a camelCase twin: `demFill` /
  `dem_fill`, `demErase` / `dem_erase`, `demClipToPolygon` /
  `dem_clip_to_polygon`, `demUpdate` / `dem_update`, `demMerge` / `dem_merge`,
  `exportRaster` / `export_raster`, `importRaster` / `import_raster`, plus the
  snake_case twins of `buildDem`, `exportDem`, `transformRaster`,
  `buildOrthomosaic` and `exportOrthomosaic`. `Chunk.addShape` /
  `add_shape` and `setShapeVertices` / `set_shape_vertices` add and nudge
  vector features (seam constraints) as undoable edits.

- **Python raster transforms and the primary channel.** A `RasterTransform`
  value type mirrors the engine's transform (type, expression, index name, band
  map, range, palette, false-colour bands) with repr, equality and a text
  round-trip. `Chunk.raster_transform` (and `rasterTransform`) stores the
  chunk's default transform in chunk meta through the undoable Set Chunk
  Metadata command; `ExportRaster` and `TransformRaster` use it when their own
  `transform` parameter is left empty, and an index/pseudocolour transform
  turns an elevation export into an 8-bit image. `Camera.primary_channel` (and
  `primaryChannel`) reports the stored sample a camera decodes from (0 when
  unset). With no transform set, every output is byte-identical.

- **Raster calculator, vegetation indices and multiband TIFF ingest.** A small
  expression language (`B1`..`B8`, `+ - * / ^`, `min max abs sqrt log exp clamp
  ndvi`) evaluated per cell over float planes, with parse errors that name the
  character position. Built-in indices NDVI, GNDVI, NDRE, EVI and SAVI (the EVI
  and SAVI constants are inputs). A multiband TIFF reader for 1-8 chunky bands
  at 8/16/32-bit, and opt-in raster transforms (`index`, `pseudocolour`,
  `falsecolour`) over it. A linear grey-panel DN -> reflectance map with an
  optional sun-sensor ratio. New `AddPhotos` parameter `primary_channel`
  (default 0) selects which band of a multiband TIFF feeds the 8-bit pipeline.
  Exposed in Python as `raster_calculator`, `raster_index`, `raster_indices`,
  `raster_index_expression`, `raster_index_bands` and `panel_calibration`. All
  defaults are unchanged: existing ortho/DEM outputs and the 8-bit photo path
  are byte-identical.

### Fixed

- **Texturing: natural blending memory.** Natural blending no longer keeps a
  full page and weight pyramid per camera in memory, so peak memory no longer
  grows with the number of cameras. The output is byte-for-byte unchanged.

- **GeoTIFF header reader: 1-8 bands.** `read_geotiff_info` now reports the
  grid, band count and CRS of a 2-band (or any 1-8 band) raster instead of
  rejecting it, so a pansharpened or prescription output records the source
  frame. The pixel readers keep their existing 1/3/4 (8-bit) and 1-8 (16-bit)
  rules, so their behaviour is unchanged.

## [0.6.0] - 2026-12-11

### Added

- **BuildModel: block models and model groups.** `split_in_blocks` (with
  `blocks_width`, `blocks_height`, `block_size`, `block_overlap`) cuts the surface
  into a grid of per-block model assets, collected in a new model group, with grid
  index, extent and CRS in each block's metadata and a manifest in the chunk
  metadata; neighbouring blocks share their boundary vertices exactly.
  `trimming_softness` relaxes an open trim edge and `clip_to_boundary` is accepted.
  All are opt-in (`trimming_softness` defaults to 0, which leaves the output
  bit-identical). Model groups persist in the project and are undoable;
  Python gains `Chunk.addModelGroup`, `removeModelGroup`, `model_groups`,
  `mergeModels` and a settable `Asset.group` for models.

- **BuildModel block-streamed marching cubes.** `chunk.buildModel(ooc_tgv_mesh=True, ooc_tgv_level=0, ooc_block_voxels=64)` extracts the volume's iso-surface with marching cubes that read the field block by block (only blocks crossing the surface are polygonised, vertices are shared through an edge hash so the mesh is watertight); `ooc_tgv_level` coarsens the cubes to 2^level voxels. It is opt-in (`ooc_tgv_mesh` defaults to false at every resolution), so BuildModel's default output is unchanged.

- **BuildModel height fields and tie-point source.** `chunk.buildModel(surface_type="height_field", height_field_resolution=0, max_height_spread=0.5)` rasterises the source into a DEM grid with the BuildDem rasteriser and meshes the cell centres (two triangles per cell, holes skipped, a wide cell keeps its top height); `source_data="tie_points"` builds from the tracks (screened Poisson with plane-fit normals for `surface_type="arbitrary"`). Both are opt-in: BuildModel's defaults and outputs are unchanged.

- **BuildModel TGV functional.** `chunk.buildModel(ooc_functional="tgv", functional_lambda_data=1.0, functional_lambda_tv=0.1, functional_lambda_tgv=0.2, functional_sigma=1.0)` regularises the fused depth-map volume with second-order total generalised variation (Chambolle-Pock, diagonally preconditioned; `"tikhonov"` is also available), which removes the staircasing TV leaves on ramps. The default `ooc_functional="tv"` is the existing TV-L1 fusion, so BuildModel's default output is unchanged.

- **BuildModel: volumetric masks.** New opt-in `volumetric_masks` (default off, output unchanged), `mask_carve_dilation` (default 0) and `min_carve_votes` (default 2) parameters. For `source_data="depth_maps"`, voxels seen through masked pixels by at least `min_carve_votes` views, and not lying on or behind a surface measured by an unmasked view, are carved out as free space, so masked objects leave no surface. Other sources raise a ValueError.

- **ClassifyGroundPoints task.** `chunk.classifyGroundPoints(max_angle=10, max_distance=1, max_terrain_slope=10, cell_size=50, erosion_radius=0, source_class="Unclassified", return_number=0, keep_existing=False, algorithm="axelsson")` labels the bare-earth points of the dense cloud as class Ground with Axelsson adaptive TIN densification (default) or a cloth simulation filter (`algorithm="csf"`). It is a new explicit action (one undoable class edit): BuildPointCloud output and every default are unchanged, and the new algorithms are opt-in.

- **ClassifyPoints and ClassifyOverlapPoints tasks.** `chunk.classifyPoints(source="Unclassified", target=[...], confidence=0.0, path_to_model="")` runs the point classifier on the points of the source class and assigns only the target classes whose probability reaches `confidence`; a missing model is an error that names DownloadModels. `chunk.classifyOverlapPoints(cameras=[...])` gives the class OverlapPoints to points that more than one camera sees (a per-camera z-buffer of the cloud decides visibility; `source_camera` counts as a view when recorded). The older `classifyPoints(model_path, min_confidence)` form still works. New explicit actions: BuildPointCloud output and every default are unchanged.

- **Merge, split and duplicate assets; tie-point cloud; dense cloud from cameras.** New explicit tasks `chunk.mergeAssets(type="point_cloud"|"model", asset_ids=[...], merge="union"|"intersect"|"difference", voxel_size=0)` (clouds combine by voxel occupancy at the coarser spacing; `source_camera` ids that name no camera become -1), `chunk.splitPointCloud(by="blocks"|"region", blocks_x, blocks_y)`, `chunk.duplicateAsset(type, asset_id)` (an independent copy labelled "... copy"), `chunk.buildTiePoints()` (triangulated tracks as a cloud, confidence = observations) and `chunk.buildPointCloudFromCameras()` (BuildDepthMaps then BuildPointCloud in one call, reusing valid depth maps). `BuildPointCloud` gains `source_data` ("depth_maps" by default, so existing runs are unchanged; "tie_points" builds the sparse preview cloud). Each action adds new assets and leaves the originals untouched, and records the new asset ids in the chunk meta under `<Task>/result/asset_ids`. No chunk XML element was added, so older readers open these projects unchanged.

- **ColorizeModel and mesh metrics.** New `ColorizeModel` task (`chunk.colorizeModel`)
  colours the model's vertices from the photographs (z-buffer occlusion, the three
  best views blended, masks honoured with `apply_masks`), the dense point cloud, or
  the orthomosaic (vertices are converted into the orthomosaic's CRS through the
  chunk transform). `chunk.modelArea()`, `chunk.modelVolume(open_surface=False)` and
  `chunk.modelStatistics()` report surface area, signed volume and mesh statistics.
  Both are new, explicit actions; no existing default output changes.

- **ColorizePointCloud task.** `chunk.colorizePointCloud(source_data="images", cameras=[], keep_colors=False)` colours the point cloud from the photographs (each point is blended from its best three views by view-angle and border weight, with occluded views rejected by a low-resolution depth buffer of the cloud itself) or, with `source_data="orthomosaic"`, from the active orthomosaic by plane position. `keep_colors=True` keeps existing colours and fills only the rest. New explicit action: BuildPointCloud output and every default are unchanged.

- Point-cloud statistics and ray picking, point-cloud depth, image, mask, normal-map and preview renderers, and mesh mask, normal-map and preview renderers. All are new functions; no existing output changes.

- **BuildModel: graph-cuts meshing.** New opt-in `algorithm="graph_cuts"` (default `"auto"`
  keeps today's choice per source, output unchanged) with `graph_cuts_max_points`,
  `graph_cuts_smoothness` and `graph_cuts_weak_support`. The oriented point cloud or tie points
  are tetrahedralised (new exact 3-D Delaunay with `orient3d`/`insphere` predicates) and the
  cells are labelled inside/outside by a visibility min-cut with a weak-support term. The
  push-relabel max-flow of the orthomosaic seamline labelling now lives in
  `base/algorithm/maxflow` and is shared (seamline output is unchanged).

- **GUI: point-cloud and model tools.** New Point Cloud and Model menus built from the
  task registry (a task that is not registered is not shown, so later ones appear on their
  own), with dialogs generated from each task's schema and a live "N points · x% selected"
  line. The viewport gains point-cloud display modes (Solid, Colors, Classes, Confidence,
  Elevation, Normal, Selection highlight; Colors, the default, is unchanged), rectangle and
  lasso selection, and a classification brush whose stroke is one undo entry. Crop, Remove,
  Invert, Assign Class and Transform Vertices run as undoable commands.

- **ImportModel.** `chunk.importModel(path=..., format="", replace_asset=True, transfer_texture=True, transfer_uv=False, align="none")` reads an OBJ (with its MTL and texture image; negative indices, polygons and `v//vn` corners supported, free-form geometry rejected) or a PLY (ascii or binary little-endian) as a model asset, streaming the file. The active model asset is replaced in place (its id stays) or a new asset is added; one undoable command either way. When the chunk model already has a UV layout over the same faces, the imported texture is re-baked onto it (texel-centre sampling, 2x2 box filter); otherwise the imported UVs are kept. `align="chunk_transform"` maps world coordinates into the chunk. New explicit call; no existing output changes.

- **LAS 1.0-1.4 reader/writer and LAZ.** `chunk.importPointCloud(path, use_as_laser_scans=False, crs="")` reads LAS/LAZ (point formats 0-10) into a new point-cloud asset placed in the chunk frame (file CRS or `crs` converted through the chunk's georeference; `use_as_laser_scans=True` is rejected as not supported yet) with colours, classes and the LAS-only attributes (intensity, GPS time, returns, scan geometry, NIR); `ExportPointCloud` gains `format="las"|"laz"` with `las_version` ("1.2"/"1.3"/"1.4"), `compression`, `save_classes` and `crs` (written as GeoTIFF keys for an EPSG CRS or a WKT record otherwise). LAS 1.2 maps Car/Manmade to Unclassified. LAZ uses laz-perf (Apache-2.0, pinned 3.4.0, fetched and built in-tree when no installed copy exists); a build without it still handles LAS and reports a clear error for `.laz`. New explicit tasks and an opt-in output format; no existing default output changes (PLY export is untouched).

- **CleanModel, CloseHoles, FixTopology and RemoveComponents tasks.** `chunk.cleanModel(min_component_faces=0.0, min_face_quality=0.0, max_hole_size=0)`, `chunk.closeHoles(max_hole_size=100)` (minimum-area triangulation of each boundary loop, long loops capped with a centroid fan), `chunk.fixTopology(fix_and_fill=True)` (weld, drop degenerate and duplicate faces, split non-manifold edges into sheets, orient consistently) and `chunk.removeComponents(min_component_faces=100)`. All are new explicit tasks and each edit is a single undoable command; no existing default output changes. Faces added by hole filling on a textured model take the texture coordinates of the adjacent boundary corners (a centroid cap gets their mean), so the texture is only approximate there until it is rebuilt; an Info line reports how many.

- **Model selection edits and vertex transforms.** `chunk.cropSelection(selection, selection_type="face", mode="any")`, `chunk.removeSelection(...)` and `chunk.invertSelection(selection, selection_type="face")` edit the active model by a per-face or per-vertex selection (bool mask or index list; `mode` "any"/"all" reduces a vertex selection to faces); colours, confidence and texture coordinates follow the surviving faces. `chunk.transformVertices(matrix=None, transform=None)` applies a 4x4 affine matrix, or `transform="chunk"` / `"chunk_inverse"` for the chunk transform. Each call is one undoable command; these are new explicit calls and no existing output changes.

- **SmoothModel and DecimateModel tasks.** `chunk.smoothModel(strength=0.5, passes=1, anisotropic=True)` runs implicit cotangent-weighted smoothing (volume-preserving on closed meshes, creases kept when anisotropic); `chunk.decimateModel(face_count="low"|"medium"|"high"|"custom", face_count_custom=200000, preserve_boundary=True)` runs quadric decimation to 1/8, 1/3 or all of the current faces. Both are new explicit tasks and each edit is a single undoable command; no existing default output changes.

- **Point-cloud attributes.** `PointCloud` now carries per-point `selected` flags and
  `source_camera` ids next to `classes`; the project sidecar gains an `APC2` revision
  for them (clouds without the new attributes still write byte-identical `APC1`, and
  both are read). Adds LAS 1.2 / 1.4 class-code mapping, class name parsing and
  attribute-size validation.
  LAS 1.2 export maps Car and Manmade to Unclassified (1.4 uses codes 64 / 65).

- **Point-cloud smoothing, cleaning and compaction.** `chunk.smoothPointCloud(strength=0.5, neighbours=8)` denoises along local normals with a bilateral weight that keeps creases; `chunk.cleanPointCloud(min_confidence=0, max_confidence=1, select_only=False, min_component_points=0, component_radius=0)` removes weak points and small isolated components (or only selects them); `chunk.compactPointCloud()` removes the selected points and keeps them in memory, and `chunk.restorePoints()` puts them back bit for bit while the compacted cloud is still active. All are new explicit actions, each one undoable edit; BuildPointCloud output and every default are unchanged.

- **FilterPointCloud task and uniform sampling.** `chunk.filterPointCloud(point_spacing=..., source=[], target=[])` thins the active point cloud to one point per cubic cell (the point nearest the cell centre survives, confidence is merged by maximum; `source` limits thinning to the named classes, `target` prefers the named classes as survivors) as a single undoable edit. `BuildPointCloud` gains opt-in `uniform_sampling` (default false) and `points_spacing` (0 = the median distance to the 6th nearest neighbour); defaults leave existing output unchanged.

- **CalculatePointNormals task.** `chunk.calculatePointNormals(neighbours=12, orient=True)` fits a plane to each point's nearest neighbours and orients the normals towards the contributing camera when the cloud records `source_camera`, else consistently with the highest point facing +Z (a minimum-spanning-tree walk over the neighbour graph). `chunk.alignPointNormals(camera)` flips all normals to face a camera and `chunk.invertPointNormals()` negates them. New explicit actions: BuildPointCloud output and every default are unchanged.

- **Point selection and editing tasks.** `chunk.selectPointsByMask()`, `selectPointsByColor(colour="#rrggbb", tolerance=0)`, `selectPointsByShapes(shapes_layer=..., mode="inside")`, `selectPointsByHeight(min=..., max=...)` and `selectPointsByRegion(mode="inside")` set the point selection (each takes `combine` = replace/add/subtract/intersect), `invertSelection()` flips it, `cropSelectedPoints()` / `removeSelectedPoints()` edit the cloud, and `assignClass(class_value=1)` classifies the selection (all points when none is selected; 0 resets). Every step is one undoable command. New explicit actions: no existing task or default output changes. `SelectPointsByShapes` reads shapes with an `EPSG` attribute in that CRS (altitude limits in its vertical units) on a georeferenced chunk.

- **Python: point-cloud and model surface completed.** `Chunk.point_cloud` now
  reports `selected`, `selected_count` and `statistics`, `Chunk.model` reports
  `statistics`, and `Chunk.buildModel` and `Chunk.compactPoints` shortcuts
  join the existing editing methods. New Python tests cover point-cloud
  classification, selection, removal, undo and save/load, and model
  decimation, smoothing, hole closing, selection edits, vertex transforms and
  textured import. No default output changes.

- **RefineModel task.** `chunk.refineModel(quality="medium", **{"lambda": 0.5}, neighbourhood=8, min_visibility=2)` moves each model vertex along its normal to where the photographs that see it agree best (multi-view ZNCC over a 7x7 tangent patch, coarse-to-fine line search, neighbour-blended shifts); `quality` "low"|"medium"|"high" runs 2/4/8 iterations. Connectivity is unchanged and the edit is one undoable command. It is a new explicit task, so no existing default output changes.

- **Texture bake on the GPU (opt-in).** The per-texel colour pass, the hole fill
  and the gutter dilation of `bake_texture` can run as Vulkan compute kernels
  (`bake_texel`, `bake_fill`). It is off by default because it samples in single
  precision and so differs from the CPU page by about one grey level (mean); set
  `ALPHASHAPE_BAKE_GPU=1` to enable it. Unsupported inputs (more than 16 views,
  pages over 8192, very large photographs) and any device failure fall back to the
  CPU bake, and failures are counted by `gpu::failure_count()`.

- **BuildUV: multi-page atlases.** `page_count` now accepts 1 to 100. Charts are
  balanced across the pages by area, each page is packed on its own, and the new
  per-face `Mesh::uv_page` table (stored in the model sidecar only when more
  than one page is used) says which page a face addresses. BuildTexture bakes
  every page. The default `page_count = 1` is unchanged: no page table is
  written and the output and project bytes are identical to before. UDIM tile
  naming helpers are included for export. A project whose
  model uses more than one page opens only in 0.6.0 or later; 0.5.0 and earlier
  refuse it with an "unknown flag bits" error.

- **Texture: natural (multi-band) blending, Min/Max modes, anti-aliasing and sharpening.** `BuildTexture` accepts `blending_mode` "natural" (Burt-Adelson blend of every visible view, weights cos^2 times an image-border taper), "min" and "max" (channel-wise), plus `anti_aliasing` (2x2 supersampling, default off), `sharpening` (unsharp mask 0-1, default 0) and `dilation_px` (default 4). Defaults are unchanged: the existing mosaic, average and disabled outputs are byte-identical, and the GPU bake declines when a new option is active.

- **Texture: ghost removal and out-of-focus filter.** `BuildTexture` accepts `remove_ghosts` (default false), `ghost_threshold` (default 0.25) and `out_of_focus_filter` (default false). With ghost removal on, a view whose colour at a texel departs from the multi-view median (fine and 4x-coarse scale, fused by maximum) is dropped for that texel; with the focus filter on, a view is dropped where the defocus detector marks its photograph as blurred. Both only apply where another view remains, work in mosaic, average, min, max and natural modes, and make the GPU bake decline. Defaults are off, so existing outputs are byte-identical; the older `ghosting_filter` flag is still accepted and still has no effect.

- **Texture: image pyramids and multi-band blend core.** New Gaussian/Laplacian
  pyramid and `multiband_blend` (Burt-Adelson) building blocks for texturing.
  Nothing calls them yet, so default outputs are unchanged.

- **ResizeTexture, ExportTexture, ImportTexture and UV statistics.** ResizeTexture resamples one or every texture page with a Lanczos-3 filter (stretched when reducing, so fine detail does not alias); UVs are unchanged. ExportTexture writes pages as png/jpg/tif/tga/bmp, with UDIM tile names (`name.1001.png`) under `save_udim` or `name_<page>.<ext>` for several pages; ImportTexture replaces pages from a file or glob and checks the count against the UV layout. ExportModel to OBJ now writes one UDIM-named PNG and one material per page for multi-page models; single-page exports keep their file names and bytes. A UV statistics routine reports per-page fill ratio, overlap, texel density and degenerate faces. EXR is not available yet and is refused with a clear message. No project-format change.

- **BuildTexture: texture transfer and assigned images.** New opt-in parameters
  `transfer_texture` (carry another model's texture pages onto this model's UV layout
  by closest-surface sampling, so the two models may have different topology),
  `source_model`, `transfer_uv` (copy the source layout when the faces match, with a
  clear face-count error otherwise) and `use_assigned_images` (the chunk meta entries
  `AssignImage/<first>-<last>` force a camera, named by id or label, as the only view
  of those faces). All default to off, so existing output and ImportModel are unchanged.

- **BuildTexture: normal, occlusion and displacement maps.** New `texture_type`
  parameter (`diffuse` by default, so default output is unchanged) bakes a
  tangent-space normal map, a ray-cast ambient-occlusion map (`occlusion_rays`,
  `occlusion_radius`, default 0.05 x the bounding-box diagonal) or a per-chart
  displacement map from the geometry alone, page by page over multi-page
  layouts. `use_occlusion_texture` also bakes the occlusion map beside the
  colour pages (off by default). Maps are stored in the project as new optional
  `<texture_map>` elements; projects without maps are written byte-identically,
  and older files load unchanged. Files that carry maps can only be read by this
  version or later (earlier readers ignore the extra elements and drop the maps).

- **BuildUV: orthophoto, adaptive orthophoto, spherical and camera mappings.**
  `mapping_mode` now accepts `orthophoto` (top-down projection, u east, v
  south), `adaptive_orthophoto` (upward-facing faces share one top-down
  chart, walls use the generic charts; works with `page_count`), `spherical`
  (equirectangular around the model centre, seam faces pulled to the image
  edge) and `camera` (projection through the new `camera_label` parameter,
  falling back to the next aligned camera for faces it cannot use). The
  default stays `generic` and its output is unchanged. No project-format
  change: the layouts use the existing UV tables, so any version that opens
  textured projects opens these.

- **BuildTexture: photoconsistency view selection (opt-in).** New
  `photoconsistency`, `zncc_window` and `min_zncc` parameters rank each face's
  candidate photographs by zero-mean normalised cross-correlation against the
  other views that see it, so a view spoiled by a transient occluder loses to
  the consensus. `photoconsistency` defaults to off, so default texture output
  is unchanged.

### Changed

- **Project files and 0.5.0.** A point cloud that carries classes, a selection
  or per-point source cameras is saved in the `APC2` sidecar revision, which
  0.5.0 and earlier cannot read, so such a project opens only in 0.6.0 or
  later. A cloud without them is still written as `APC1`, byte for byte as
  before, and stays readable by older versions.

### Fixed

- BuildModel no longer builds a useless mesh of a large aerial block. `volume_resolution` now defaults to 0 (automatic): the voxel edge is about eight depth-map pixel footprints, never fewer than 128 voxels on the longest axis (so small scenes are unchanged) and capped to keep the dense grid under 1.5 GB; on a 475 x 241 x 11 m block this is roughly 400 voxels instead of 128. The height-field surface type with an automatic cell size now coarsens the cell to stay under 4 million cells instead of allocating a grid large enough to exhaust memory. Explicit `volume_resolution` and `height_field_resolution` values are unchanged.

- **BuildPointCloud and BuildModel no longer hold every photo in memory.** With `point_colors=true` BuildPointCloud decoded the full-resolution photo of every depth map's camera before fusing and kept them all (about 13 GB for 214 photos of 20 MP, enough to run a 16 GB machine out of memory before any point was fused). Fusion now decodes each photo on demand inside its own input's iteration and frees it right after, so at most one photo per worker thread is resident. BuildModel's vertex colouring streams views the same way. The fused cloud and the mesh colours are byte-identical to before.

- **BuildPointCloud fusion no longer back-projects every depth map before merging.** Depth maps are back-projected in ordered batches (two per worker thread), each merged into the voxel grid in input order and freed before the next, so peak sample memory no longer scales with the number of maps (it ran out of memory on a 214-photo block even with `point_colors=false`). The automatic voxel size is the same median footprint, now taken from the depth buffers in a compact first pass. The fused cloud is byte-identical and independent of thread count.

## [0.5.0] - 2026-12-11

### Added

- **GUI: Match Photos and Build Depth Maps presets, matching graph, Tools entries.** The Match Photos dialog offers Draft, Standard and High detail presets and the Build Depth Maps dialog Preview, Balanced, Dense and Ultra; editing any parameter switches the label to Custom. Tools gains Show Matching Graph (edge table and components of the active chunk, disabled until matches exist), Reduce Overlap and Render Images. Defaults are unchanged: with no preset chosen every task runs with its schema values.

- **GUI: tie point tools, Reset Alignment, components and camera group rig.** Tools gains Clean, Thin (with a warning that it belongs after alignment) and Filter Tie Points, Reset Alignment (asks first, then runs Align Cameras with reset_alignment), a Camera Components dialog (the Merge button stays disabled with an explanation because the engine cannot merge components yet), and Camera Group Rig, which marks the selected camera group as a fixed rig for Optimize Cameras. Align Selected Cameras (AlignCameras with the selected cameras) and Align by Reference (needs camera reference locations) submit AlignCameras directly. The rig toggle is undoable. No task defaults change.

- **Python alignment surface close-out.** `Sensor.type` (frame, fisheye or spherical) and `Sensor.rolling_shutter` (a dict, or None to disable) are now settable properties on the Python sensor. A new `python_alignment` test drives match, align, depth and cloud on the three-view scene, checks that two identical runs agree to 1e-9 and that the numbers survive a save and load, and checks that every new alignment keyword is declared and has a measured effect or a specific refusal. `LIMITATIONS.md` records the rolling-shutter, spherical, component and hierarchical-alignment limits. Nothing changes for existing scripts.

- **AlignCameras: `cameras`, `by_reference`, staleness.** `cameras=[...]` is an incremental add: the listed cameras are resected against the existing tie points while every other aligned camera keeps its pose exactly (held constant in bundle adjustment, georeferenced frame kept); unaligned cameras that are not listed are left alone. `by_reference=true` seeds poses from camera references (measured attitude when present, else a nadir guess), needs references on at least 80% of the cameras, and falls back to ordinary alignment with a warning when the referenced start does not reproject. Re-aligning marks depth-map sets (those holding a map for a changed camera), point clouds and models stale through the asset meta key `stale` (readable as `.stale` on Python assets; a reset marks everything); products are never deleted and a rebuild clears the mark. Both new parameters are off by default and a default call is unchanged.

- **AlignChunks `method="points"` and MergeChunks track merging (opt-in).** `AlignChunks` can match the two chunks' tie points by their stored keypoint descriptors and fit a similarity with RANSAC (new `point_tolerance` parameter); chunks without stored keypoints, or with only a dense cloud, are refused with a message naming the marker and reference alternatives. `MergeChunks` gains `merge_tracks` / `merge_tiepoint_tolerance` (join tracks of different chunks that coincide in 3-D, default tolerance 1e-3 x the scene diagonal) and `optimize_after_merge` (bundle adjustment on the merged chunk); all three default off, so the default merge output is unchanged.

- **BuildDepthMaps: set bookkeeping and `replace_active`.** Each depth-map set now records its revision, camera count, parameter hash (FNV-1a) and creation time in its metadata, and the new `replace_active` option (default off, so every run still adds a set) overwrites the active set in place instead. Reuse by content hash already existed (`reuse_depth`, default unchanged); projects saved earlier load unchanged. Tests in `test_depth_reuse.cpp` cover reuse, pose and mask invalidation, multiple sets and the project round trip.

- **Descriptor search indices (opt-in).** Binary-descriptor matching can now use a randomised k-d tree family (`rkdtree`, `kdtree`) or a hashed multi-table index (`hctree`) instead of a linear scan. `MatchOptions` gains `engine` (`bruteforce`, `auto`, `kdtree`, `rkdtree`, `hctree`), `checks` and `seed`. The default stays the exact brute-force scan; `auto` (exact up to 2048 keypoints, an index above) must be chosen explicitly. A `match_descriptors` overload takes prebuilt indices so one index per camera can be reused across pairs.

- **`eval_sfm` developer tool and real-data SfM tests.** A new offline tool scores an estimated camera block against a benchmark's reference cameras in COLMAP text or binary format: it pairs cameras by image name, fits a robust similarity on the camera centres, and reports registration recall, median reprojection of the reference points, camera-centre error (absolute and relative to scene extent) and rotation error, as text and JSON. Synthetic unit tests cover the COLMAP readers and the evaluator; the ETH3D, Tanks and Temples and thousand-image tests carry the label `real` and skip unless their dataset directory variable is set. Nothing in the shipped application changes.

- **GPU feature detection (opt-in).** The Gaussian pyramid and the
  difference-of-Gaussians levels can be built on the GPU, one octave at a time,
  for images up to 24 megapixels. It is off by default: the device result is
  within float tolerance of the CPU build but not bit-identical, so keypoints
  could differ between machines with and without a GPU. Set
  `ALPHASHAPE_GPU_DOG=1` (or `DogParams::use_gpu`) to enable it. A device
  failure falls back to the CPU build and is counted and logged.

- **GPU Hamming matching.** The exact brute-force descriptor matcher now runs its 2-nearest-neighbour search on the Vulkan device when one is available and the search is large (at least 2048 x 2048 descriptors, at most 400 000 per side). The matches are identical to the CPU scan's; the ratio test, cross-check and ordering stay on the CPU, a device failure falls back to the CPU and is counted, and `ALPHASHAPE_GPU=0` turns the device path off.

- **GPU M-LDB descriptors (opt-in).** Descriptor extraction can run on the GPU, one 32-lane workgroup per keypoint, for either a host-built or a device-built scale space. It follows the same switch as the GPU scale space (`ALPHASHAPE_GPU_DOG=1` or `MldbParams::use_gpu`) and is off by default, so default output is unchanged. The kernel repeats the host arithmetic operation for operation (no fused multiply-add, exact division and square root), and the device test reports the exact share of identical descriptors and bytes. A device failure falls back to the host and is counted and logged.

- **MatchPhotos: guided matching.** New opt-in `guided_matching` parameter (default false, with `guided_matching_neighbors`, default 8). When an alignment exists, each triangulated tie point seen by at least three cameras is projected into the aligned cameras that miss it and matched against the keypoints inside a 16 px window (ratio test against the second nearest in the window); where the window has no acceptable keypoint a windowed detection supplies new ones. Every new match must pass the 3-D reprojection check before it is kept. The option is skipped, with a log message, when no camera is aligned, and the counts are recorded in the chunk meta keys `MatchPhotos/guided/proposed`, `accepted_local`, `accepted_projected` and `refilled`. With the option off, MatchPhotos output is unchanged.

- **AlignCameras: hierarchical alignment (opt-in).** New `group_size` parameter (default 0 = unchanged incremental alignment; 3 or more cuts the camera graph into groups of at most that many cameras, aligns each, merges the groups through their shared tracks and refines the result). Camera sets that cannot be merged are kept as chunk components, readable as `chunk.components`. Default alignment results are bit-identical.

- **Matching graph, ReduceOverlap and RenderImages.** `match::MatchGraph` builds the camera adjacency (match counts as weights) from the verified pairs and reports per-camera degree, weak links and connected components. `ReduceOverlap` (Python `chunk.reduceOverlap(overlap=3)`) greedily disables cameras whose tracks stay seen by `min_views` (3) other cameras, keeping at least `coverage_ratio` (0.5) of each disabled camera's tracks covered and disabling at most `max_disable_ratio` (0.4) of the enabled cameras; the run is one undoable command and cameras are never deleted. `RenderImages` (`chunk.renderImages`) renders the active model from each camera through its calibration into `{path}/{label}.{format}`, textured by default (`render_texture`), at `resolution` times the sensor size. Both tasks are new and change no existing output.

- **MatchPhotos: verification stages.** The pipeline now reports the named stages `initialize`, `detect`, `preselect`, `match`, `guided`, `tracks`, `verify3d`, `clusters` and `finalize`, and gains opt-in filters: `verify_3d` (with `reprojection_px`, `min_support`, `min_inliers_3d`) re-checks each pair of aligned cameras by triangulating its matches and reprojecting them into both images, and is skipped with a log message until two cameras are aligned; `cluster_filter` (with `cluster_cell_px`, `cluster_max_per_cell`) drops matches that crowd into a small image area, as repeated facade or railing patterns do; `filter_weak_points` (with `weak_points_min`) drops tie points seen by too few cameras. `store_keypoints` (default true) keeps today's behaviour; when false, keypoints no tie point observes are discarded after the tracks are built. With every new parameter at its default, pairs, matches and tracks are unchanged.

- **Preselection: generic levels and reference cones.** `MatchPhotos` gains `generic_preselection_level` (-1 legacy cap, 0 all, 1 largest-scale third, 2 sixth), `generic_preselection_reduce`, `capture_distance_m`, `cone_factor` and `max_view_angle_deg`, and `reference_preselection_mode` accepts `estimated` (aligned camera positions and viewing directions; falls back to `source` with a warning when nothing is aligned). With every new parameter at its default the candidate pairs are unchanged. The capture distance defaults to the median nearest-camera distance, or 100 m when no positions exist. With both preselections off, more than 200 cameras logs a warning.

- **OptimizeCameras rigs (opt-in).** With `fit_rig=true` the cameras of each fixed camera group keep their relative pose during bundle adjustment: the group's first camera stays free and every other camera is tied to it by a six-residual relative-pose constraint (rotation sigma 1e-4 rad, translation sigma 1e-4 times the camera distance). Optional `camera_groups` limits it to named groups, and `CameraGroup::rig` stores reference offsets in the project file. Off by default, so default output is unchanged.

- **Rolling-shutter compensation.** A sensor can now carry a rolling-shutter model (`Sensor.rolling_shutter`: readout time or per-row delay, scan direction; persisted as an optional `<rolling_shutter>` child of `<sensor>` in doc.xml). Row `v` of a frame is exposed at `t0 + (v / H) * readout`, and bundle adjustment projects each observation with the camera pose interpolated along the trajectory between the frame's pose and its neighbour's (orientation linear in the Lie algebra, translation linear). New `OptimizeCameras` parameters `fit_rolling_shutter` (default false: estimate the readout time) and `frame_interval_s` (default 0: read each camera's `capture_time_s` metadata). A sensor without rolling-shutter settings, which is every sensor by default, is solved exactly as before.

- **SfM: local bundle adjustment, post-BA filters, retriangulation.** `BuilderOptions` gains `local_ba` (refine only the last `local_ba_window` cameras and their points between global solves once `global_ba_small_model` cameras are registered; above `max_global_ba_points` points only local solves run) and `post_ba_filters` (drop observations above `observation_filter_px`, drop points under `track_angle_filter_deg` of parallax, and, with `retriangulate`, re-triangulate tracks from the observations that agree). Both default off, so every existing alignment is unchanged; with `local_ba` on, models under 50 cameras keep today's global schedule bit-for-bit.

- **Spherical camera type.** `CameraType::Spherical` (doc.xml sensor type `"spherical"`) is an equirectangular panorama: longitude and latitude of the incoming direction are mapped through the usual affine map and an optional polynomial on the angles (`k1`..`k4`, `p1`..`p4`), unprojection is closed form, and a point on the polar axis does not project (`Calibration::try_project` returns false, `project` throws). Alignment, bundle adjustment, tie-point triangulation, calibration files (XML/JSON; the OpenCV pinhole formats refuse it), the calibration dialog and the Python `type` string handle it, and the GPU patch-match path steps aside so depth maps on spherical views run on the CPU. Frame and fisheye results are unchanged.

- **Tie points: clean-up, thinning, filtering, gradual selection.** New explicit tasks `CleanTiePoints` (drops tracks by length, worst reprojection error, a robust-sigma outlier rule and near-duplicate points, with per-category counts), `ThinTiePoints` (each camera keeps its best N tracks by length then viewing angle) and `FilterTiePoints` (keep tracks by camera list, camera group, selected cameras and observation count); each is one undoable command. `chunk.cleanTiePoints()`, `thinTiePoints()` and `filterTiePoints()` run them, and `TiePoints.Filter` (also `TiePointFilter`) offers Metashape's gradual selection (`init`, `selectPoints`, `removePoints`) over `ReprojectionError`, `ReconstructionUncertainty`, `ImageCount` and `ProjectionAccuracy`. `chunk.triangulateTiePoints()` also accepts `max_error` and `min_image`. Nothing runs implicitly, so existing outputs are unchanged.

### Changed

- **Project files and 0.4.0.** A project saved with alignment components
  (hierarchical alignment) or a rolling-shutter sensor contains elements that
  0.4.0's strict reader refuses, so such a project opens only in 0.5.0 or later.
  Projects without them stay readable by 0.4.0.
- **Depth filter: mode table.** `FilterMode` rows (support votes, occlusion test, speckle size, bilateral radius) are now a `constexpr` table with per-call overrides in `FilterOptions`; `aggressive` gains a strict occlusion test and a bilateral smoothing step, and `moderate` (the default) is unchanged. The GPU PatchMatch census decline now reports the device storage-buffer budget and is counted once per process.

### Fixed

- **AlignCameras: by-reference start and component persistence.** Camera
  components recorded by a hierarchical alignment are now saved with the
  project (older projects load with none). A by-reference alignment no longer
  seeds a nadir rotation guess, which never converged on a block that is not
  shot straight down; without measured attitudes it carries the rotations of an
  ordinary solve into the reference frame and refines from there, and it
  records `align/by_reference_start` (`used` or `fallback`) in the chunk meta.
  Default alignment output is unchanged.

- **`alphashape-gui -r`: exit status.** `sys.exit(n)` in a script run with `-r` now sets the process exit status (None is 0, an int is that value, 255 when outside 0..255, any other object is printed to stderr and exits 1) instead of being ignored with "SystemExit ignored". `--gui` and the interactive console keep ignoring it.

## [0.4.0] - 2026-12-06

### Added

- **Masks in feature detection and matching.** `MatchPhotos` and
  `DetectFeatures` take `apply_masks` (default true): keypoints on masked-out
  pixels are dropped before descriptors are built, a camera that is at least
  99 % masked is skipped and one at 90 % or more logs a warning. `MatchPhotos`
  also takes `filter_mask` (default false), which drops matches whose keypoint
  lies within 2 px of a mask boundary. Per-stage switches are read from chunk
  meta `masks/apply/<stage>` (`MaskApplication`).
- **ConvertImages: undistorted and colour-corrected copies.** Writes each
  photo as `{stem}.{ext}` in a destination directory (`tif`, `png`, `jpg`,
  `bmp` or `tga`; `exr` is refused with a clear message), resampled through the
  sensor's calibration (`undistort`, new focal length found by bisection so no
  corner falls outside the source), optionally flattened by the vignetting gain
  (`calibrate_colors`), with the mask stored as alpha (`save_alpha`), scaled
  (`resolution`) and logged in `convert.log`. Python: `chunk.convertImages(path=...)`.

- **Vignetting estimation (`EstimateVignetting`).** Fits a sensor's lens
  falloff from three or more of its photos (radial polynomial up to degree 3,
  or a bivariate polynomial for decentred lenses through the C++ API), stores it
  on the sensor in the project file and exposes it read-only as
  `Sensor.vignetting`. A correction hook, `apply_vignetting`, exists but no
  output applies it yet.

- **Mask editing core.** Masks now record how they were made (`kind`, `source`),
  a cached `coverage` fraction and an edit `revision`, all persisted in the
  project (older projects load with defaults). New mask primitives
  (`combine`, `invert`, `dilate`, `erode`, `blur`, `relax_coverage`,
  `point_is_masked`), the `Chunk::find_mask` / `set_mask` / `remove_mask`
  helpers, and the undoable `InvertMasks` and `ResetMasks` tasks (`cameras`
  list, empty = all). `Chunk.masks` in Python exposes the new fields.


- **Version-less installer downloads.** Every release also attaches
  `alphashape-macos-arm64.dmg`, `alphashape-windows-x86_64.exe`,
  `alphashape-linux-x86_64.AppImage` and `alphashape-linux-amd64.deb`, so
  `releases/latest/download/<name>` always fetches the newest installer; the
  README's download buttons use them.
- **`AnalyzeImages` estimates per-photo image quality.** For each camera
  (`cameras` labels, empty = every camera with an image) it measures sharpness
  as the variance of the Laplacian over the variance of the luminance on a
  working copy of at most 2048 px, then ranks the analysed photos to 0..1. The
  raw value and the rank are stored in the camera's meta as `analyze/sharpness`
  and `analyze/quality`; doc.xml gains an optional `<meta>` child on `<camera>`.
  The result is bit-identical for any thread count. Available as
  `Chunk.analyzeImages(cameras=None)`, in the Workflow menu, and as a tooltip
  line in the Photos pane.

- **AI and defocus mask modes.** `GenerateMasks` now accepts `masking_mode=ai`
  (U2-Net saliency thresholded at `ai_threshold`, edges snapped to the photo with a
  guided filter of radius 2) and `masking_mode=defocus` (difference-of-Gaussians
  energy over local contrast, guided-filter smoothed, thresholded against the median
  with `blur_threshold`, small regions removed). AI mode needs ONNX Runtime and the
  downloaded, licence-accepted model, and otherwise fails up front with a message
  that names what is missing. The new `guided_filter` and `refine_edges` helpers are
  our own O(N) implementation after He, Sun and Tang (ECCV 2010).

- **ExportMasks.** New task, `chunk.exportMasks()` and a Photos pane
  "Export masks..." entry that write each camera's mask as a lossless 8-bit
  image (png, tif or bmp; 255 used, 0 masked, the invert flag applied). File
  names follow GenerateMasks' file mode, so an export followed by an import is
  an exact round trip.

- **Mask generation (`GenerateMasks`).** Builds per-camera masks from a photo's
  alpha channel (`alpha`), a mask file per photo (`file`, with `{filename}`,
  `{camera_label}` and `{index}` in the template, bilinear resample, threshold
  128), the backdrop colour (`background`, corner median or a given colour, with
  a Euclidean `tolerance`) or the silhouette and depth band of a model
  (`model`). `operation` replaces, unions, intersects or subtracts from the
  existing masks and `fix_coverage` closes small holes. Adds the alpha-preserving
  `read_image_rgba` decode, a perspective z-buffer (`render_depth` and
  `render_mask`) and a Workflow menu entry. The `ai` and `defocus` modes are not
  available yet.

- **Accessibility, keyboard map and focus order in the GUI (WP-14.23).** Every dock, pane,
  tab bar, table, list, tree, button, text field and the status strip's job pill now has an
  accessible name, and the 3-D viewport reports the Canvas role with a description of its
  projection and keys. The dock title bars' close buttons are named "Toggle <Pane>". Tab walks
  menu bar, Workspace, centre view, Photos / Log / Console, Properties / Reference and the status
  strip in that order; F6 and Shift+F6 jump between panes and Ctrl+Tab / Ctrl+Shift+Tab switch the
  centre tabs (Control+Tab on macOS). Job state changes (queued, running, succeeded, cancelled,
  failed with its reason) are announced to screen readers through the job pill. A token test
  checks that every text/background pair of the style sheet reaches the WCAG 2.1 AA contrast of
  4.5:1 in both themes and all three accent variants, and `engine/docs/gui-keyboard-map.md`
  lists every shortcut, kept true by a test.

- **Mask tools in the Photo view.** A tools panel offers a rectangle, intelligent scissors
  (a live wire over the image gradient, double-click closes), a paint brush (size 2-200 px,
  hardness) and a magic wand (tolerance, contiguous or not). Shift adds to the masked region,
  Alt subtracts, Esc drops the pending shape and `[` / `]` resize the brush. A gesture edits a
  full-resolution working copy of the mask and commits one undoable command, so a stroke is one
  undo step; the masked region is shown as a hatched overlay.
- **Photo display brightness and contrast.** Two sliders in the Photo view change how a photo is
  shown (never the file or the pipeline input) and are kept in the camera's metadata.
- **Masks mode in the Photos pane.** A toggle draws every photo's mask and coverage badge, the list
  can be sorted by mask coverage or quality, "Low quality only" keeps the photos ranked below the
  25th percentile (which also carry a "low quality" badge), and the context menu gained Generate
  masks, Import masks, Invert masks and Reset masks.
- **Generate Masks dialog** explains the chosen mode and previews the result on the first three
  photos (two-second budget). Convert Images, Locate Reflectance Panels and Calibrate Reflectance
  are in the Tools menu.
- **Models page in Preferences**: status, size and licence of every machine-learning model with
  Download (after accepting its licence), Remove and Verify, and a progress bar.

- **Preferences, shortcuts, help, crash dialog and translations in the GUI (WP-14.20).**
  Edit > Preferences now has six tabs (General, GPU, Network, Appearance, Navigation,
  Advanced): language, theme, recent-projects count and undo depth; a per-device GPU
  switch that sets the device mask the GPU layer honours (`gpu::set_device_mask`); font
  scale and icon size; mouse bindings and wheel step; log level, undo scratch directory,
  Vulkan validation and an extra Python path. A damaged settings file starts with
  defaults. Edit > Keyboard Shortcuts lists every command with its default, lets you
  rebind or unbind it and shows conflicts without resolving them. Tools > Run Script
  hands a `.py` file to the console, Help > Contents (F1) opens the bundled docs, and an
  exception that escapes the event loop writes `~/.alphashape/logs/crash-<time>.log` and
  offers Open Log, Restart or Quit (nothing is sent anywhere). Translations load from
  `alphashape_<locale>.qm` catalogues; the built-in pseudo-locale `qps-ploc` needs none.
  `UndoStack::set_max_depth` makes the undo depth configurable.

- **Mask invariant test and Python mask views.** `Masks.AffectsPointCloud` runs
  AddPhotos, GenerateMasks, MatchPhotos, AlignCameras, BuildDepthMaps and
  BuildPointCloud and checks the fused cloud back-projects outside every mask.
  `Chunk.masks` and `Camera.mask` now return `MaskView` objects (width, height,
  coverage, source, `data` as bytes, `image(as_list=False)`), and the chunk gains
  `generateMasks`, `invertMasks` and `resetMasks`.

- **Masks in depth maps.** `BuildDepthMaps` gains `apply_masks` (default on)
  and `filter_mask` (default off). A masked reference pixel gets no depth
  (depth -1, cost 2.0); masked samples, in the reference window or on a
  neighbour, leave the matching cost, which is normalised by the samples that
  remain; `filter_mask` also drops a pixel when at least half of the samples
  supporting it were masked. The GPU PatchMatch kernels take the mask as a
  packed one-byte-per-pixel buffer and follow the same path as the CPU. Depth
  maps built with masks get their own reuse fingerprint, so editing a mask
  rebuilds the affected maps. New `mask::depth_mask_removal` is the meshing
  hook that drops a camera's depth samples for voxels seen through masked
  pixels.

- **Model manager and `DownloadModels` task.** Machine-learning models are
  fetched on first use instead of shipped. A bundled index
  (`ml/model_index.json`) pins each model's size, SHA-256, download URL and
  licence. The manager keeps verified files in the per-user model directory
  (`ALPHASHAPE_MODEL_DIR` or the `model_dir` argument override it), resumes an
  interrupted download with an HTTP `Range` request, checks size and SHA-256 on
  every load, and deletes a file that fails with `File integrity is broken`
  plus both digests. A model can be used only after its licence has been
  accepted (recorded per model and digest; a changed digest asks again).
  `DownloadModels` (`models`, `accept_licence`, `model_dir`, `url_base`) runs
  this with progress. The engine has no TLS client yet, so `https://` downloads
  report that clearly and name the file to place by hand; `http://`, `file://`
  mirrors and `url_base` work. The `u2net` entry carries a placeholder digest
  until its mirror release is published, so it is refused until then.

- **ONNX Runtime loader and session wrapper.** The groundwork for the optional
  AI features. The engine opens ONNX Runtime at run time (it is never linked
  and no release package carries it), picks API version 16 to 18, and exposes
  `OnnxLoader` (availability and the reason it is missing) and `OnnxSession`
  (a model loaded from memory, its input and output shapes, and `run`). A
  missing or unusable library is reported as `onnx: ...` rather than a crash.
  Point `ALPHASHAPE_ORT_LIB` at the shared library to enable it; see
  `tools/build_onnxruntime.sh` for building one. New CMake option
  `ALPHASHAPE_BUILD_ML` (on by default). ONNX Runtime is MIT licensed
  (Microsoft); the interface declarations in `ort_api.hpp` carry its notice.

- **Point classification groundwork.** Multi-scale geometric features for
  point clouds (normal, linearity, planarity and sphericity at six scales, 24
  values per point), a gradient-boosted tree classifier over the 18 point
  classes, `classify_cloud` with a confidence gate that leaves uncertain points
  unclassified, and the shared `assign_class` helper. The classifier reads and
  writes LightGBM's text model format with the engine's own parser and
  evaluator, so no LightGBM library is needed to run it; models trained with
  LightGBM load too. An offline `train_classifier` tool trains a model from
  classified LAS files and reports holdout accuracy and mean IoU. Also adds the
  engine's shared k-d tree (`base/algorithm/kdtree.hpp`) and the `PointClass`
  enum.

- **Python console and scripting in the GUI (WP-14.19).** A Console dock (tabbed
  beside Log) holds a Python prompt on an interpreter embedded in
  `alphashape-gui`: it starts on first use, shares its `__main__` namespace with
  scripts, continues unfinished blocks, prints tracebacks without ending the
  session, recalls history with Up/Down and shows engine log lines as they are
  written. `alphashape.application()` returns the new `Application` object
  (`version`, `gui_running`, `document`, `chunk`, `busy`, `enqueue_task(name,
  **params)`, `wait_idle()`); the GUI-only members raise `alphashape.Error` when
  no GUI is running. `alphashape-gui -r script.py` runs a script without a
  window (exit status 0, or 1 when it raised) and `--gui -r script.py` runs it in
  the console of the open window. A build without Python (or without an
  embeddable interpreter, or on Windows for now) shows the Python tab disabled
  with the reason.

- **Python surface for the M15 features.** `alphashape.ModelManager` (list, entry, status,
  licence accept/revoke, download from a mirror or `file://` directory, remove) and
  `alphashape.application().models` / `.modelManager`; `Chunk.locateReflectancePanels` and
  `Chunk.calibrateReflectance`; `Chunk.assignClass`, `resetClassification` and
  `classifyPoints` (LightGBM text model) with `point_cloud["classes"]`. New `python_ml` test
  and extra `python_masks` cases; the M15 limitations are recorded in `LIMITATIONS.md`.

- **Reflectance panels and calibration (`LocateReflectancePanels`,
  `CalibrateReflectance`).** Finds the reference sheet's AprilTag in each photo
  and measures the grey panel printed below it (median DN per channel, 30 px
  inside the border), then derives a per-camera, per-channel gain from the
  panel's CSV calibration (`reflectance = (DN - black) * R_panel / (DN_panel -
  black)`). Gains live in camera meta (`calibrate/reflectance_gain`), so the
  project format is unchanged, and `ConvertImages` with `calibrate_colors`
  applies them. Panel CSV load and save are included; `sun_sensor` is refused
  with a clear message (it needs M23).

- **U2-Net saliency (`ml::saliency`).** Preprocessing (bilinear resize with
  half-pixel centres, ImageNet mean/std, NCHW), inference through the ONNX
  session, and post-processing (a sigmoid applied once when the model emits
  logits, bilinear resize back to the photo size) for the AI background mask.
  The pure steps are exposed and unit-tested; the held-out IoU test skips until
  ONNX Runtime, the model and the held-out set are present.

- Every package (macOS DMG, Linux .deb, AppImage and tarball, Windows installer) now ships ONNX Runtime 1.18.1 (CPU), so AI masking works in an installed build without setting `ALPHASHAPE_ORT_LIB`. The new `alphashape-cli --ml-status` command reports which library was loaded.

- Packaged releases (macOS DMG, Linux .deb and AppImage, Windows installer) now ship a
  private Python 3.12 runtime, so the GUI's Python console, `-r` and `--gui` work on a
  machine with no Python installed.

- **HTTPS downloads and the u2net model.** The downloader fetches `https://` URLs through
  libcurl (`ALPHASHAPE_WITH_CURL`, on by default), so AI masking downloads its model from the
  project release on first use. The bundled index now pins the u2net SHA-256.

### Changed

- **Changelog fragments.** Pull requests now add a file under `changelog.d/`
  instead of editing `CHANGELOG.md`; `tools/release/assemble_changelog.py` folds
  them into `## [Unreleased]` at release time, so open PRs no longer conflict on
  the changelog.

### Fixed

- **ConvertImages undistortion no longer leaves black slivers.** The focal
  length search now checks the whole border of the undistorted frame, not only
  its four corners, so pincushion lenses and off-centre principal points keep
  every edge pixel inside the source.

## [0.3.0] - 2026-12-02

### Changed

- **The orthomosaic's seam labels are stored as runs, so a native-resolution
  ortho fits in RAM.** The per-cell source-camera labels are piecewise constant
  over large regions, so each row is kept as a handful of runs instead of one
  int32 per cell. On a 671 M-cell grid that is a few hundred megabytes instead
  of 2.7 GB, which lets BuildOrthomosaic keep full resolution on a 16 GB laptop
  instead of coarsening. The labels' content, the on-disk "AOL1" sidecar and the
  undo payload are byte-identical to before.
- **The orthomosaic block planner charges each window its real camera
  footprint.** A blocked ortho used to assume every camera covers the whole
  window, so a 214-camera flight at native resolution (671 M output cells,
  1152x1152 windows) was charged ~284 M tile cells (~3 GB) per window even
  though a window actually sees 25-90 cameras each covering only part of it.
  The planner now sums, per window, the area of each camera's predicted
  footprint box that falls inside that window (the same boxes the block loop
  uses to decide which cameras reach it), so a sparse flight plans larger
  blocks and keeps full resolution on a 16 GB machine. A fully overlapping
  flight is unchanged: the new figure is capped by the old bound.
- **The orthomosaic chooses which photograph covers each area at a coarse level
  first, then projects each photograph at full resolution only near its area.**
  A coarse pass over every block camera picks the seams, and each camera is then
  rectified at full resolution only over the region it was chosen for (plus the
  blend's reach), instead of over the whole block window. This is much faster on
  large flights; seams may sit slightly differently than before.
- **The orthomosaic's occlusion test skips over terrain the ray is already
  above.** A max-height pyramid of the DEM lets the visibility march jump over
  stretches of ground the climbing ray has already cleared, instead of sampling
  every half-cell step. The output is unchanged (byte-identical), and projecting
  photos is much faster on sites with tall objects or DEM spikes.
- **The multiband mosaic blend is much faster, with unchanged output.** The
  colour extension that keeps the coarse pyramid levels free of a validity-edge
  step is now a linear-time frontier flood instead of a per-ring rescan of the
  whole window, and a tile's three channels and every pyramid row loop run in
  parallel. The blended raster is byte-identical to before.
- **Projects are saved and loaded entry by entry, streamed to disk.** Saving a
  large orthomosaic, depth maps or dense cloud no longer needs memory for the
  whole project: each sidecar is written straight into the archive as it is
  produced, and loading inflates one entry at a time. The file format is
  unchanged, so existing projects open exactly as before.

### Fixed

- **BuildOrthomosaic: the tiled hole fill no longer scatters the exterior nodata
  of every window, which made the fill stage of a native-resolution orthomosaic
  run for hours; holes deeper than the window margin are completed from the
  coarse level.**

### Documentation

- **WP-12.12: M12 coordinate-systems close-out.** New `engine/docs/crs-guide.md`,
  expanded CRS limits in `engine/LIMITATIONS.md` and CRS test notes in
  `engine/TESTING.md`, plus an opt-in `alphashape_crs_fixtures` CMake target that
  regenerates the CRS fixtures from their committed generator scripts.
- **Project file reference.** `engine/docs/project-format-v2.md` is the
  authoritative table of every doc.xml element and attribute; tests now fail
  when the writer emits anything that table does not list.
- **Ground-control accuracy on a real RTK block.** `engine/docs/m13-validation.md`
  records the leave-one-out check-point results on a real RTK drone survey and
  every cause investigated (lens model, pixel convention, antenna mount, timing,
  fix status, per-photo weighting, block doming, reference frame, marker
  refinement).
- **Independent reference on the same block.** `engine/docs/m13-validation.md`
  records the same five leave-one-out folds run through OpenDroneMap 3.6.2
  (OpenSfM) by `.github/workflows/odm-reference.yml` and
  `tools/bench/odm_reference.py`: 9.3-9.9 cm horizontal and 46-50 cm vertical
  check RMS, with the triangulation validated against ODM's own control points
  to 0.14 cm horizontal. Only numbers are published; the GPL-3.0 dataset is
  downloaded and measured, never redistributed.
- **Second ground-control block: the EuroSDR RPAS benchmark.** `tools/bench/DATASETS.md`
  now records the EuroSDR RPAS benchmark (Zenodo 10059050, Wards Hill quarry) as a
  second ground-control block rather than a rejected candidate. The publisher ships
  the surveyed coordinates of 8 GCPs and 51 check points but not the pixel
  observations of their targets, so a CI-only workflow
  (`.github/workflows/eurosdr-observations.yml`, driving
  `tools/bench/eurosdr_observations.py`) measures them: it places every camera from
  its own RTK position and gimbal attitude, projects each surveyed station into every
  camera that sees it, and snaps the projection onto the circular target with the
  engine's multi-view marker refinement. The point coordinates come from the xlsx in
  ETRS89 ellipsoidal terms, so the orthometric-height obstacle the earlier entry
  recorded does not apply. The accepted observations are committed as our own derived
  data (CC BY 4.0, Mills et al. 2023, Newcastle University / EuroSDR) and read by the
  `gcp-eurosdr` bench dataset. The first measured result is 5.76 cm horizontal
  check-point RMS over the eight folds, a miss against the 5 cm target.
- **Report-only control/check measure for the EuroSDR block.** The GCP protocol
  gains an optional `--check-list`: the eight GCPs are control and the remaining
  stations are scored as independent check points in one adjustment per variant,
  reported beside the leave-one-out result. It never changes `passed` or any
  variant result; the leave-one-out over the eight GCPs remains the gate. Each
  per-point record now also carries the number of projections actually set on
  cameras present in the chunk and the post-adjustment marker reprojection RMS in
  pixels, and each variant reports the horizontal RMS split by observation count
  (>= 6 vs < 6), so a point limited by its own intersection geometry can be told
  from a block-wide residual.
- **EuroSDR observations: every detected view is kept, and the unnamed station is
  `A1`.** The measurement script accepted only the `max_views` refined views of
  each station, so a target detected in 50 cameras but refined in 16 could never
  exceed 16 observations, and the 16 closest observers formed a tight cluster
  whose triangulation was ill-conditioned. The refinement now runs on the
  observers that best span the station (farthest-point sampling on the camera
  centres), and every detected view is a candidate observation, gated by the same
  search radius and reprojection residual as before. The one xlsx row with no
  station label is the missing `A1` grid cell (the sheet carries every cell of the
  6x8 `A1`..`F8` array but `A1`), so the label is recovered from the labels the
  sheet does carry rather than written as `UNNAMED`. A station whose accepted
  observations cannot give a well-conditioned intersection (fewer than 3 images,
  or a baseline/height ratio below 0.1) is excluded from scoring and listed with
  its reason in the run output and the JSON summary.
- **EuroSDR observations: triangulate each station by consensus over all detected
  views.** The measurement trusted the engine's single triangulation of the refined
  subset, so when that subset held a degenerate pair (two consecutive frames) or a
  consistent wrong detection the position collapsed onto it and the residual gate
  then rejected the correct majority — station A3 fell from 7 accepted views to 2,
  the survivors a consecutive pair at 0.26 px. The script now triangulates from all
  detected views: candidate positions from every pair with adequate parallax plus
  the all-ray least-squares fit are scored by how many views reproject within the
  residual limit, and the best is re-fit on its inliers. The inlier count is
  recorded per station. The search radius, residual limit and exclusion rule are
  unchanged.

### Changed

- **Build Orthomosaic decodes each photograph once and keeps it on disk in
  tiles.** On a large flight the decoded-frame cache cannot hold the 50-100
  cameras a block touches, so almost every (block, camera) pair re-decoded the
  full JPEG. Each photograph is now decoded once, written to a scratch file as
  fixed 256x256 tiles, and dropped from memory; every block reads back only the
  crop of each photograph its window can actually see, assembled from those
  tiles through a small in-memory tile cache that reuses the block plan's
  existing photo-cache budget (no new memory). The output is unchanged: the
  spilled and non-spilled paths produce a byte-identical orthomosaic, and the
  rectifier never reads outside a crop. The spill needs temporary disk space of
  about the decoded size of the flight plus 2 GiB of headroom; when that is not
  free (or the run is a single block) it is disabled and the run keeps the old
  behaviour exactly. The scratch directory is removed when the run ends, even on
  error, and lives under `$ALPHASHAPE_SCRATCH_DIR` when set. The summary line now
  also reports tiles read, spill bytes and out-of-crop reads.
- **Hole filling runs in tiles, so large orthomosaics no longer need ~29 bytes
  per cell of RAM for it.** BuildOrthomosaic's smooth hole fill used to run once
  on the whole assembled raster, allocating a float plane, validity masks and an
  exact distance transform over every cell: on a 671 M-cell native grid that was
  about 19.5 GB on top of the assembled image, and it was the main reason a
  native-resolution ortho did not fit a 16 GB machine. The fill now runs one
  (tile + margin) window at a time and copies back only each tile's interior, so
  its scratch is bounded by the window rather than the grid. Small rasters that
  fit one window are unchanged, byte for byte. A hole wider than the window (or
  with no valid pixel inside it) is completed from a coarse downsampled level, so
  it is still filled. The planner's memory estimate charges the tiled cost, so a
  large grid is no longer coarsened just to make room for the fill.
- **Build Orthomosaic decodes photographs at the output's resolution and visits
  blocks in a serpentine order.** On a 214-photo DJI block (20 MP, ~2.4 cm ground
  pixel) at a 5 cm cell, the run took 3.3 hours and decoded every photograph
  about 26 times: the photo cache held full-resolution frames (~60 MB each), so
  it kept only ~21 of the up to 82 cameras a block needs, and the raster block
  order changed the camera set completely at every row wrap. The run now decodes
  each JPEG at 1/2, 1/4 or 1/8 of its stored resolution (libjpeg DCT scaling)
  when the output cell is at least 8x the photograph's own ground pixel, so a
  frame costs 1/d^2 of the memory and the cache holds d^2 times as many; the
  geometry is unchanged because it is computed from the calibration, not the
  decoded pixels. The 8x threshold keeps a decoded pixel at most a quarter of an
  output cell: a decoded pixel about the size of the cell is blurred twice (the
  DCT downscale, then the rectifier's bilinear read at an arbitrary phase) and
  the ortho softens, and the quality benchmark showed a measurable softening
  even at a half-cell pixel, so a 5 cm or 10 cm ortho over 2.4 cm photos now
  decodes at full resolution while a 20 cm ortho over 2.4 cm photos decodes at
  1/2. Blocks are
  now visited left-to-right, then right-to-left on the next row, so consecutive
  blocks are always neighbours and the cache keeps the frames the next block
  needs; within a block the frames already cached are fetched first, so the
  decodes it pays for evict frames it is done with rather than ones it is about
  to read. In mosaic blending the seams can fall differently from earlier
  versions (they are still continuous across every block border, pinned against
  whichever neighbour was visited first); average blending is unchanged. A
  native-resolution ortho still decodes full frames, but its mosaic seams are
  subject to the same order change. The run logs the chosen scale
  ("decoding photographs at 1/N scale").
- **Add Photos now loads the DJI factory lens calibration by default.** The
  "load XMP calibration" option (Preferences, and the AddPhotos
  `load_xmp_calibration` parameter) is now on unless turned off. A DJI photo's
  `DewarpData` seeds its sensor with the factory focal length, principal point
  and distortion instead of the EXIF focal length with zero distortion, which
  bent a strong-distortion block by tens of metres. Photos without that XMP are
  unaffected. A user who already saved the Preferences option keeps their
  choice.
- **The ground-control accuracy gate reads the shipped configuration.** The
  real-block leave-one-out check now gates on `camera_rtk_engine_defaults`:
  camera RTK references plus the surveyed GCPs with the lens model left to
  `OptimizeCameras`' own defaults, which select the adaptive model on a block
  with control points. The previous gate variant, `camera_rtk_gcps`, pins the
  plain lens model and is still computed and reported as the pinned plain-lens
  reference. The 5 cm horizontal threshold is unchanged.
- **Feature detection fits the machine's memory.** DetectFeatures and the
  detection stage of MatchPhotos work on fewer images at once when one scale
  space per thread would not fit half the task memory budget (about three 20 MP
  photographs at a time on a 16 GB machine). Results are unchanged; only the
  schedule is. The decoded colour image is also released before the scale space
  is built.
- **Realistic RAM estimate for Match Photos and Detect Features.** The job
  dialog used to charge every pixel of the block at once (a 169-photo, 20 MP
  block showed ~75 GB). It now counts what the stages hold: the scale spaces
  being detected, the keypoint sets, the matches and the track tables.
- **The coordinate-system picker searches every EPSG system.** Typing in the
  search field now looks through all current EPSG geographic, geocentric and
  projected systems in the PROJ database by code, name or area (for example
  `7854` or `mga zone 54` finds GDA2020 / MGA zone 54), instead of only the 48
  curated systems. The curated list is still what shows while the field is
  empty. New engine call: `crs::crs_catalog()`.
- **OptimizeCameras selects the adaptive lens model automatically on a block
  with ground control.** `adaptive_fitting_auto` now defaults to true: when the
  chunk has at least one control point (a referenced marker that is not a check
  point, with `use_gcp` on) and the lens is self-calibrated, the bundle
  adjustment runs adaptive fitting with the higher-order terms (k4, b1, b2, p3,
  p4) as candidates. On the real RTK test block the leave-one-out horizontal
  check error drops from 7.9 to 6.5 cm and vertical from 10.1 to 6.5 cm. Blocks
  without control points, such as camera-GNSS-only aerial surveys, solve exactly
  as before. Set `adaptive_fitting_auto=False` to keep the plain model.

- **WP-13.0: the camera model gains the higher-order tangential terms p3/p4
  (13 parameters).** `Calibration` packs f, cx, cy, b1, b2, k1..k4, p1..p4 in
  that order; p3/p4 are appended, so every pre-existing index keeps its meaning
  and old projects load with p3 = p4 = 0. The r²-weighted tangential pair
  `p3 r²(r² + 2x²) + 2 p4 r² x y` (mirrored for y) is applied by every
  projection path — CPU, Ceres autodiff, PatchMatch, depth filtering, mesh
  colouring, orthorectification, texture baking — and by the Vulkan PatchMatch
  shader, so CPU and GPU stay identical when the terms are non-zero.
  `OptimizeCameras` gains `fit_p3`/`fit_p4` (default false) and
  `fixed_params` accepts `"p3"`/`"p4"`; `Calibration.p3`/`.p4` are read-only in
  Python. doc.xml writes the two attributes only when non-zero, keeping
  pre-13 projects byte-identical.

- **`BuildOrthomosaic`'s `color_correction` is now a choice, not a Bool, and
  defaults to `"affine"`.** The accepted values are `"none"`, `"gain"` and
  `"affine"`, applied per camera per channel before seams are chosen. Affine is
  the default because the seam benchmark shows a clear improvement (seam colour
  step p90 0.0241 → 0.0214, −11%); pass `color_correction="none"` to get the
  old uncorrected product. A model that cannot be solved (one camera, no
  overlap, too few samples) logs and falls back to identity, so a single-camera
  orthomosaic still works. An old project file or script that recorded `true`
  still works: the value is read as `"gain"`, which is exactly what the Bool
  selected, and `false` reads as `"none"`. The Python binder likewise accepts a
  Bool and converts it to its text form.

- **`BuildDem` `interpolation="enabled"` now fills the area the cameras
  cover.** It used to fill only holes fully enclosed by data, which on a real
  flight is almost none of them: the nodata outside the photos' cover surrounds
  the surveyed block, so nearly every genuine hole inside it is connected to
  the raster border through invalid cells. The mode now fills holes whose cells
  lie inside the union of the enabled cameras' ground footprints (each camera's
  image border projected onto the DEM's surface plane, convex hulled per camera
  and rasterised -- NOT the convex hull of all cameras, so a gap between
  adjacent flight strips stays nodata). Cells outside every footprint stay
  nodata. `"extrapolated"` (fill everything) and `"disabled"` (fill nothing)
  are unchanged. If no footprint can be computed the builder logs a warning and
  falls back to the old interior-only rule. A georeferenced aerial DEM built
  with `enabled` therefore has fewer nodata cells, including across gaps in the
  observation raster that used to survive only because they touched the outer
  rim. The new `max_fill_distance` parameter (Float, metres, default 0 =
  unlimited) caps how far a filled cell may sit from the nearest measured cell,
  for every fill method; filled cells sag with distance (see
  `engine/LIMITATIONS.md`), so `max_fill_distance=10` suits a measurement-grade
  DEM while the orthomosaic keeps the uncapped default.

- **`BuildDepthMaps` now defaults to `filter_mode="moderate"` and
  `max_neighbors=8`.** Both changes come from the aerial-nadir quality
  benchmark (CPU, 30 images, downscale 8) and cost nothing:
  - `moderate` filtering against `mild` left **21% less hole area**, with DSM
    NMAD **0.653 → 0.574 m** and p95 error **2.51 → 2.12 m**, at no measurable
    time cost.
  - `max_neighbors=8` against `16` made the depth stage **30-40% faster**, with
    coverage, hole area and DSM accuracy equal or slightly better — a wider
    neighbourhood is search time that buys nothing on typical blocks.

  A project whose maps were built with the old defaults is rebuilt on the next
  run with defaults: `max_neighbors` is part of the depth-map fingerprint and
  the filter mode is part of a map's identity, so the stored maps do not
  describe the requested settings. That is the intended behaviour, and the task
  now logs a per-camera reason ("built from different settings, alignment or
  neighbourhood", "filtered with a different mode", …) plus the run's neighbour
  and reuse counts. `filter_mode="mild"` and `max_neighbors=16` restore the
  previous behaviour exactly; every mode and the whole `[1, 256)` neighbour
  range remain legal.
- **A pair on aligned datums no longer needs `allow_ballpark`.** An unpinned
  transform is PROJ's own pipeline, and PROJ used to be asked for a pipeline
  that PROJ itself described as a ballpark for pairs such as WGS 84 ↔ ETRS89,
  NZGD2000, GDA2020, SIRGAS 2000, NAD83(2011), OSGB36 and NTF, so `create()`
  refused them even though the real EPSG operation exists (a null shift, a
  Helmert or a grid shift). The pipeline is now built bare, so those 38 pairs
  are accepted and their numbers come from the EPSG operation PROJ picks per
  point rather than a `+proj=noop` fallback; `accuracy_m()` reports the best
  stated accuracy among the pair's real operations (1 m for ETRS89 ↔ WGS 84,
  2 m for the NAD83(2011) Helmert, 3 m for GDA2020).
- **A target whose extent is wider than the real shift is not a ballpark.**
  The refusal decision now reads a partial-intersection candidate list, not
  PROJ's default strict one. Strict containment asks an operation's area to
  contain *both* CRSs' entire extents, so WGS 84 → EPSG:3035 (ETRS89 / LAEA
  Europe) listed nothing but the world ballpark: EPSG:3035 reaches 24.6°N while
  `ETRS89 to WGS 84 (1)` (EPSG:1149) stops at 33.26°N. PROJ's per-point
  pipeline applies the 1 m operation throughout its area regardless, so
  `create()` was refusing a transform the engine runs correctly (`BuildDem` in
  EPSG:3035 works again). Pairs newly accepted without `allow_ballpark`, each
  reporting the best stated accuracy among its real operations and transforming
  per point exactly as bare PROJ does: WGS 84 / ETRS89, geographic 2D and 3D, →
  EPSG:3035; WGS 84 → EPSG:28992 (Amersfoort / RD New); WGS 84 ↔ NAD 27
  (EPSG:4267); WGS 84 ↔ NAD83 (EPSG:4269); and ETRS89 → EPSG:27700 (British
  National Grid, the OSNet ETRS89-GBR realisation) and OSGB36 → EPSG:25832.
  Nothing previously accepted is now refused. A pair with no published
  transformation at all (WGS 84 ↔ OSGB70/EPSG:4278, a custom `+ellps=` with no
  datum name) still has only a ballpark candidate and is still refused without
  `allow_ballpark`. See `engine/LIMITATIONS.md`.
- **An optional grid is not reported missing.** PROJ's `+grids=@name` means
  "use it if installed, otherwise run without it". Such a grid is now listed
  without the leading `@` and never reported under `missing_grids`, so a
  transform whose CRS carries `+nadgrids=@name` builds as it did before WP-12.4
  instead of failing with `transformation needs grid @name; install proj-data`.
- **DEMs and orthomosaics are built through the CRS engine, in any CRS.**
  `SurfaceFrame` no longer carries a hand-written Transverse Mercator series
  and a three-CRS selector; it is now the exact chain chunk-local → ECEF (the
  chunk transform) → `crs::LocalFrame` → target CRS. DEM and orthomosaic grids
  can therefore be built in any CRS PROJ knows — a national grid such as
  ETRS89 / LAEA Europe (EPSG:3035), a compound CRS, or one described by WKT —
  not just UTM or geographic lon/lat. Auto-selection for an unspecified CRS is
  still the regular 6-degree UTM rule at the chunk origin, so an existing
  project's DEM lands in exactly the same zone as before, and the change is
  numerically neutral for UTM/lon-lat output (the retired series and PROJ agree
  well inside a millimetre). `BuildDem` and `BuildOrthomosaic` keep the
  `projection` (Int, EPSG) parameter and gain `crs` (String: `"EPSG:<code>"`, a
  PROJ string or WKT); setting both to disagreeing values is a `ValueError`. A
  DEM names its CRS as `Elevation::crs` (`Orthomosaic::crs` likewise) with an
  `epsg()` compatibility accessor; doc.xml writes the EPSG code as before and
  adds a `crs_wkt` attribute only when the CRS carries one, so an old project
  (an EPSG code and nothing else) loads to the same CRS and a plain-code
  project re-saves byte-identically. `BuildOrthomosaic` now always builds on the
  DEM's own plane: a request for a different CRS no longer fails with "reproject
  the DEM first" — it is accepted, and the ortho is written in the DEM's CRS (a
  cross-CRS conversion is an export-time reprojection). The `geo::Projection`
  and `TransverseMercator` implementation is removed.

### Added

- **Imported control points are predicted on every photo.** Once a block is
  georeferenced from its camera GPS, a marker that has only a surveyed
  reference (an imported GCP, before it is adjusted) now shows a blue predicted
  flag on each photo where it lands, so you can see which target is GCP 1, 2,
  3 and drag the flag onto it. The prediction is the reference carried into the
  chunk's local frame through the georeferencing transform; a marker that
  already has an estimated position still uses that, because it is the better
  estimate. The Reference pane gains "Show photos with this marker", which
  filters the Photos dock to the photos that see the selected marker (nearest
  to the image centre first) with a "Filtered by marker <label> — Clear" chip.

- **Marker placement in the GUI.** The central area gains a Photo tab beside the
  3-D Model view: double-click a photo in the Photos dock (or use Reference >
  Place on photo) to open it, then right-click to add a marker at the cursor,
  place an existing marker, or remove a projection. A placed marker is drawn as
  a green flag; a marker with an estimated position but no projection in this
  camera is drawn as a blue flag where the engine predicts it. Drag a flag to
  move its projection (a predicted flag becomes placed). Wheel zooms about the
  cursor, drag pans, and the image opens fitted. Every edit is one undo entry
  through the command layer, and the view refuses edits while a job runs. The
  Reference pane gains Import Markers, which runs the existing `ImportMarkers`
  task on a CSV or XML file.

- **GUI update checks (automatic and manual).** Help > Check for Updates... runs
  a manual check that always reports up to date, a newer version, or the reason
  it failed; a silent startup check runs at most once every 24 hours and only
  posts a non-modal status-bar notice. The update dialog shows the release notes
  and offers Download and Install, Skip This Version, Remind Me Later and View
  on GitHub. Downloads are written to the per-user cache and must match the
  release's `SHA256SUMS` before any installer runs. Install is per platform: the
  DMG opens on macOS, the NSIS installer runs on Windows, an AppImage is
  replaced in place (old file kept as `.bak`), and a `.deb` opens in the system
  package handler. Preferences gains automatic checks (default on), the
  Stable/pre-release channel and Check Now, persisted under `updates/...`.
  `ALPHASHAPE_NO_UPDATE_CHECK=1` and `--no-update-check` disable all requests;
  the only traffic is the public GitHub Releases API and the approved download.

- **Per-photo GNSS accuracy and RTK fix status.** With `load_xmp_accuracy`,
  `AddPhotos` reads each photo's own RTK standard deviations and fix status from
  its XMP and uses them as that camera's reference accuracy. A fixed or float
  solution uses the reported deviations; any other reported status keeps the
  position but raises its accuracy to at least 0.5 m per axis. The status is
  stored as the optional `reference@rtk_flag` attribute in doc.xml and exposed
  as `Camera.reference_rtk_flag` in Python.

- **Ground control in the bundle adjustment.** `OptimizeCameras` triangulates
  markers seen in at least two aligned cameras, adds their projections to the
  adjustment, and writes the solved positions back. Referenced markers are
  control points with per-axis accuracy; markers typed `check_point` are held out
  and only measured. Marker-to-marker scale bars fix the scale of a block that has
  no georeference. `use_gcp=False` drops the marker references from the fit.
  Each observation carries its own image accuracy, so marker projections and
  tie points are weighted separately.

- **`UpdateTransform`.** Refits the chunk's georeference as one weighted
  seven-parameter similarity from the camera references and the control markers,
  reporting control and check residuals, rejected markers and the recovered
  scale (`chunk.updateTransform()` in Python; Tools > Update Transform).

- **Adaptive camera-model fitting.** `OptimizeCameras` gains `adaptive_fitting`:
  the solve starts from f, cx, cy and k1 and admits each further term (k2, the
  p1/p2 pair, k3, b1, b2, k4, the p3/p4 pair) only when a likelihood-ratio test
  and a robust-cost gain both justify it. The `fit_*` flags and the sensor's
  `fixed_params` still exclude terms. The selected terms are recorded in the
  chunk metadata.

- **Posterior covariance.** `OptimizeCameras` computes the posterior covariance
  of every camera and calibration (and of the tie points with
  `tiepoint_covariance=True`), and the project file stores it. A rank-deficient
  problem reports the covariance as invalid instead of failing.

- **GNSS antenna lever arm and boresight.** A sensor can carry the antenna's
  offset from the camera and an optional boresight. Camera GNSS references are
  then treated as antenna positions by the bundle adjustment, the alignment
  georeference and `UpdateTransform`. Python: `Chunk.set_sensor_antenna` and the
  plain-number `Chunk.set_sensor_antenna_offset(sensor, x, y, z)`.

- **Camera attitude priors.** A measured camera orientation (gimbal log or INS)
  enters the bundle adjustment as a soft prior, with heading weighted separately
  from pitch and roll.

- **Cameras placed from reference data.** `AlignFromReference` places the
  selected cameras from their GNSS position, attitude and lever arm, and
  `TriangulateTiePoints` rebuilds and triangulates the tie points with the poses
  held fixed (`chunk.alignFromReference()`, `chunk.triangulateTiePoints()`).

- **Marker tracking.** `TrackMarkers` follows markers through an image sequence
  with pyramidal Lucas-Kanade and a forward-backward check, never overwriting an
  existing projection (`chunk.trackMarkers()`).

- **Camera calibration from a chessboard.** `CalibrateCamera` detects chessboard
  corners across a sensor's photos and solves the calibration with its
  covariance, honouring the sensor's `fixed_params`. It can write an HTML or PDF
  calibration report, and `ExportSTMap` writes an undistortion STMap.

- **Calibration files and master sensors.** Calibrations load and save in
  alphashape's XML and JSON forms and import/export as OpenCV XML/YAML. A sensor
  can follow a master sensor and share its calibration in the adjustment.

- **Printable marker and calibration sheets.** Circular coded targets, checker
  crosses, AprilTag 36h11 and chessboards at exact physical size, as PDF or
  raster (`alphashape-cli --make-sheet`, Python `make_marker_sheet` /
  `make_chessboard_sheet`, Tools > Print Markers).

- **Scanned film cameras.** `DetectFiducials` and `CalibrateFiducials` find the
  fiducial marks and fit each scan's film transform; scans are resampled at load
  time into a film-normalised frame so every later step runs unchanged.

- **Project layouts.** A project can be saved as one `.psz` file as well as the
  directory layout. Photo paths are stored relative to the project when
  possible, a missing photo is a warning on load, and the project has a cache
  directory and a lock file.

- **Job database and `RunScript`.** Jobs are recorded in a SQLite database (with
  a JSON-lines fallback), and the `RunScript` task runs a Python script against
  the open project with a timeout (`Document.run_script`).

- **Python bindings for the full data model.** Chunks, frames, marker groups,
  scale bars, shapes and the remaining containers are scriptable, and every
  change made from Python is undoable.

- **GUI: reference pane and dialogs.** A reference pane lists camera and marker
  references with their errors and inline editing. New dialogs: a CRS picker,
  Reference Settings, Camera Calibration (initial and adjusted values, sigmas,
  correlations, GNSS/INS mount), Detect Markers with a target preview, Detect
  Fiducials and Print Markers.

- **GUI: region box gizmo and Transform Object.** The reconstruction region can
  be dragged and rotated in the viewport, or edited numerically; Tools gains
  Transform Object, Update Transform and Reset Transform.

- **GUI: time and memory estimates.** Task dialogs show an estimated run time
  that learns from the machine's past jobs, and warn when a task is expected to
  need more than 75 % of the RAM.

- **Orthomosaic seam and hole options.** `BuildOrthomosaic` gains an opt-in
  gradient-matching seam term (`seam_gradient_weight`) with a small-region merge
  (`seam_min_region`), and `hole_fill_method="texture"` fills interior holes by
  exemplar texture synthesis. The defaults leave the output unchanged.

- **Quality benchmark: real RTK ground-control block.** `tools/bench` gains the
  `gcp-rtk` dataset, a leave-one-out check-point protocol on a real RTK drone
  survey, plus a `reps` input that repeats a run and reports every repetition
  with its median and range, and an `optimize_params` input for camera-model
  experiments.

- **WP-11.8: frames, camera groups and stations, camera selection and frame
  statistics.** `AddPhotos` gains `group_by_folder` (one folder-typed camera
  group per source directory, labelled with the directory name), `recursive`
  (a directory entry imports the images below it, sorted, image extensions
  only) and `substitute` (ordered `old=new` pairs applied to imported camera
  labels); every existing default is unchanged. `group_cameras(chunk, type)`
  rebuilds the grouping by sensor station (serial when present, otherwise
  make + model), by the frame's parent directory, or clears it with `none`;
  the bulk edit is an undoable command and `Chunk.group_cameras(group_type)`
  exposes it in Python. `Camera::selected` now persists as the optional
  `selected` attribute, so files without it load every camera as unselected.
  `Chunk.frame_stats()` / `compute_frame_stats()` reports the enabled camera
  centre bounding box (local and, on a georeferenced chunk, world), the median
  nearest-neighbour distance times two as the mean capture distance, and the
  camera, enabled, aligned, frame and group counts.

- **WP-13.9: `RefineMarkers`, multi-view consensus refinement.**
  The decision unit is the marker, not an individual patch: the task
  triangulates the marker from its projections (DLT + Gauss-Newton), fits the
  local target plane from nearby tie/cloud points, searches a depth range
  proportional to the physical target radius, and scores every view with
  zero-mean NCC against a reference view at the same physical plane patch.
  Views within `correlation_margin` of the best correlation and above
  `min_correlation` form the consensus; their projections are refined with
  translation-only Lucas-Kanade and outliers are removed when
  `remove_invalid` is set. Markers with fewer than two aligned views fall back
  to a 2-D refiner chosen by local structure (ellipse fit for circular
  targets, saddle fit for crosses). The run is one undoable
  `CommandTransaction("Refine Markers")`; marker work is parallel and the
  mutations are applied serially in marker order. `chunk.refineMarkers(...)`
  exposes it in Python.

- **WP-13.8: `DetectMarkers`, cross targets and non-coded targets.**
  `detect_crosses()` finds both printed cross styles: a checker (bowtie) target
  from its intensity saddle, refined by a weighted quadratic fit, and a bar
  cross from Hessian ridge points (Steger 1998) paired by near-orthogonal
  straight-line fits. The `DetectMarkers` task covers `Circular12/14/16/20`,
  non-coded `Circular`, `Cross` and six published AprilTag families, maps
  `tolerance` to each decoder's Hamming budget, supports inverted targets,
  camera masks, per-camera frame filters, non-maximum suppression and an
  automatic 4096-pixel downscale with full-resolution centre refinement. Coded
  targets resolve by the `target <code>` label; non-coded detections attach to
  the nearest projected marker within `maximum_residual` or become a new
  `point N` marker. The whole run is one undoable `CommandTransaction`, and
  `chunk.detectMarkers(...)` exposes it in Python. `decode_circular()` gains an
  overload that reuses a caller-computed gradient field.

- **WP-13.6: circular coded targets.** Our own concentric target design: a
  centre dot (black = parity 1, white = parity 0) out to 0.25 R, a white gap to
  0.5 R, an N-sector coding ring (0.5–0.85 R, black = 1, sector 0 at image-up
  and sectors advancing clockwise), a white gap to 0.9 R and a black border
  ring to R, with a white quiet zone beyond. Ring codes are a greedy lexicode
  over canonical cyclic rotations with minimum Hamming distance 3 between all
  rotations of all words; table sizes are 13 (N=12), 41 (N=14), 125 (N=16) and
  1202 (N=20), and the code id packs the ring index and centre parity as
  `2 * ring_index + parity`. `decode_circular()` locates the outer border from
  either the centre-dot or border blob reported by the WP-13.5 detector,
  estimates the ring's angular phase, samples the sectors, applies an Otsu
  threshold and accepts a table match within `max_hamming` (default 0, exact;
  clamped to one). Distance 3 between all rotations already makes the nearest
  code unique, so there is no runner-up margin. Structural checks reject
  sectors near the threshold, rings lacking both intensity classes, and
  non-uniform inner-gap or border annuli. The checked-in tables
  (`engine/tests/fixtures/markers/circular_codes_N*.txt`) are produced by
  `tools/markers/make_circular_codes.py`; a test proves the C++ generator
  reproduces them byte for byte. Known limitations: for a target with a white
  centre dot (parity 0) the reported centre is the outer-border ellipse centre,
  which is less accurate under heavy blur than the centre-dot fit used for
  parity 1; and the ellipse centre is biased for strongly tilted targets under
  perspective projection. The 0.05 R outer white gap is too narrow to survive a
  realistic blur, so the wide inner white gap is the validation light
  reference.

- **WP-13.5: automatic marker detection.** `detect_blobs()` finds circular
  targets with the scale-normalised Hessian determinant (Steger 1998) over a
  geometric scale series, 3x3x3 non-maximum suppression, subpixel boundary
  points along 64 radial gradient rays (parabolic peak interpolation) and a
  weighted direct ellipse fit (Fitzgibbon, Pilu & Fisher 1999, numerically
  stable Halir/Flusser split form). Each result carries the ellipse centre,
  semi-major radius, major-axis angle and axis ratio; the fit is refined by
  iterating the radial search (dropping rays more than 3 MAD off the fit) and
  duplicates are merged by bounding-circle IoU. `detect_quads()` thresholds
  against a local box mean, traces the component's outer contour, simplifies it
  with Douglas-Peucker, uses the simplified quad's orientation for an oriented
  bounding rectangle of the contour (robust to a rounded corner being cut),
  locates each side's edge points at the half-intensity crossing, fits the
  sides by gradient-weighted total least squares and intersects adjacent sides
  for subpixel corners, rejecting non-convex or over-elongated quads.
  `refine_ellipse_center()`
  re-runs the subpixel centre estimate and `fit_ellipse()` exposes the direct
  fit. Detected pixels use the engine's pixel-centre convention, the same one
  `project_marker()` uses.

- **WP-13.4: manual marker placement, the projection API and marker
  import/export.** `project_marker()` maps a chunk-local point through a camera
  and returns `nullopt` when the camera is unaligned, a Frame-model point is at
  or behind the image plane (a fisheye maps the whole sphere and is left to the
  lens model), or the pixel is outside the frame (an optional `clip_to_image`
  flag relaxes the last condition). New undoable model commands
  place a marker (auto-labelling `"point N"` and rejecting duplicate labels),
  add a marker together with a projection, move a projection, remove one
  projection (deleting the marker with its last projection only when asked) and
  set a marker's 3-D position; each restores the marker containers and id
  counter exactly on undo. `ImportMarkers`/`ExportMarkers` move projections to
  and from `marker,camera,u,v` CSV or `<markers>/<marker>/<projection>` XML at
  full double round-trip precision, with cameras matched by exact label and an
  atomic, line-reporting import; both ends refuse ambiguous camera labels and
  the exporter refuses duplicate marker labels. Python gains `Chunk.addMarker`,
  `setMarkerProjection`, `removeMarkerProjection`, `importMarkers` and
  `exportMarkers`; every mutation runs through the command layer. A marker
  reference is either an id or a label, never "label or id", so a marker
  labelled "5" cannot capture an edit meant for marker id 5.

- **WP-13.3: XMP reference completion.** The EXIF reader now also returns the
  XMP packet from a JPEG APP1 segment or TIFF tag 700, and `AddPhotos` reads
  DJI-style `drone-dji` position, gimbal attitude and RTK accuracy from it.
  XMP position fills a camera's reference only when EXIF GPS is absent, so EXIF
  stays primary; `load_xmp_orientation` stores the gimbal (or airframe)
  attitude in the chunk's rotation order, and `load_xmp_accuracy` uses only the
  34/50 (float/fixed) RTK solution's `RtkStdLon/Lat/Hgt` as the per-axis
  accuracy. Gimbal angles are converted through matrices: the DJI camera frame
  is composed explicitly and the fixed nadir mount is undone, rather than
  remapping each angle component, so a nonzero roll at an off-axis pitch stays
  correct. When the camera slot is projected the heading is turned from true
  north to grid north by the meridian convergence. `convert_reference` now
  carries `camera.reference.orientation_deg` with the slot as well, so changing
  that slot keeps every heading pointing where it physically did.
  `load_xmp_calibration` is accepted for forward compatibility but `DewarpData`
  is not applied yet. The scanner is a small prefix-agnostic attribute/element
  scan, not an XML library, and a malformed packet never throws.

- **WP-13.2: `ImportReference` and `ExportReference`.** Reference data now
  round-trips through CSV, whitespace-delimited TXT and the common
  photogrammetry reference XML, in the task registry, the Python
  `chunk.importReference(...)`/`chunk.exportReference(...)` shortcuts and
  doc.xml. The importer maps header synonyms automatically (`label|name|id`,
  `x|easting|e|lon|longitude`, …) or takes an explicit `columns` list, handles
  RFC 4180 quoting, decimal commas, Latin-1 labels, skipped preamble rows and
  per-axis sigmas; a `crs` value such as `EPSG:4326` converts lon/lat/alt into
  the chunk CRS, and rotation columns (yaw/pitch/roll or omega/phi/kappa) are
  stored as `CameraReference::orientation_deg`. Unmatched labels create markers
  (`create_markers`), and `apply=false` validates without mutating. The exporter
  writes the WP-13.1 reference table with a configurable column order and
  precision, including scale bars. Duplicate labels and malformed numbers name
  the offending line. Camera reference orientations persist as optional
  `yaw`/`pitch`/`roll` attributes on the existing `<reference>` element, so
  projects without them stay byte-identical.
- **Adaptive min+margin multi-view cost aggregation for PatchMatch depth maps
  (Q2).** `BuildDepthMaps` gains `cost_margin` (Float, default `0.0`;
  accepted range `[0, 2]`, on the selected cost's interval: intensity
  `(1 - ZNCC)` in `[0, 2]`, census in `[0, 1]`). Previously the multi-view cost
  was the mean of the `best_k` smallest per-neighbour costs, so a neighbour
  that cannot see the surface (a half-occluded view) could drag a correct
  hypothesis's average up and cross `max_cost`. With a margin, only the sorted
  entries within `best_k`-best cost `+ cost_margin` enter the average — an
  adaptive k between 1 and `min(best_k, votes)` — so an occluded view falls
  outside while several agreeing views still all count. The rule follows the
  view-selection argument of Galliani, Lasinger and Schindler (2015, §3.3),
  Bleyer, Rhemann and Rother (2011) and Schönberger et al. (2016). It is
  implemented identically on the CPU and in the Vulkan kernel (one float
  appended to the push-constant block, 84 → 88 bytes). `0.0` reproduces the
  previous mean bit-for-bit on both paths and is not folded into the depth-map
  fingerprint, so existing maps stay reusable; a non-zero margin is folded.
  Default off pending the quality benchmark.

- **Multi-view consensus ghosting filter for BuildOrthomosaic (Q4).** New
  `ghosting_filter` parameter (Bool, default `false` while the quality
  benchmark decides the shipping default). Moving objects — cars, people,
  transient shadows — seen by only a minority of overlapping views are found
  before the seams are chosen: at three scales (1x, 4x, 16x) each cell is
  compared with the per-channel median of the cameras valid there, and a camera
  further than a robust (MAD) distance plus an absolute grey floor has its cells
  marked deviant. Per tile the mask is closed then opened and small components
  are dropped (a camera takes part in a coarse cell only when it covers at least
  half of it, so a sliver of coverage is not compared as a full view). The seam
  labeller pays an extra `avoid_cost` on a deviant cell (larger than one
  smoothness edge, and never charged when the camera is the only valid view, so
  no hole appears); its one full-resolution alpha-expansion pass is bounded to
  the marked cells' bounding box grown by 32 cells and skipped when nothing is
  marked, its pair terms are truncated to stay submodular, and each move is
  accepted only when the true energy falls. Average blending drops deviant
  cameras from the mean, and only label islands touching a deviant region are
  relabelled afterwards, preferring a non-deviant neighbour. The formulation
  follows robust multi-view deghosting and moving-object removal in mosaics
  (Jacobs, Loscos & Ward 2008; Gallagher 2005; Davis 1998; Uyttendaele, Eden &
  Szeliski 2001). New `engine/src/common/algorithm/ortho/ghosting.*`; the masks
  and their scratch planes are counted in the block memory estimate and an INFO
  line reports marked cells and removed speckles.

- **WP-13.1: chunk reference settings, check points and the reference table
  (M13).** A chunk now carries `ReferenceSettings` — the six observation
  accuracies (camera location/rotation, marker location/projection, scale bar,
  tie point) plus `use_gcp` — exposed in Python under the public API names
  (`chunk.camera_location_accuracy`, …) and edited through the undoable
  "Set Reference Settings" command, which rejects non-positive values.
  Non-default settings persist under a `<reference>` element in doc.xml using
  those same snake_case names; a default chunk writes no element, so existing
  projects stay byte-identical. Markers gain a free-form meta map whose `"type"`
  key is `"gcp"` or `"check_point"` (absent = gcp), and
  `reference::build_reference_table(chunk, display_crs)` reports one row per
  camera/marker with source, estimated, signed error, sigma and capture
  distance, together with `control_count()` (markers excluding check points).
  `chunk.reference_table()` in Python returns the same rows as dicts.

- **Robust per-cell height fusion for BuildDem (Q3).** `BuildDem` gains `fusion`
  (string, default `"median"`; the other value is `"robust"`). The default keeps
  the historical per-cell median and its output byte-for-byte. With `"robust"`,
  a cell's measured observations are sorted (height, then confidence) and fused
  with a Tukey biweight M-estimate: the scale is 1.4826 times the cell's MAD,
  floored at a quarter of the cell size; when a cell holds at least five
  observations the estimator keeps at least the central 70% by rank around the
  median (never fewer than three), then extends the set outward while the
  biweight still accepts an observation at its cutoff, so a clean cell keeps
  all its redundancy while a gross outlier stays out; two IRLS steps then
  refine the centre with
  per-observation weights of confidence times the biweight (c = 4.685). The
  cell's TGV data weight becomes the sum of the final weights, reduced by an
  agreement factor when the kept set's weighted RMS residual is large relative
  to twice the scale floor, so trimmed or rejected samples do not count and a
  disagreement-heavy cell weighs less. Repaired depth samples still never enter
  the estimate: a cell with any measurement fuses measurements only, and a cell
  with none keeps the repaired median. Unknown values are rejected like the
  other BuildDem string options. The estimator lives in `cell_fusion.hpp/.cpp`.

- **Per-camera, per-channel affine colour correction for the orthomosaic.**
  `BuildOrthomosaic`'s `color_correction="affine"` fits `I' = a_c I + b_c` per
  camera per channel, jointly over all cameras, from observations of the SAME
  3-D surface point seen by several cameras: a coarse lattice of DEM cells is
  projected into every camera with the rectifier's own occlusion test and each
  point's colour is read bilinearly from that photograph. The residual is the
  disagreement of the two corrected colours and the fit uses an IRLS Cauchy loss
  (Cauchy 1824), so a moving object, a specular highlight or an occlusion — each a
  large residual on a minority of points — cannot drag the result; a weak prior
  pulls `a` toward 1 and `b` toward 0. The model is gauged to mean gain 1 and mean
  offset 0 and clamped only AFTER that, and it is applied to each camera's
  rectified pixels BEFORE the seam labeller runs, so seams are chosen on corrected
  colours and a block-wise mosaic applies the same whole-flight model in every
  block. The form follows joint radiometric alignment in the published literature
  (Goldman & Chen 2005; Xiong & Pulli 2010) on top of the gain model Brown & Lowe
  (2007) give. New `engine/src/common/algorithm/ortho/colour_model.*`; the
  visibility test it reuses is exposed as `ortho::project_surface_point()`.

- **Post-filter depth-map hole repair.** `BuildDepthMaps` gains `repair_holes`
  (bool, default `false`) and `repair_max_area` (int pixels, default `2000`).
  When enabled, after the cross-view consistency filter each depth map's
  invalid 4-connected components are examined: a component no larger than
  `repair_max_area`, with at least 75% of its perimeter on measured pixels, is
  refilled from a robust plane fitted to that boundary in camera space (RANSAC,
  then a least-squares refit on the inliers) when at least 70% of the boundary
  points lie within 1% of the boundary's mean depth of the same plane, that
  fraction being re-checked against the refitted plane. The ring is also checked
  for coherence: a step whose far side owns only a contiguous arc of the ring
  (more than 10%, or whose outliers sit one-sided on the plane) is rejected,
  because the fraction alone would let the near plane bridge it. Each hole pixel
  is filled by intersecting its viewing ray with the plane and receives the
  plane normal and a `kDepthRepairedFlag` provenance bit (`flags`, depth-map
  sidecar ADM3), so later stages can tell a repaired pixel from a measured one;
  the repaired confidence is `0`, because the filter can keep a measured pixel
  at `0` too, so a value could never carry that distinction. A repaired sample
  never outvotes a measured one: BuildDem's per-cell median ignores repaired
  samples where a cell has any measured sample (they still fill a cell nothing
  measured), and point-cloud fusion weights each repaired sample at a fraction
  of a measured sample's. The pass does nothing when `filter_mode` is
  "disabled": those holes are genuine no-data, not filter artefacts. The fill is
  bounded: a depth
  outside the range the hole's own ring measured (plus 1%), or an intersection
  at less than ~3 degrees to the plane, is left empty, so a near-edge-on plane
  cannot write a depth far outside the surface. A hole straddling a depth
  discontinuity, an oversized hole, or one cut off by the map border is left
  empty. The two parameters are folded into the depth-map fingerprint only when
  repair actually runs, so existing maps stay reusable. The pass runs on the
  filtered map in both the CPU and GPU depth paths.

- **Project format v4 and depth-map sidecar ADM3.** The depth-map sidecar gains
  an optional per-pixel provenance byte (`flags`: bit 0 = repaired by the pass
  above) and moves ADM2 -> ADM3. ADM1 and ADM2 are still read, and an ADM2 map
  decodes with every pixel measured, so no migration is needed. The doc.xml
  version is bumped to 4 only so an older build reports "newer than this build
  supports" instead of a header error.

- **GeoTIFF GeoKeys carry a full CRS.** The GeoTIFF writer now records the
  chunk's `crs::CoordinateSystem`, not just an EPSG number: an authority-coded
  CRS is written as its type key plus a name citation, while a custom CRS with
  no EPSG code is written as user-defined (32767) with its complete WKT2
  definition in `GeoAsciiParamsTag`/`PCSCitationGeoKey` (GDAL's convention).
  A vertical, geocentric or compound CRS (and any code above 65535, which the
  16-bit type key cannot hold) is never written as a horizontal code: it is
  user-defined 32767 with its full WKT2 citation. The reader prefers a real
  projected code, then a real geographic one, then citation WKT (PCS, then
  geographic, then `GTCitationGeoKey`, accepting GDAL's and ArcGIS's
  `ESRI PE String = ` prefix), then the local frame. The DEM and orthomosaic
  sidecars and the export tasks pass the asset's CRS through and restore it on
  load, so a custom-WKT grid round-trips through a GeoTIFF; a malformed stored
  WKT now fails the export/save with a message naming it instead of writing a
  silently local file. `GeoTiffOptions` keeps `epsg` as the fallback when no
  `CoordinateSystem` is supplied, and `GeoTiffInfo` gains the decoded CRS
  beside the existing `epsg`.

- **Python `CoordinateSystem` and `Chunk.crs` (WP-12.11).** The bindings expose
  the CRS engine as a value type: `CoordinateSystem(epsg)` / `CoordinateSystem()`
  for the local frame, `CoordinateSystem(wkt=..., proj=..., name=...)`,
  `CoordinateSystem.init(name)` over the built-in list, and the
  `name` / `authority` / `epsg` (None when absent) / `wkt` properties plus
  `toWKT()` and `toProj4()`. `__eq__` is PROJ equivalence rather than string
  identity, so two definitions of one CRS compare equal, and `repr` is
  `<CoordinateSystem 'WGS 84 / UTM zone 33N'>`. `listBuiltinCRS()` returns the
  curated 48-name list; `addGeoid(path)` / `listGeoids()` expose the process
  geoid registry (a custom grid is referenced where it is, never copied or
  downloaded). `Chunk.crs` reads and writes the engine CRS; assignment runs
  the same "Set Chunk CRS" command the GUI uses and then discards it (the GUI
  owns the document's undo history, and Metashape's Python API has no undo).
  It only relabels the chunk — no reference, pose, tie point or asset is
  transformed — and assigning an unset `CoordinateSystem()` clears the chunk
  to LOCAL. The legacy `crs_epsg` setter routes through that same command, and
  `__hash__` is disabled because `__eq__` is PROJ equivalence. There is no `datumTransform()`: the engine lists candidate
  operations per CRS pair (`available_transformations`) and pins one with
  `with_transformation`, but no single "preferred" operation exists to report.
  `BuildDem`'s `projection` (EPSG int) and `crs` (text) parameters are covered
  by the new `python_crs` test.

- **Raster reprojection and CRS-aware DEM/ortho export.** `ExportDem` and
  `ExportOrthomosaic` gain `projection` (Int EPSG code), `crs` (String: an
  `EPSG:<code>`, a PROJ string or WKT; setting both to disagreeing values is a
  `ValueError`) and `resolution` (Float in TARGET-CRS units, 0 keeps the ground
  sample distance). A target CRS reprojects the raster on the fly and the
  GeoTIFF's georeferencing and world file are written in that CRS. The new
  `model/raster/reproject.{hpp,cpp}` drives the mapping from the TARGET grid:
  the extent comes from a densified source boundary (21 points per edge, so a
  bowed projected edge is not clipped), the default cell is the source ground
  sample distance measured at the raster centre, and every target cell centre is
  inverse-transformed back to the source. The transform is evaluated exactly only
  on a coarse control lattice (16 px), bilinearly interpolated in between, and
  the spacing is halved until a midpoint check against exact transforms agrees to
  0.1 source pixels — else the exact per-pixel mapping is used. Float rasters
  (DEMs) resample bilinearly and nodata-aware: tags that are out of bounds, the
  `nodata` sentinel or non-finite carry no weight, the remaining weights
  renormalise, and a cell whose valid weight is under one half is written as
  nodata, so a hole stays a hole and never becomes a blended value. 8-bit rasters
  (orthomosaics) always resample nearest, because a blended colour was never
  photographed. An identical CRS is a bit-identical copy with no PROJ call; a
  same-CRS request at a different `resolution` keeps the source's north-west
  corner rather than snapping the origin to a multiple of the cell, so a real
  georeference is never shifted and no blank border row appears. A geographic
  target takes `resolution` in DEGREES, and a value that is plainly metres (a
  hundredth of a degree or more against a metre-scale source) is refused with
  the degree value to pass instead; a request that would leave a grid smaller
  than 2x2 cells is refused too. Float rasters keep every channel, and a lattice
  cell whose corner a refused transform poisons falls back to the exact
  per-pixel mapping instead of blanking all 16x16 pixels. Rows are produced in
  bands and the output is checked against the machine's memory budget before it
  is allocated. `BuildOrthomosaic` with a `crs` different from
  the DEM's now reprojects the DEM surface once and builds directly in that CRS,
  so the photographs are sampled in the requested projection exactly once
  (previously the mosaic always landed on the DEM's plane and the request was
  only honoured at export). With `surface_data="model"` the DSM is rasterised
  straight into the requested CRS, so no DEM reprojection is paid for; the
  elevation case checks the source DEM plus its reprojected copy against the
  memory budget before allocating. `BuildDem` already built directly in the
  requested CRS.

- **Per-camera gain compensation for the orthomosaic.** `BuildOrthomosaic` gains
  a `color_correction` parameter, now selected as `"gain"` (affine is the
  default; see Changed). When set, one brightness gain
  per camera per channel is solved over the whole flight (Brown & Lowe 2007,
  "Automatic Panoramic Image Stitching using Invariant Features", section 6):
  each gain minimises a sum over overlapping camera pairs of a data term that
  drives overlapping photographs to agree and a prior that keeps a gain near 1,
  giving a small symmetric positive-definite system solved by Cholesky per
  channel. The gains are estimated ONCE on a coarse whole-grid lattice before any
  block is processed, so a block-wise mosaic applies exactly the same multiplier
  as a whole-grid one and no block border disagrees. Gains are solved and applied
  on stored (sRGB-encoded) values — the pipeline never decodes, and the defect
  being removed is a step in the stored mosaic — so no colour-space conversion is
  introduced. New `engine/src/common/algorithm/ortho/gain.*`.

- **Orthomosaic colour-consistency metrics (bench).** `tools/bench/metrics.py`
  gains two metrics that measure the brightness steps between photographs in an
  orthomosaic, computed without any engine change. `seam_step` is a
  reference-free measure: the GeoTIFF export carries no seam labels, so it scans
  every interior row/column boundary for a coherent brightness step between two
  flat 3-cell windows and reports the median step (and its maximum) as a fraction
  of full scale. `colour_error` is reference-based: after a single global
  per-channel affine fit against the published reference orthomosaic — which
  absorbs a white-balance difference — it reports the median and p90 local
  residual, so a spatially varying gain error is what shows up. Both are reported
  in the metrics JSON and the report and are deliberately not yet gated. A third
  dispatch input, `ortho_params` beside `depth_params` and `dem_params`, lets a
  `BuildOrthomosaic` configuration be measured against a control run.

- **Reference data conversion and rotation orders.** `convert_reference`
  (`common/algorithm/reference/convert_reference.hpp`) rewrites a chunk's camera
  and/or marker reference positions into a target CRS and relabels the
  `camera_crs`/`marker_crs` slot, so an imported lon/lat/alt campaign can be
  expressed in a UTM zone (or the reverse) without touching poses, tie points or
  assets. Horizontal positions go through `CrsTransform`; heights go through
  `VerticalTransform` whenever either slot carries a vertical datum. The route
  follows the datum, not the store: an EPSG vertical CRS always uses PROJ's
  compound pipeline (exact `cs2cs` agreement, and a store grid never shadows
  it), while a datum with no EPSG code uses the store's grid and applies
  `H = h - N`, evaluating N in that grid's own horizontal reference (its
  `horizontal_epsg`, persisted in doc.xml; EPSG:4979 when unset). An absent
  height stays absent. Accuracies are measurement weights in metres and are
  carried unchanged. The conversion is
  all-or-nothing (a point outside the target's area of use fails the call and
  leaves the chunk untouched) and undoable as one `Convert Camera/Marker
  References` step.

  `model/crs/euler.hpp` adds the six Tait-Bryan rotation orders (`XYZ` ...
  `ZYX`, default `ZYX`), intrinsic and active with degrees at the API and the
  `yaw`/`pitch`/`roll` fields taken as the first/second/third axis of the order.
  The chunk meta key `reference/rotation_order` selects the order; an unknown
  value is reported rather than defaulted. Gimbal lock is defined and tested:
  the middle angle stays at ±90°, `roll` becomes 0 and the whole remaining
  rotation is carried by `yaw`. `convert_orientation` re-expresses a
  camera-to-world orientation in the target CRS's local axes, so a camera
  heading true north in geographic reads the meridian convergence
  (`γ = atan(tan Δλ · sin φ)`) as its grid yaw.

- **Local tangent frames and per-object CRS slots.** A `LocalFrame`
  (`model/crs/local_frame.hpp`) anchors chunk-local Cartesian coordinates in an
  ECEF point and an explicit local-to-ECEF rotation, then converts to and from
  any CRS in `crs::CoordinateSystem`: local -> ECEF, ECEF -> geodetic by an
  iterated Bowring inversion, geodetic -> target by PROJ (a geocentric target
  needs no conversion). The conversion is exact, not a small-angle
  approximation: it is done in doubles with the geodetic leg iterated, and a
  point within 500 km of the anchor round-trips inside a micrometre. PROJ's own
  `+proj=cart` inverse is deliberately not used there -- it loses millimetres at
  ECEF magnitudes. `transform()` gives the 4x4 affine form -- exact for a
  geocentric CRS, the anchor linearisation for a curved one -- and
  `transformationMatrix()` its inverse.

  A `Chunk` now carries three independent per-object CRS slots:
  `camera_crs` (camera references), `marker_crs` (marker references) and
  `world_crs` (chunk geometry as displayed or exported). Each follows
  `chunk.crs` until set explicitly, and setting one only relabels which CRS the
  numbers are read in -- no coordinate is ever transformed behind your back.
  The slots are written to doc.xml as separate `<camera_crs>`, `<marker_crs>`
  and `<world_crs>` elements, and only when set, so a project without them
  loads and re-saves byte-identically; the reader treats absent elements as
  "follow the chunk CRS". Georeferencing now sets `camera_crs` and `world_crs`
  to the WGS 84 coordinate system it fits to. Converting the data itself to a
  target CRS is a separate, explicit step (WP-12.7).

- **Geoid grids and vertical datums.** A project can carry geoid models —
  EGM96 and EGM2008 when `proj-data` has installed them, and any custom grid a
  user adds — and convert between ellipsoidal and orthometric heights. A
  geoid grid is evaluated through PROJ's `+proj=vgridshift` step, which is the
  same code `cs2cs EPSG:4979 EPSG:5773` runs, with a direct GeoTIFF read plus
  Catmull–Rom bicubic interpolation as the fallback; the two agree at the grid
  nodes, and the off-node difference is the grid's own curvature because PROJ
  interpolates bilinearly (see `engine/LIMITATIONS.md`). Outside a grid's
  coverage every entry point returns "no value" rather than extrapolating, and
  nothing is downloaded. `GeoidStore` writes a project's grids and their index
  to `<project>.files/geoids/`, and a project that names a geoid it does not
  carry fails to load, naming it, instead of silently treating its orthometric
  heights as ellipsoidal. Heights convert as `H = h − N`; when a vertical datum
  is EPSG-defined, PROJ builds the whole compound pipeline
  (`EPSG:4979` → `EPSG:32633+5773`), and a custom grid is applied after the
  horizontal transform. The vertical datum persists in doc.xml as a
  `<vertical>` child of `<crs>`, written only when one is set. Accuracy is
  checked against NGS's published USGG2012 geoid heights at 50 CONUS points
  (EGM2008 RMSE 0.026 m, EGM96 0.284 m), skipping when the full grid is not
  installed.
- **Exact natural-neighbour hole filling in Build DEM.** Holes bordered by at
  most `sibson_exact_max_sites` data cells (new `BuildDem` parameter; off by
  default until the quality benchmark confirms it, 20 000 is a sensible value)
  can now be filled with exact Sibson
  interpolation: the bordering cells are triangulated (incremental Delaunay
  with exact orientation and in-circle predicates), and each hole cell takes
  the area-weighted average of its natural neighbours. Planes are reproduced
  exactly, so the small step the grid approximation could leave at the edge of
  a hole is gone. Larger holes and the orthomosaic keep the grid approximation.

- **Datum transformations can be listed, chosen and pinned.** A coordinate
  system now reports every datum shift PROJ knows to a target CRS —
  `CoordinateSystem::available_transformations()` — with each operation's
  authority code, stated accuracy, ballpark flag, grids and pipeline text,
  ordered by increasing accuracy with unknown accuracy last. That order is
  accuracy-sorted, not PROJ's own per-point pick: no single entry is "the one
  PROJ would use", because PROJ chooses per point by area of use.
  `CoordinateSystem::with_transformation()` turns one of those entries into a
  CRS bound to the operation's hub (a WKT2 `BOUNDCRS`), so a transform built
  from it applies exactly that shift instead of re-deriving one: that is how a
  caller says "use the 7-parameter Helmert" or "use the NTv2 grid" and gets it.
  A missing grid is never downloaded and never silently downgraded to a
  ballpark: the operation stays in the list with the grid named under
  `missing_grids`, and applying it throws
  `transformation needs grid <name>; install proj-data`, which also replaces
  PROJ's opaque "File not found" on the plain `CrsTransform::create()` path.
  `+towgs84` in a CRS definition is honoured by PROJ and needs no special
  handling. The Helmert shifts are checked against the worked examples and
  formulas of IOGP Publication 373-7-2 to a millimetre; the grid cases skip,
  naming the grid, where it is not installed. The macOS and Windows packages
  still ship only a subset of the PROJ grids, so some national shifts need
  `proj-data` installed (see `engine/LIMITATIONS.md`).

- **`BuildDepthMaps` exposes `best_k` and `min_texture_stddev`.** Two
  `PatchMatchOptions` fields that were previously fixed are now declared task
  parameters. `best_k` (Int, default 0) sets how many per-neighbour costs the
  multi-view cost averages: 0 keeps the historical `ceil(n/2)`, 1 trusts the
  single best neighbour. `min_texture_stddev` (Float, default 1/255) is the
  intensity standard deviation below which a window is not matched and so keeps
  no depth; lowering it matches windows that were previously skipped. Both are
  honoured by the CPU and GPU search paths. Each is folded into a depth map's
  fingerprint only when it differs from its default, so existing maps stay
  reusable; out-of-range values are rejected before the chunk is touched.

### Fixed

- **Tasks planned their memory against the machine's total RAM, not what was
  actually free, so a busy machine swapped instead of coarsening.** The task
  memory budget was a flat 60 % of physical RAM, ignoring what other programs
  already held. On a 16 GB machine with a virtual machine holding ~8 GB and
  browsers open, Build Orthomosaic planned an 8.3-9.5 GB peak against a 9.6 GB
  budget; the process ended up with an 11 GB footprint almost entirely
  compressed and swapped (16 GB of swap in use) and the ortho ran at about one
  block per minute, 3.3 hours in total. The budget is now
  `min(60 % of total, 85 % of (available + this process's resident memory))`,
  where "available" is the memory the OS could hand out right now without
  swapping (Linux `MemAvailable`, macOS free + file-backed + purgeable pages,
  Windows `ullAvailPhys`). The process's own resident memory is added
  back because memory it already holds is not "used by others". A floor of
  `min(1 GiB, 60 % of total)` keeps a momentarily busy machine from producing an
  absurd plan, and when availability cannot be read the old 60 %-of-total rule
  still applies. The `ALPHASHAPE_MEMORY_BUDGET_MB` environment variable still
  forces a fixed budget, unchanged. The Build Orthomosaic log line and its
  refusals now say when the available-memory term was the binding one, e.g.
  "memory budget 4.1 GB (limited by available memory: 4.8 GB free of 16.0 GB)".
- **A project with large depth maps could not be saved.** The project container
  is a zip, and the writer refused any entry, offset or entry count that did not
  fit the classic 32/16-bit zip fields, so a project whose depth maps pushed an
  entry or the archive past 4 GiB failed to save with "entry exceeds 4 GiB
  (Zip64 not supported yet)" — losing the depth maps and everything built after
  them. The project file now uses Zip64 (PKWARE APPNOTE 4.5.3) when a size,
  offset or entry count overflows: the overflowing field holds the sentinel and
  the real value moves into a Zip64 extra field or the Zip64 end-of-central-
  directory records. An archive that fits the classic fields is written exactly
  as before, byte for byte, and the reader accepts both. The zlib calls are also
  chunked, so a single entry larger than 4 GiB compresses and decompresses
  correctly (zlib's `uInt` is 32-bit, and `uLong` is 32-bit on Windows).
- **Align Photos could not estimate the lens, so a distorted block bent.** The
  incremental alignment always held every camera intrinsic at its input value,
  so a block shot through a strong-distortion lens and seeded from EXIF (focal
  length, zero distortion) was reconstructed with the wrong camera model. On a
  214-photo drone block the block bent by tens of metres: camera heights ranged
  over -14 to 142 m for a flight at 84-96 m, and georeferencing to the GPS
  positions gave a 36.6 m RMS error, against 1.55 m with the correct lens.
  AlignCameras has a new `fit_intrinsics` option that refines each sensor's
  focal length, principal point and low-order radial/tangential distortion
  during its global bundle adjustments, once enough of that sensor's cameras
  are registered, with guards that revert a diverging lens. It is off by
  default: on the quality benches, refining during alignment made the dense
  cloud and DEM of already well-calibrated blocks worse. For a DJI drone,
  loading the calibration recorded in the photos (now the default) is the
  better fix; use `fit_intrinsics` when no good calibration is available.
- **Add Photos' "load XMP calibration" option did nothing.** The option was
  accepted but never applied, so a DJI Phantom 4 RTK block was seeded from the
  EXIF 35 mm-equivalent focal length with zero lens distortion. Because the
  alignment keeps the intrinsics fixed, the block bent by tens of metres (a
  georeference RMS of 36.6 m on a real 214-photo block); setting the factory
  calibration by hand brought it to 1.55 m. The option now reads the DJI
  factory calibration from the photo's XMP (`DewarpData`: focal length,
  principal point and Brown-Conrady distortion) and seeds each sensor's initial
  calibration from it, once per sensor. When the camera already undistorted the
  JPEG (`DewarpFlag=1`) only the focal length and principal point are used. The
  option is on by default (see Changed) and is exposed as a checkbox in
  Preferences; the EXIF focal length still seeds a sensor when it is off or the
  photo carries no calibration.
- **Straight colour steps along block boundaries in a large orthomosaic.** A
  block decided the seam in its overlap margin and then discarded that decision,
  so the next block re-optimised the overlap and could switch camera exactly on
  the shared border, where the interior copy cut it. A block now records the
  seam it chose in the margin band the next block reads, and that block keeps
  it, so a camera switch is never cut at a block edge. The final labels and
  colours of every block's own region are otherwise unchanged, and a run with
  seamline refinement off is byte-identical.
- **Dark blurry smudges in the orthomosaic.** The multiband (mosaic) blend's
  per-camera masks partition only the cells a camera actually covers, so near the
  edge of a camera's footprint, a hole or the block border the masks summed to
  less than one, and the pyramid collapse scaled the low frequencies down by that
  deficit. The result was a soft darkening up to the pyramid's own reach (about
  3 m at 2.33 cm), which read as a dark blob with blurred texture inside. Each
  pyramid level is now normalised by a coverage pyramid, so a partly covered
  neighbourhood is reconstructed from the covered fraction instead of being
  darkened; a fully covered interior is unchanged. The pre-pyramid extension of a
  camera's colour into its invalid cells also copies the nearest valid colour
  instead of averaging neighbours, so it no longer synthesises a low-frequency
  value of its own.
- **Stretched, streaked edges beyond the reconstructed surface.** A cell is no
  longer coloured from a view whose ground footprint is stretched beyond a
  stated factor. The stretch is measured against the local DEM surface NORMAL
  (the incidence), not the view against vertical: a near-nadir camera over a
  steep or wrong surface still hits it at a grazing incidence, and that is the
  "stretched roof with moire" artefact at the edge of a block. A view whose
  footprint is stretched by more than 4x (incidence cosine below 0.25, about
  75.5 degrees) is not used for that cell, and the cell is left nodata when no
  better view exists. The DEM records a per-cell support mask (measured or
  interpolated inside the measured area vs extrapolated beyond it) for
  reporting, but the ortho does not clip to it: it rectifies onto every valid
  DEM cell, and the incidence test above rejects a stretched view. A hole the
  measured surface surrounds (a roof, water, a shadow) is interpolated inside
  the measured area and is rectified onto normally.
  The orthomosaic's hole fill still completes every interior hole the survey
  enclosed (`fill_holes=true` means the whole interior, not a size-gated
  subset).
- **The orthomosaic was clipped to the measured area of the DEM.** The rc.4
  ortho refused to rectify onto DEM cells the support mask marked unsupported
  (filled cells outside the convex hull of measured cells), which on a coastal
  block cut the mosaic to a polygon around the measured land: the aerial-nadir
  bench's covered fraction fell from 0.947 to 0.814 and holes inside the hull
  rose from 15 to 48. The removed sea was rendered correctly before (flat
  water, a flat filled DEM, no stretching). The ortho again covers the DEM's
  whole valid area and relies on the incidence-vs-surface-normal test to reject
  stretched views; the DEM still records its support mask for reporting.
- **`DetectMarkers` left the target kind off markers it attached to.** A
  detection that landed on an existing marker (an imported GCP, or one created
  by label) recorded no `target_type`, so `RefineMarkers` treated the marker as
  untyped and never took the plain-disc refinement path; on a real 430-image
  block 906 of 928 projections were kept unrefined. The add-projection command
  now copies each meta key the existing marker does not already have, so the
  kind is recorded without overwriting a user-set or earlier-run value, and
  undo restores the previous meta.
- **Marker and camera references in a projected CRS (MGA, UTM, a national grid)
  were read as degrees or refused.** `OptimizeCameras`, `UpdateTransform`,
  `AlignFromReference` and the alignment georeference now convert a projected
  reference slot to WGS 84 lon/lat/ellipsoidal height before the adjustment and
  the similarity fit, instead of interpreting eastings and northings as
  longitude and latitude or refusing the slot with "not geographic". A survey
  in GDA2020 / MGA zone 54 (EPSG:7854) now georeferences and adjusts correctly;
  a geographic slot is unchanged.
- **`UpdateTransform` ignored the GNSS antenna mount.** It paired each camera
  centre with its antenna reference, so with a lever arm set the datum fit and
  the bundle adjustment disagreed. It now applies the same mount correction as
  the bundle adjustment, and the alignment georeference uses the effective
  master sensor's mount.
- **`RefineMarkers` deleted real marker projections.** A projection it could
  not refine confidently was removed, and an unconfirmed candidate could move an
  accurate click by several pixels. It now keeps the measured pixel when no
  refiner converges, moves a marker only when two views agree, and handles
  printed checker targets.
- **RTK accuracy in the `www.dji.com` XMP namespace was read as empty**, so
  photos using that spelling lost their per-photo accuracy and fix status. Both
  namespace spellings are read now.
- **Adaptive camera-model fitting gave different results from run to run.** Its
  model-selection solves now run single-threaded, so repeated runs are
  identical.
- **A pre-release build reported a plain version number.** The app now reports
  its full release tag (for example `0.3.0-rc.2`), so the update check offers
  the final release to a pre-release user.
- **A wrong-target cluster could be committed as EuroSDR observations.** The
  EuroSDR measurement now excludes a station whose maximum detection shift or
  consensus-vs-survey distance exceeds a bound derived in-run from the block's
  own distribution (median + k·MAD), so a station that detected a different
  physical object in some views (the S2 regression: 52 px shift, 3.3 m check
  error) is dropped instead of poisoning the check-point RMS; a GCP that fails
  either gate fails the run loudly.

### Upgrading

- 0.3.0 is the first release with the in-app update check. Install it by hand
  once from the Releases page; later versions can then be found and installed
  from Help > Check for Updates. A 0.3.0 pre-release (rc.1 and earlier) does not
  have the update check.

## [0.2.0] - 2026-10-28

### Added

- **Depth maps can search with a census cost.** `BuildDepthMaps` gains
  `cost_type` (`"zncc"`, the original intensity cost, or `"census"`) and
  `max_cost`. The census cost replaces each pixel's intensity with the 16-bit
  wide census transform of Zabih & Woodfill (1994) using the four-arm
  descriptor of Mei et al. (2011) -- the sign of the intensity difference to
  four arms of four samples (left, right, top, bottom; 16 comparisons fill the
  word) -- read as a sample in [0, 1] (mask / 65535) and then correlated by the
  existing ZNCC. Reuse of the ZNCC core keeps its bilinear sub-pixel sampling
  and its variance floor while the descriptor makes the cost invariant to any
  monotone intensity change
  -- exposure, white balance, gamma -- which is where depth-map holes on real
  photo sets come from. The texture gate that skips flat windows is measured on
  the intensity window for both costs, so a low-contrast window is skipped by the
  same rule either way. Each view is transformed once per pyramid level and
  cached, so the search pays the transform once, not per candidate. The census
  cost is (1 - ZNCC) / 2 on its own [0, 1] interval; a `-1` `max_cost` resolves to
  the cost type's own default (0.5 for `zncc` on [0, 2], 0.6 for `census` on
  [0, 1], which runs slightly higher on a correct match because its descriptor is
  coarser). The depth-map fingerprint records both the choice and the effective
  threshold, so switching cost or `max_cost` rebuilds the maps instead of reusing
  them. The GPU PatchMatch kernels implement the `zncc` cost only and decline a
  census run to the CPU with a log line (the per-view descriptor buffer does not
  fit the kernels' binding budget); the CPU census cost is used either way.
- **Build Depth Maps searches coarse to fine.** The PatchMatch search now runs
  first on a reduced copy of each camera's block and starts every finer level
  from the level beneath, instead of spending the whole budget at the working
  resolution. The transfer needs no rescaling: halving a calibration also halves
  the focal length and re-expresses the principal point about the halved image
  centre, so a coarse pixel's bearing is the bearing of the fine coordinate
  between the two pixels it covers, and depth along a bearing and a
  camera-frame normal are the same numbers at both levels. Depths and normals
  are therefore carried bilinearly (a coarse hole is excluded from the
  interpolation rather than averaged in as a hole), the random search at a
  finer level starts from the measured local depth variation instead of the
  full configured range, and the iteration budget is split so the finest level
  takes 40 % and the coarse levels — which hold a quarter of the pixels each —
  take the rest. Two new `BuildDepthMaps` parameters control it:
  `pyramid_levels` (0 = automatic, 1 = a single level at the working
  resolution, N = exactly N) and `pyramid_min_size` (the shortest side an
  automatic pyramid stops shrinking at, 256 px by default). The depth-map
  fingerprint records the level count the run actually used, so a map built
  before this change is still reused by a single-level run and rebuilt by a
  pyramid run. The CPU and the GPU path both implement it from the same plan.
- **Build Orthomosaic processes the output in blocks, so a full-resolution ortho
  fits in memory.** A run whose whole-grid estimate fits the machine's budget
  still builds as one piece, byte for byte as before; a larger one is split into
  square blocks with a margin, each block rectifying only the cameras whose
  footprint reaches it and writing only its interior into the assembled output.
  Seams stay continuous across block borders: the margin an earlier block decided
  is pinned as a hard constraint, in raster order, out to the blend pyramid's
  reach (cells nearer the border stay free so the optimiser keeps its full
  window context instead of inheriting a window-edge artefact). Mosaic blending
  applies the whole grid's pyramid depth to every block, edge-padding a window
  too narrow to carry that depth, so an edge block does not blend with a
  shallower operator than its neighbours. Photographs are decoded through a
  byte-bounded LRU cache sized from what the block plan leaves over, with the
  next block's frames kept at the head of the LRU, and the decode count is
  logged at Info. Progress is reported per block and Cancel is honoured between
  blocks.
- **The orthomosaic block plan takes the largest block the machine can carry.**
  It walks 4096 → 512 cells and takes the first side whose peak (one window's
  stages plus the assembled output raster, the assembled-grid `fill_holes` and
  the photo cache) fits `platform::memory_budget_bytes`, which already reserves
  headroom (60% of physical RAM). A machine with the RAM does fewer, bigger
  blocks instead of being held to a fixed absolute target. The reported
  36-photo, 4592x3056, 1.9 cm case over a 100 m site (28 M cells, ~8 GB before)
  plans at 2048-cell blocks (3x3, ~4.5 GB peak) on an 8 GB machine, 1024-cell
  blocks (~2.5 GB) on a 2 GB budget, 4096-cell (2x2, ~12 GB) on 32 GB, and as
  one piece once the whole grid's ~14 GB estimate fits. The resolution is only
  coarsened when even a 512-cell block cannot fit. `block_size` overrides the
  block side (0 = automatic).
- **Build Depth Maps keeps the cameras it finished when cancelled.** A cancel
  (including one during filtering) stores the finished maps before it stops,
  and `reuse_depth` (now on by default) skips their search on the next run and
  filters them. A cancel commits only depth maps: point clouds, models, DEMs,
  orthomosaics and earlier depth-map sets are left untouched. Repeated cancels
  merge into one set marked "partial" instead of piling up a set per cancel, and
  the run that finally completes replaces it in place.
- **Depth-map reuse is keyed on the whole neighbourhood.** Each map records a
  fingerprint of the reference camera's pose and calibration, the downscale,
  `max_neighbors`, the neighbour cameras' ids, poses and calibrations, the depth
  range, the reference image file and the PatchMatch settings, so moving one
  camera rebuilds every map that had it as a neighbour, not only its own map,
  and changing `max_neighbors` rebuilds every map. A map also records the filter
  mode it has been through, so changing `filter_mode` filters rather than
  returns the weaker old result.
- **Build Depth Maps reports progress inside one camera.** The search reports
  after every refinement sweep on both the CPU and the GPU path, so the
  progress bar moves during a long image and Cancel is honoured within one
  sweep instead of after the current camera. Each finished camera logs its
  index, resolution, device (GPU/CPU) and wall-clock time.
- **The orthomosaic's default cell is the ground sample distance the photographs actually resolve.** `BuildOrthomosaic` measures each camera's footprint on the DEM (median of slant range / (focal × cos incidence) over the enabled cameras) and uses that for the output grid instead of a fixed fraction of the DEM cell, so an oblique flight correctly comes out at about twice the nadir footprint. The measurement assumes level ground at the DEM median height: the incidence term is the vertical, not the local surface normal, so it does not follow a slope. A Geographic (EPSG:4326) grid gets the result converted to degrees at the surface's latitude.
- **`BuildDem`'s automatic cell applies the same incidence correction**, so an oblique flight's DEM is no longer over-sampled by 1/cos(incidence).
- Orthomosaic memory is bounded before allocation: per-camera tiles are cropped to their footprints, photographs are decoded one at a time, and a run whose estimated peak exceeds 60 % of physical RAM (`ALPHASHAPE_MEMORY_BUDGET_MB` overrides for tests) is refused with a message naming a coarser resolution.
- **On a low-memory machine the orthomosaic's default resolution is coarsened automatically.** With `resolution` left at 0, a run whose estimate does not fit the memory budget is built at the finest cell that does fit (three significant figures), and a Warning reports the measured ground sample distance, the estimate, the budget and the chosen cell. An explicitly set `resolution` is never changed: it is still refused with an actionable message.

### Changed

- **Project format version 3.** The depth-map sidecar moved from ADM1 to ADM2,
  so the project version is bumped: an older 0.1.0 build refuses such a project
  with its clear "newer than this build supports" message instead of failing
  deep inside the sidecar decoder with "depth map file: bad header". Version 2
  projects still open: their ADM1 maps read with fingerprint 0 ("unknown", so
  never reused) and the "mild" filter a pre-ADM2 project could only have run.
- **BuildPointCloud and unfiltered depth maps.** A map with no confidence (one
  a cancelled Build Depth Maps checkpointed) now logs a warning and is fused
  rather than silently dropped when `min_confidence > 0`: the absence of a
  measurement is not a failing measurement.
- The occlusion ray march steps at half a **DEM** cell rather than half the larger of the ortho and DEM cells. Its stop is now metric and exact — the ray ends when it rises above the tallest DEM sample — instead of a fixed 4096-sample cap, which could drop a genuine occluder on a long slope viewed at a grazing angle. Asking for an ortho 4× finer than the DEM no longer multiplies the march cost per unit area. Occluders thinner than about one DEM cell can still be missed.
- The orthomosaic memory estimate is now per stage (rectify, seams — including the alpha-expansion push-relabel graph — blend and finalize), reporting the largest stage rather than a sum of unrelated ones, and the guard runs **before** any grid-sized allocation, including the plane→local node map that used to be built first.
- `BuildDem`'s robust extent clipping now applies from 200 samples instead of 1000, so a small block is protected too, and it logs an Info line naming the axis, the pre-clip and clipped extents in metres, and how many far samples were ignored.
- `BuildDem` and `BuildOrthomosaic` no longer clamp an automatic resolution to a quarter of the DEM cell. The measured GSD stands, with only an eighth-of-a-cell sanity floor.

### Security

- **Windows: no DLL planting on the Vulkan loader.** A bare `vulkan-1.dll` is now loaded with `LOAD_LIBRARY_SEARCH_SYSTEM32`, so it only ever comes from `System32`. Plain `LoadLibraryW` searched the application directory and the current working directory first, so a planted copy beside the executable (or in whatever directory the app was started from) would have been loaded instead of the driver's loader. `ALPHASHAPE_VULKAN_LIBRARY` obeys the same rule: name an alternative loader by absolute path.

### Fixed

- **Build Orthomosaic no longer overflows its grid dimensions.** A resolution fine enough to need more than 2^31−1 output cells (or a non-finite one) is refused in double precision with the resolution, the extent, the cell count and "choose a coarser resolution", instead of casting an unbounded double to `int` and then sizing buffers from a negative length.
- **Build Orthomosaic reports an exhausted allocation honestly.** A `std::length_error` (a buffer whose size exceeds the maximum the process can represent) is treated the same as `std::bad_alloc` and converted to the actionable memory message, instead of escaping as an internal error.
- **Build Model no longer freezes a 16 GB M1.** Long GPU iteration loops (TV-L1 fusion, screened Poisson, PatchMatch) are now split into submissions sized to about 50–100 ms, and a fence timeout or device loss falls back to the CPU for the rest of the session instead of leaving the display starved.
- **The GPU PatchMatch shaders no longer rely on undefined behaviour.** Two
  latent defects in the Vulkan kernels were fixed. A never-taken branch in
  `keep_bindings_alive()` indexed `views[]`, `view_ints[]` and `offsets[]` by the
  lane's pixel, but those buffers hold 24×, 4× and 2× the neighbour/window counts
  — out of range for almost every image, and an out-of-range storage-buffer
  access is undefined behaviour in Vulkan even in a branch the optimiser may
  speculate over. It now reads element 0 of each. Search state was also threaded
  through aggregate `inout` parameters, which glslang lowers to a Function-storage
  pointer with a copy-back that inlining is least likely to preserve: the RNG is
  now a stateless keyed stream (draw *n* = `splitmix64^(n+1)` of a key of seed,
  pixel, iteration and stream, with a literal draw index at every call site), and
  `Best` is passed and returned by value. `neighbour_cost()` also gained the
  CPU's quorum early exit, so a neighbour that cannot reach 75% of the window
  stops after a few samples instead of walking all 49.
  **Speed is unchanged: both search kernels stay unoptimised.** `pm_init` and
  `pm_refine` are still built without the SPIR-V optimiser, which is what they
  were before, because an optimised module of either changes results on NVIDIA
  hardware: on a Tesla T4 the optimised `pm_init` agrees with the CPU on 100.00%
  of depths but 0.92% of normals, and optimised `pm_refine` on 93.4% of the dense
  fixture, where the unoptimised modules are at 100%. The fix that would restore
  that agreement — marking the whole chain from a candidate plane to the
  projected pixel coordinate `precise`, because `sample_image()` floors that
  coordinate and a fused multiply-add moves the sample a texel — makes `glslc`
  need more memory than a CI runner has: it is OOM-killed at `-O`, at `-Os`, and
  at `-O0`, so this toolchain cannot compile it at all. Two tests now hold the
  line for a future attempt: `PatchMatchGpu.RefineSweepsMatchCpu` gates the
  search kernel itself (≥99% against the CPU on hardware, which fails the 93.4%
  regression; the existing `iterations = 0` test never reaches it), and
  `TvFusionGpu.BuildModelMeetsCpuBounds` asserts the fused TV-L1 mesh's
  boundary-edge count is *equal* to the CPU's again — a discontinuous function of
  that agreement — instead of tolerating a difference. See `LIMITATIONS.md` for
  the measurements and what has been ruled out.

### Limitations

- The orthomosaic is now rectified and blended in memory-bounded blocks, but the assembled output raster is still held in one piece, so a very large site on a low-memory machine can still be limited by it: when even a 512-cell block cannot fit, the automatic cell is coarsened (with a Warning) or an explicit cell is refused. See `engine/LIMITATIONS.md`.

## [0.1.0] - 2026-10-26

The first release. Photos in, 3-D models and maps out, from a desktop app, the command
line or Python.

### Added

**Desktop application (Qt 6)**

- One window with a 3-D view, a workspace tree, a properties pane, a photo list and a
  log. Light and dark themes, saveable dock layout.
- Start screen with New project, Open..., Add photos..., a recent-project list, and
  drag-and-drop of a project file, photos or a folder of photos.
- Workflow menu in pipeline order (Add Photos, Match Photos, Align Cameras, Optimize
  Cameras, Build Depth Maps, Build Point Cloud, Build Model, Build UV, Build Texture,
  Build DEM, Build Orthomosaic). Each entry opens a parameter dialog generated from the
  task's own schema and greys itself out with a reason when the project is missing what
  the task needs.
- Long-running tasks run on a worker thread with a progress bar, an estimated time and a
  Cancel button; the window stays responsive and the project is locked while a task runs.
- 3-D view of camera positions, sparse and dense point clouds, and the textured mesh,
  with orbit, pan, zoom, fit-to-scene, perspective/orthographic toggle and a ground grid.
- File > Export for the model (OBJ with its material and texture page, or PLY), the point
  cloud, the DEM and the orthomosaic (GeoTIFF).
- Undo and redo for project edits, and unsaved-changes protection on New, Open and Close.

**Pipeline**

- Structure from motion: difference-of-Gaussians keypoints with binary M-LDB
  descriptors, exhaustive, sequential, GPS-reference and generic preselection, match
  ratio test, RANSAC, incremental alignment and Ceres bundle adjustment.
- Dense stereo: PatchMatch multi-view matching, depth-map filtering, and voxel fusion
  into a dense point cloud with normals, colours and confidence.
- Meshing: TV-L1 volumetric fusion or screened Poisson, with quadric decimation.
- Texturing: chart-based UV unwrapping, single-page atlas packing, and a baked texture
  page. `blending_mode` is `mosaic` (the default: each face takes its single best view,
  with optional gain correction between views), `average` (weighted across the views that
  see the texel), or `disabled` (the same best view with gain correction off). `BuildUV`
  clears the model's texture pages and `BuildTexture` replaces page 0, so a texture is
  rebuilt rather than kept beside an older one.
- Rasters: DEM and orthomosaic on a north-up grid in a PROJ coordinate system, exported
  as GeoTIFF.
- Multi-chunk projects: duplicate, merge, append and align chunks. Models, point clouds,
  DEMs and orthomosaics are labelled assets, so building one again adds a new asset and
  keeps the previous one. Textures are the exception: there is one texture set per model,
  replaced in place by the runs above.
- GPU acceleration through Vulkan compute (PatchMatch and the Poisson solve) where a
  suitable device and driver are present, with an automatic CPU fallback.

**Front ends and formats**

- `alphashape-cli` for scripted runs: `--list-tasks`, `--list-params`, `--gpu-info`,
  `--proj-info`, `--new`, and `--project ... --task ... --set key=value`.
- A Python module (`import alphashape`) with the same tasks, parameters and error types,
  so a pipeline script ports between the two front ends unchanged.
- Projects are a `.psx` file plus a `.files/` folder with a versioned format; the reader
  refuses project files from a newer format version instead of guessing.
- A sample dataset of twelve synthetic aerial photographs with true camera poses, released
  under CC0, and a generator script that regenerates it.

**Packaging**

- macOS (Apple silicon) `.dmg`, Ubuntu 24.04 `.deb` and AppImage, and a Windows
  x86-64 `.exe` installer, with `SHA256SUMS` beside every release asset.
- The command line and the Python module ship inside the macOS app and the Windows
  installer; the AppImage runs the command line through `alphashape-*.AppImage cli`.

**Windows GPU acceleration**

- The Windows build now compiles the Vulkan GPU layer in, like the Linux and macOS
  builds. The Vulkan headers and the shader tools (`glslc`, `spirv-val`) come from
  vcpkg, and the configuration fails loudly rather than quietly dropping back to a
  CPU-only build.
- Nothing links a Vulkan loader on any platform: the backend opens
  `vulkan-1.dll` / `libvulkan.so.1` / `libvulkan.1.dylib` at run time. On a Windows
  machine without a Vulkan driver (a VM, a server, a driver that predates Vulkan)
  the application starts normally, reports why GPU acceleration is unavailable,
  and runs every task on the CPU. The installer deliberately does not bundle a
  loader; a private `vulkan-1.dll` would shadow the driver's own loader and could
  not see the driver's ICDs.
- The Windows test lanes run the GPU suites against Mesa's lavapipe software
  driver, the same arrangement Linux uses with llvmpipe. Correctness assertions
  run; the timing and speed-up assertions skip themselves on a software device,
  and the TV-L1 fusion port keeps declining software devices (its fp16 kernel
  cannot be compiled by the gallium LLVM backend).

### Known limitations

See [`engine/LIMITATIONS.md`](engine/LIMITATIONS.md). The short version for this release:
the installers are unsigned, the macOS build is Apple silicon only, Windows GPU
acceleration needs a Vulkan-capable graphics driver (the app falls back to the CPU
without one), and there is no georeferencing, marker editing or tiled-model output yet.

### Fixed

- The default orthomosaic resolution now follows the true ground sample distance instead of
  falling back to a 0.25 m cell. On a 36-photo oblique building flight (Sony NEX-5,
  16 mm, true GSD 1.9 cm) the automatic ortho was ~25 cm per pixel, 13x coarser than the
  imagery, because the measured footprint was dropped whenever the DEM's own cell was
  coarse (a decimated mesh's median edge, or a sparse point cloud's spacing) and the
  hard-coded 0.25 m literal took over. The rule now measures each camera's footprint on
  the surface at its image centre (slant range / focal / cos incidence), so an oblique
  flight is no longer under-estimated by up to 2x, and the cell falls back to the DEM's
  own cell rather than a metric literal.
- Automatic DEM and ortho cells are expressed in the output CRS's units. On an EPSG:4326
  (geographic) grid the depth-map ground sample distance and the TGV height scaling were
  applied as if the pixel size were metres, and the occlusion march mixed degree steps with
  metre heights; all three now convert through the frame's metres-per-degree at the model's
  latitude. An orthomosaic built in degrees also used to step the occlusion test by ~1e-6
  per iteration.
- BuildOrthomosaic's memory is now proportional to the imagery, not to cameras x grid. The
  ortho default following the ground sample distance made a 2 cm ortho of a 36-photo block
  28 million cells instead of ~0.2 million, and at that size the old layout needed ~12 GB:
  every camera's rectified tile was allocated on the whole output grid (8 bytes per cell)
  and all of them stayed resident through seamline optimisation and blending. Each tile is
  now cropped to that camera's own footprint box, photographs are decoded one at a time
  instead of all up front, the projection node map stores float offsets, and the hole-fill
  accumulator runs in bounded row bands. The result is byte-identical to before.
- BuildOrthomosaic refuses a run it cannot fit instead of dying with "bad allocation": it
  estimates the peak before allocating anything and raises a ValueError naming the memory
  needed, the machine's RAM and a coarser resolution to try. The budget is 60% of physical
  memory (override with `ALPHASHAPE_MEMORY_BUDGET_MB`); an allocation that still fails is
  reported the same way.
- The DEM's extent is robust against far samples. It used the raw min/max over every
  depth-map point, so a handful of far mismatches could turn a 100 m block into a
  kilometres-wide grid -- the actual cause of the "bad allocation" an 8 GB laptop hit at the
  old 0.25 m ortho default, before any ortho existed. An axis whose extent exceeds twice the
  0.5th-99.5th percentile core is now clipped to that core plus 3%; an ordinary,
  outlier-free sample set keeps exactly the grid it always had.

[0.10.1]: https://github.com/aniketpratapsingh/alphashape/releases/tag/v0.10.1
[0.10.0]: https://github.com/aniketpratapsingh/alphashape/releases/tag/v0.10.0
[0.9.0]: https://github.com/aniketpratapsingh/alphashape/releases/tag/v0.9.0
[0.8.0]: https://github.com/aniketpratapsingh/alphashape/releases/tag/v0.8.0
[0.7.0]: https://github.com/aniketpratapsingh/alphashape/releases/tag/v0.7.0
[0.6.0]: https://github.com/aniketpratapsingh/alphashape/releases/tag/v0.6.0
[0.5.0]: https://github.com/aniketpratapsingh/alphashape/releases/tag/v0.5.0
[0.4.0]: https://github.com/aniketpratapsingh/alphashape/releases/tag/v0.4.0
[0.3.0]: https://github.com/aniketpratapsingh/alphashape/releases/tag/v0.3.0
[0.2.0]: https://github.com/aniketpratapsingh/alphashape/releases/tag/v0.2.0
[0.1.0]: https://github.com/aniketpratapsingh/alphashape/releases/tag/v0.1.0
