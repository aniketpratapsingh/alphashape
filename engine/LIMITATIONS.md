# Known limitations

Running list, one section per milestone. Each entry says what is missing or
approximate and, where known, what would fix it. Update it at the close of every
milestone (and whenever a review turns up a new limitation).

## v0.1.0 — what the first release does not do

What a user of the 0.1.0 downloads should know before trusting a result. The
sections below give the engineering detail behind each item.

**Installers**

- **The installers are unsigned.** The macOS app is ad-hoc signed and not
  notarized, so the first launch needs approval. macOS 15 removed the
  right-click **Open** shortcut, so use **System Settings → Privacy & Security
  → Open Anyway**, or clear the flag with
  `xattr -dr com.apple.quarantine`. The Windows installer has no
  Authenticode signature, so SmartScreen shows "Windows protected your PC"
  until **More info → Run anyway**. Every release publishes `SHA256SUMS`
  next to the binaries; verify it rather than trusting the warning.
- **The downloads are large.** The Windows installer is budgeted at up to
  350 MB and the AppImage at up to 400 MB (each build fails its packaging job
  if it exceeds that). The macOS DMG is about 56 MB and budgeted at up to
  72 MB; it ships a subset of the PROJ grids (EGM2008 is not included).
- **The Windows installer defaults to a per-user install.** By default it
  installs into `%LOCALAPPDATA%\Programs\alphashape` without administrator
  rights, and does not touch `PATH`: `bin` is added only if the optional
  **Add to PATH** entry is selected on the components page. A per-machine
  install into `%ProgramFiles%\alphashape` is offered when the process is
  elevated.
- **macOS is Apple silicon only.** There is no Intel build, and the
  minimum macOS version is whatever the packaging script stamps for the
  current runner. Linux is x86-64 only, built against Ubuntu 24.04's glibc;
  the Windows build is x86-64 only.
- **Windows GPU acceleration needs a Vulkan driver.** The Windows build compiles
  the Vulkan GPU layer in (`ALPHASHAPE_GPU=ON`, `ALPHASHAPE_GPU_HAS_VULKAN 1`,
  against vcpkg's `vulkan-headers`), and it finds the loader at run time:
  nothing links `vulkan-1.dll`. Windows itself ships no Vulkan runtime — it
  arrives with the graphics driver — so on a machine without one (a VM, a
  server, a bare CI runner) the app starts normally, `gpu::available()` is
  false, `--gpu-info` explains why, and every task runs on the CPU. The
  installer deliberately does not bundle a loader: a private `vulkan-1.dll`
  could not see the driver's ICDs. `vulkan-1.dll` is loaded by bare name with
  `LOAD_LIBRARY_SEARCH_SYSTEM32`, so `System32` is the only place it is looked
  for — a copy beside the executable is never picked up (that would be a DLL
  planting hole). To use a loader from elsewhere, set
  `ALPHASHAPE_VULKAN_LIBRARY` to its **absolute path**; a bare name in that
  variable is resolved against `System32` like the default. Install or update
  the AMD/NVIDIA/Intel driver to enable GPU acceleration.
- **Long GPU steps on a first-generation M1 (16 GB).** Build Model used to be
  able to stall the display and force a restart on such a machine, because a
  single long submission to the shared GPU starved WindowServer. The mesh and
  stereo GPU loops now split their work into submissions of roughly 50-100 ms,
  and a fence timeout or lost device falls back to the CPU for the rest of the
  session, so the display is no longer starved. `ALPHASHAPE_GPU=0` still forces
  the CPU if a specific machine proves unstable.
- **The Python module is per interpreter.** A `.so`/`.pyd` is loadable only
  by the CPython minor version it was built against: 3.12 for the `.deb`
  (Ubuntu 24.04's system `python3`), for the Windows installer (a pinned
  python.org 3.12) and for the macOS build (CI pins `actions/setup-python`
  3.12 in the build and the test jobs alike). The Python ctest entries resolve
  their interpreter when they run rather than using the absolute path CMake
  configured with, because CI builds and tests on different runner images. On
  Windows the module needs the DLLs in its own directory; the installer ships
  them together, and copying just the `.pyd` elsewhere fails at import with a
  DLL error.
- **The Python module is not on a default path except on the `.deb`.** On
  macOS run it with
  `PYTHONPATH=/Applications/alphashape.app/Contents/Resources/python`; on
  Windows set `PYTHONPATH=%LOCALAPPDATA%\Programs\alphashape\python`
  (`%ProgramFiles%\alphashape\python` for a per-machine install). The `.deb`
  installs into the system `python3` directory; the AppImage carries no Python
  module at all.

**Desktop application**

- **One chunk at a time in the view.** The project format and the tasks
  support several chunks, and the workspace tree lists them, but selection,
  editing and the 3-D view all operate on the active chunk. There is no
  multi-chunk viewport or chunk comparison yet.
- **No picking, no level of detail.** The viewer draws the whole scene at
  one level of detail; you cannot click a point or a face to select or
  measure it, and a very large cloud is stride-sampled so the upload stays
  bounded. A point-cloud or model selection in the tree is a tree
  selection, not a 3-D one.
- **Photo thumbnails are not persisted.** They are decoded on a worker
  thread and cached per run, so reopening a large project re-decodes them.
- **The project has no autosave or crash recovery.** Save before a long
  Build step; a crash loses the work since the last save.
- **The viewer needs a graphics backend.** On a platform whose Qt plugin
  offers no RHI (Qt's `offscreen` and `minimal` plugins, which is also what
  `--offscreen-smoke` uses) the 3-D page shows a message instead of a
  scene. The panes, the workflow and the exports still work.

**Georeferencing and measurement**

- **There is no GUI for georeferencing yet.** A chunk that already carries
  coordinates (from EXIF GPS, or a coordinate system set through the API)
  georeferences itself, and the DEM and orthomosaic come out in that
  projected CRS. There is no CRS selector, no marker placement or editing,
  no scale bars and no GCP import in the window. Markers exist in the data
  model, the commands and the Python API (`chunk.markers`,
  `set_marker_position`). Scale bars exist in the data model and the
  commands, but have no Python binding yet. No interface for either is in
  this release.
- **AprilTag 16h5 is an inherently weak family.** The published 16h5 codes
  are only 16 bits with a minimum distance of 5, so even with zero error
  correction a random 16-bit word is a rotation of a code about 1.8 times in
  1000. The decoder's default stays at 0 (the least permissive setting), but
  cluttered scenes can still yield false positives; prefer 36h10, 36h11 or a
  Standard family where the printed size allows. The other families default
  to the largest correction radius whose random-word acceptance is below
  1e-4 per candidate (36h10 and 36h11: 2; Standard41h12: 3;
  Standard52h13: 4; 25h9 and Circle21h7: 0).
- **Depth maps are slow at fine settings.** The search is coarse-to-fine (see
  below), which moves most of the sweeps to reduced resolutions, but the
  reference-resolution level still runs over every pixel and the default
  (`downscale` 4) is the practical setting: `downscale` 2 has four times the
  pixels. A cancelled run keeps the cameras it finished (see below) but cannot
  speed up the ones it did not, and the cross-view filter has no coarse-to-fine
  pass either.
- **The coarse-to-fine search is a speed trade, not an accuracy claim.** The
  pyramid's levels inherit a plane from the level beneath and refine it, so a
  scene whose correct depth is outside what the coarse level could represent
  (very thin structure, a surface seen only at the finest level) is found only
  if the fine level's own random draws reach it. The tests bound the difference
  against a flat single-level run rather than proving equality, and
  `pyramid_levels = 1` restores the flat search exactly.
- **Accuracy is unproven on real surveys.** Every end-to-end check runs on
  synthetic scenes with known geometry. The dense stage has not been
  measured against a real camera with real lens distortion, real GPS error
  or real texture, so treat a first real project as an experiment.

**Products and exports**

- **No tiled model, no panorama, no video.** The exports in this release
  are the model (OBJ/PLY), the point cloud (PLY), the DEM and the
  orthomosaic (GeoTIFF).
- **One texture page per model.** The atlas packer writes a single square
  page (up to 16384 px); `page_count > 1` is rejected. The viewer previews
  at most 4096 px on a side while the saved page keeps its full size.
- **Alternative UV mappings are single-page and geometric.** `orthophoto`,
  `spherical` and `camera` write one page and reject `page_count > 1`
  (`adaptive_orthophoto` and `generic` support it). The camera mode does not
  test occlusion: it uses a front-facing check only, and BuildTexture's own
  visibility pass decides what is actually sampled.
- **Ghosting filter is accepted and ignored.** `ghosting_filter` is in the
  schema for script compatibility, logs a warning, and changes nothing.
- **Multispectral texture pages are opt-in and band-major.** `BuildTexture`
  with `texture_type="multispectral"` bakes one page group per band named in
  `texture_bands` (up to 8), reusing the base band's UV layout and view
  selection. Page ids are `band * page_count + page`, and `ExportTexture` names
  the files `<stem>_b<band>_<page>.<ext>`. Each band's photograph is decoded as
  one stored sample of a chunky TIFF, so a non-TIFF source is refused. The
  bands are streamed one group at a time under the memory budget; the finished
  pages are the only thing that accumulates. An ordinary diffuse bake is
  unchanged and byte-identical.
- **The DEM and orthomosaic are single products per build.** Building again
  adds a new labelled asset, but there is no comparison, differencing or
  contour export.

**Formats and interoperability**

- **The project format is not final.** `.psx` plus `.files/` is versioned
  and the reader refuses versions it does not know rather than guessing,
  but the layout may still change between 0.1.x releases. Export anything
  you would be sorry to lose.
- **A cancelled Build Depth Maps leaves an unfiltered set.** The cameras
  finished before the cancel are stored as a new depth-map set so the work is
  not lost (the run logs how many). Those maps are valid per camera but have
  not been through the cross-view filter, so their confidence is empty and
  they are only meant to be continued: re-run Build Depth Maps, which reuses
  their search and filters them. Do not fuse them into a point cloud first.
- **Depth maps are invalidated by a re-alignment, but the old set remains.**
  Each map records a fingerprint of the camera pose, sensor calibration and
  downscale it was built from, and Build Depth Maps reuses a map only when that
  fingerprint still matches. Re-running Align Cameras (or editing a
  calibration) therefore rebuilds the maps instead of consuming stale ones.
  The superseded set is still listed in the chunk, so the project holds both
  until it is removed explicitly.
- **A cancelled run is not a crash-safe checkpoint.** Progress is kept on
  cancellation, not on a crash or power loss: nothing is written to the project
  file until the user saves. Saving after a cancelled run keeps the maps.
- **Colour runs at 8 bits per channel end to end.** A 16-bit TIFF input is read and
  reduced to 8 bits, and GeoTIFF export writes 32-bit float elevations and 8-bit RGBA
  colour. There is no 16-bit colour pipeline and no 8-bit DEM export.
- **Multiband orthomosaic is opt-in and integer-only.** `BuildOrthomosaic` with
  `multiband` set keeps the 16-bit bands of a multiband TIFF source through the
  build and `ExportRaster` (`bands=all`, `split_bands`), but only for 8- and
  16-bit integer sources: a float-band source is refused for now. The band
  planes are decoded at full resolution (the scaled decode and the disk spill
  apply only to the 8-bit display image), so a large multiband flight holds one
  full-resolution band set per camera in the band cache. Planar-separate
  multiband TIFFs are rejected by the reader. Colour correction and the ghosting
  filter apply only to the display mosaic, not to the bands.

## M6 — Dense stereo

- Every scene run end to end has no lens distortion, so speed on a real distorted
  lens is unmeasured.
- Python returns depth maps as nested lists; slow for large images.
- Re-aligning cameras does not invalidate existing depth maps.
- *(Fixed in M9.)* The multi-view cost counted neighbours that could not see a pixel as failed matches, which erased most pixels on low-overlap (nadir grid) blocks. Per-camera coverage on the aerial block rose from 26–54% to 74–95%.
- Ground seen by only one camera gets no depth: there is no single-view or shape-from-shading fallback.
- **Census matching cost is built** (WP-17.13, opt-in with
  `cost_type="census"`): a 16-bit wide census descriptor (Zabih & Woodfill 1994;
  the four-arm form of Mei et al. 2011, four arms of `window_radius`
  comparisons, radius capped at 4 by the 16-bit word) read as values in [0, 1]
  and correlated by the existing ZNCC, giving (1 - ZNCC) / 2 on [0, 1], cached
  per view per pyramid level. It is invariant to monotone intensity changes. Its
  limits: the GPU PatchMatch kernels implement the intensity cost only, so a
  census run always executes on the CPU (declined before dispatch and logged
  once, not counted as a device failure); the descriptor has no notion of
  contrast, so it cannot separate two flat windows (the texture mask, which is
  measured on the intensity window for both costs, and the best-of-k vote are
  what keep that out of the map); and its `max_cost` default of 0.6 is set from
  our own measurements (the descriptor's correct-match cost runs slightly above
  the intensity cost's), not transferred from a benchmark.
- **Coarse-to-fine (multi-resolution) PatchMatch is built** (WP-17.14): the
  search runs at up to `pyramid_levels` reduced resolutions and each finer
  level starts from the plane the level beneath found. It is on by default
  (`pyramid_levels = 0`, automatic to a 256 px shortest side); 1 restores the
  single-level search. See the coarse-to-fine items in the 0.1.0 release
  section for its limits.
- Full-pipeline accuracy on the 8-image arc is bounded by the short baseline
  and feature noise, not by stereo. Guided matching and local bundle
  adjustment (see "Alignment close-out" at the end) tightened the arc, but a
  short baseline stays the dominant error source.

## M7 — Meshing

- Point-cloud (Poisson) meshing needs the cloud filtered by confidence first; an
  unfiltered cloud produces floating blobs from weakly supported points.
- Depth maps can live on disk (`depth_storage`). The in-memory TV-L1 meshing reads a stored set back under a memory reservation and refuses with a clear error when it does not fit; `out_of_core` "auto" (the BuildModel default) takes the brick-streamed path instead when the in-memory volume plus the stored maps would exceed a quarter of the memory budget, and that path reads the maps one camera at a time. The cross-view filter reads neighbours pixel by pixel from the store but holds the reference map being filtered whole (the speckle pass labels connected regions); only `filter_mode` "disabled" runs strip by strip. A tiled search runs on the CPU (the GPU path searches whole maps) and covers frame cameras only; fisheye and spherical cameras are searched whole.
- The in-memory TV-L1 fusion volume is held in one piece; `out_of_core = "auto"`
  (the BuildModel default) switches to the brick-streamed path (the next bullet)
  when the in-memory estimate exceeds a quarter of the memory budget. The
  automatic `volume_resolution` picks about eight depth-map pixel footprints per
  voxel (at least 128 voxels on the longest side, at most 1024) and backs off to
  keep the grid near 1.5 GB; an explicit `volume_resolution` (up to 512) with
  `out_of_core` on goes finer. Automatic height-field cells are capped at 4
  million, which coarsens the cell on very large blocks.
- The out-of-core sweep holds a slab as wide as the whole lattice cross-section
  and one brick layer tall, so a large lattice needs thin bricks under a small
  budget: BuildModel picks a brick edge of 32, 16 or 8 voxels so that the slab
  fits a third of the volume's share of the budget (three quarters of it). At 512
  voxels a side that is 16 voxels under 1 GiB.
- The out-of-core TV-L1 path (BuildModel `out_of_core`) differs from the
  in-memory one in a few documented ways. It runs on the CPU only (no GPU
  solver). The sweeps solve only the bricks that received a depth sample, plus
  one ring of neighbours; a neighbour in an inactive brick is treated as the edge
  of the lattice (the dual field stops there), where the in-memory solver would
  keep smoothing across it, so the field differs slightly near the outer rim of
  the active region, away from the surface. The initial value of an unmeasured
  voxel is the value of its nearest measured voxel, found by a breadth-first
  search inside each brick that is repeated over the bricks until it settles
  (not one global search, so a tie between two equally near measurements may
  resolve differently); a voxel no measurement reaches starts at +1. With
  `interpolation` "extrapolated" a cube with a corner in an inactive brick is
  skipped, so no surface is extracted outside the active bricks. The extracted mesh is assembled in memory: a surface
  too large for that cannot be returned, so the face count is bounded by memory
  even though the volume is not. When the mesh is over 2 million faces, or its
  decimation would not fit half of the free memory budget, it is decimated brick
  by brick: each brick's faces are simplified as their own mesh with every vertex
  shared with another brick pinned, so the seams stay identical and the surface
  stays watertight, but pinned vertices cannot collapse, so the result can stay
  above a small face target (more so with small bricks), and small components
  are dropped after decimation instead of before it.
- Height-field surface type and TGV regularisation for meshing are not built.
- Poisson at 128 voxels takes ~7 s; a multigrid solver would speed it up.
- Python returns mesh arrays as plain lists.

## M8 — Texturing

- Not built: multi-band ("natural") blending, ghosting filter, de-lighting,
  multi-page atlases, orthophoto/spherical/camera mapping modes.
- `ghosting_filter` is accepted but does nothing (logs a warning).
- Tiled baking (`out_of_core`, default `auto`) splits diffuse pages into an
  on-disk page store, but natural blending, multispectral textures, geometry
  maps, texture transfer and `ImportTexture` still work in memory; the tiled
  path uses the CPU (the GPU bake needs the whole page); face-view selection
  still builds the whole per-face assignment in memory before writing the
  table; and consumers that read `Chunk::model_textures()` compose every
  disk-backed page into memory (see `../LIMITATIONS.md`).

## M9 — DEM and orthomosaic

- **Projections:** only three coordinate systems are supported: local, WGS84 geographic (EPSG:4326) and WGS84 UTM (EPSG:326xx/327xx). There is no general coordinate-system engine and no datum transformations; any other EPSG code is rejected. The UTM series is truncated at order n³ (sub-millimetre within a zone).
- UTM zone selection ignores the Norway/Svalbard exceptions; the auto zone is the standard 6° zone of the chunk origin.
- **GeoTIFF:** the writer supports the Cloud-Optimized layout, BigTIFF (forced or automatic above a classic-TIFF size), overview pyramids (tiled in memory or strip-wise when streaming) and none/deflate/LZW/PackBits/JPEG compression; the export options are opt-in and their defaults keep the historical bytes. JPEG needs an 8-bit grey or RGB raster in a tiled or 16-aligned strip layout and is not accepted by the strip-and-overview writer. Float rasters are single-band only; 8-bit rasters can be grey, RGB or RGBA. The coordinate system is carried in the GeoKeys: an authority-coded horizontal CRS as its EPSG code plus a name citation, and a custom CRS (or a code above 65535) as user-defined 32767 plus its full WKT2 in the citation. The reader also accepts citation WKT from `GTCitationGeoKey` and an `ESRI PE String = ` prefix. Limits: a vertical, geocentric or compound CRS has no GeoTIFF model type, so it is written as user-defined in the geographic key with its full WKT2 citation — a reader that trusts the geographic model type still sees only the horizontal part of a compound CRS, and the CRS engine does not expose the horizontal sub-CRS; the decomposed GeoTIFF projection keys (3075 and above: false easting/northing, scale, projection parameters) are not written or interpreted — only the single type code is. The switch to BigTIFF for files over 3.5 GB has not been tested at that size.
- **Persistence:** the DEM and orthomosaic are saved inside the project zip as GeoTIFF side files (`elevation/dem.tif` float32, `orthomosaic/ortho.tif` RGBA u8) with an `AOL1` seam-label sidecar (`orthomosaic/labels.bin`) and an `<elevation>` / `<orthomosaic>` element in doc.xml carrying the grid, EPSG, nodata and source/surface metadata. Older projects load unchanged (a missing element means an empty product). Both are written only when non-empty, so an earlier project keeps its exact bytes. Limitations:
  - Each GeoTIFF sidecar is encoded to a scratch file and streamed into the zip, and extracted back to a scratch file on load, so a full encoded copy exists on disk during save/load; the raster itself is not copied into memory. A store-backed DEM or orthomosaic streams tile by tile to and from that file, and one whose payload reaches the project stream threshold (256 MiB by default) loads into a store; an in-memory product is written from its in-memory raster.
  - Tiled (256 px) + deflate on save; the user's Export* options are not preserved in the project file.
  - Corrupt, missing or doc.xml/TIFF-mismatched side files are a hard `ProjectIOError`; there is no repair path.
  - Seam labels are stored as raw int32 per cell. On the aerial block that is 640 KB raw, larger than the ortho itself (327 KB) and left to the zip's deflate. A run-length or 16-bit encoding would shrink it.
- **Python access:** `chunk.elevation` / `chunk.orthomosaic` return views (`None` before the task runs) with the grid metadata, `heights()` / `pixels()` / `labels()` as nested lists, and `data` as raw bytes. `chunk.buildDem(...)`, `chunk.buildOrthomosaic(...)`, `chunk.exportDem(...)`, `chunk.exportOrthomosaic(...)` are thin wrappers over `run_task` (same schema, same meta recording). The module does not depend on numpy, so the nested-list accessors are slow and memory-hungry on a real product (a 4k×4k ortho is ~67M Python ints); prefer `data` for bulk transfer.
- **TGV DEM smoothing:** plain Chambolle–Pock with fixed steps, no preconditioning or multigrid. It does not reach its tolerance in the default 500 iterations; energy is still ~1.7% above the converged value. About 0.4 s for a 128² grid; `tgv_tiled` solves overlapping tiles with a coarse warm start, and the out-of-core build smooths through on-disk stores, so a 4k² DEM no longer needs the whole grid in memory (the tiled solve differs from the whole-grid solve at its seams; see the out-of-core notes in `../LIMITATIONS.md`). There is no multi-GPU solver and no GPU TGV path.
- **TGV near cliffs:** an outlier spike right at a height discontinuity (building edge) can survive. In tests, up to 6.9 units on a +10 spike sitting on a 14–18-unit step, against ≤ 0.33 everywhere else. The L2 data term barely helps with outliers (RMSE 1.44 → 1.21); use L1.
- **Hole filling (natural neighbour):** in Build DEM, a hole bordered by at most `sibson_exact_max_sites` data cells (off by default; e.g. 20 000 enables it) is filled with exact Sibson interpolation on the Delaunay triangulation of those cells, which reproduces planes exactly. Larger holes, cells outside the convex hull of their bordering cells, and the orthomosaic's colour hole fill still use the grid-based approximation (Park et al. 2006): the ring of filled cells right next to the data gets few samples, so a small step can appear there (up to ~3× the local slope × one cell, about 1.5% of range on the test plane), and its cost grows with the area of the largest hole (r²). The exact pass runs after the approximation and costs one extra byte per cell. IDW's neighbour set can slightly exceed the requested k.
  - **Filled cells degrade with distance to measurement.** On the aerial-nadir benchmark (run 40877081029 against the unfilled control 40891206988), bounded by distance to the nearest measured cell, NMAD / p95 / bias:
    - 0–2 m: 0.46 / 2.70 / −0.06 m
    - 2–5 m: 0.51 / 4.07 / −0.20 m
    - 5–10 m: 0.53 / 5.05 / −0.29 m
    - 10–20 m: 0.73 / 6.08 / −0.39 m
    - \>20 m: 1.21 / 5.61 / −0.69 m

    The fills sag (negative bias) as the distance grows, while measured cells are unchanged (the fill only adds cells). `max_fill_distance` (BuildDem parameter, metres, default 0 = unlimited) caps how far a fill may reach from measured data. For a measurement-grade DEM use `max_fill_distance=10`: the bias there is already 6× the near-field value (−0.39 vs −0.06 m) and the NMAD more than doubles past 20 m (1.21 vs 0.46 m). The orthomosaic is the case for the uncapped default: it needs colour wherever it has geometry, and a settled height still rectifies correctly.
- **BuildDem:**
  - Coverage follows multi-view overlap. On the aerial block, interior-only fill ("enabled") covers 87% of the area: the missing 12% is seen by only one camera. "extrapolated" covers 100%, at 2.5 cm median / 11 cm p90 error in the extrapolated cells, against 1.1 / 3.6 cm in observed cells.
  - The DEM covers the bounding box of the source data and ignores `chunk.region()`. The box is robust to far samples (an axis more than twice its 0.5th-99.5th percentile core is clipped to that core plus 3%), so a few outlier depth points cannot blow the grid up; genuine extents under that ratio are kept exactly.
  - Per-cell aggregation is the median (point cloud and depth maps) or the max (mesh); there is no point-class filtering.
  - TGV uses DEM-specific weights (α1 = 0.2, α0 = 0.4) and treats interpolated cells as unit-weight data. On the aerial scene it gives no measurable gain over no smoothing (p90 0.0293 vs 0.0296 m); the generic defaults smeared metre-scale steps.
- **Orthomosaic core:** the output is processed in memory-bounded blocks. A grid whose whole-run estimate fits the machine's budget is built as one piece (byte-identical to the pre-blocking code); a larger one is split into square blocks with a margin, each block rectifying only the cameras that reach it and copying only its interior into the assembled RGBA output. Two consequences remain:
  - The in-memory path keeps the assembled output (`rgb+alpha` 4 B/cell plus the seam-label field 4 B/cell, 8 B/cell of the FULL grid) resident as one piece; only the per-block windows are bounded. With `out_of_core = "auto"` (the default), a build whose whole-grid working set exceeds a quarter of the memory budget keeps the assembled RGBA in an on-disk tiled store instead, and saves and exports it streaming (see the out-of-core orthomosaic notes in `../LIMITATIONS.md` for the remaining materialising consumers and the differences: blocked mosaic blending, the window-wise hole fill, and the unsupported multiband/texture-hole-fill combinations).
  - The seam labeller in a block sees only block+margin, not the whole grid, so a blocked labelling is not bit-identical to a whole-grid one. Continuity is enforced by pinning, in raster order, the overlap an earlier block already decided, out to the blend pyramid's reach; cells nearer the border stay free, so the optimiser keeps a full window of context instead of inheriting whatever its neighbour's window edge chose. A seam that would have been optimal by crossing two full blocks away cannot be found. Mosaic blending is a local operator up to its pyramid support, and the block margin covers that support twice (once for the pyramid read, once for the colour grown into each tile's invalid cells) plus a 64-cell alignment slack. A window truncated at the OUTPUT border is edge-padded to the size the whole grid's pyramid depth needs, so every block applies the same depth and an edge block cannot blend with a shallower operator. The blocked bundle is nonetheless not bit-identical: the masks and the Gaussian/Laplacian levels are edge-clamped blurs, so near a validity edge a block's value can differ from the whole grid's by a grey level or two. Measured on the aerial fixture at 0.125 m (950x722, 3x2 blocks of 464):

  * **seam refinement off** (the render is a pure function of the per-cell argmax, so the two labellings cannot differ): coverage identical to the pixel and all but a fraction of a percent of pixels within one grey level, worst case a handful of levels. This is the case the colour-equivalence test pins.
  * **seam refinement on** (the shipping default): the optimiser runs per window and legitimately places a seam somewhere else in the overlap, so a cell that switched cameras reads the other view's colour. Measured 97.8% of pixels within one grey level, 1.2% with a difference >= 8 levels, worst 28 of 255. That residual is SEAM PLACEMENT, not blending: within two cells of an interior block border 0.85% of pixels differ by more than two levels against 1.17% elsewhere, i.e. the border is *better* than the interior, which is what rules out a systematic block grid. The default is therefore visually equivalent but not bit-identical, and a colour bound tighter than ~96% would be measuring where seams landed, not whether blocking is correct. Average and Disabled blending are per-cell and byte-identical, and the pinned labels mean a blocked seam map never restarts at a block border; the test checks that the blocked labelling does not split significantly more border-crossing cell pairs than the whole-grid one (a hard "pinned label unchanged" counter cannot fail, because the block loop restores any label the optimiser drops).
  - The block layout is chosen from an ESTIMATE of the window's footprint (`min(summed crop boxes, one window per camera)`); a camera whose footprint is much larger than the window (a very wide-angle or nearly horizontal oblique) can make a window's real cost exceed the prediction, so the last-resort whole-grid guard still runs.
  - The plan uses the LARGEST block (4096, 2048, 1024 or 512 cells) whose estimate fits `platform::memory_budget_bytes` -- 60% of physical RAM, or `ALPHASHAPE_MEMORY_BUDGET_MB`. There is no separate absolute ceiling, so a big workstation legitimately plans a big block (fewer blocks, less margin overhead) rather than being capped. The estimate counts one window's stages, the assembled RGBA + label raster, the assembled-grid `fill_holes` (which runs once after the last block) and the decoded-photograph cache; the cache takes half of what is left over, capped at 2 GB, so it can never be the reason a run does not fit. Photographs are decoded through that LRU cache, and the next block's frames are moved to the head of the LRU before the current block's decodes, which is what keeps a flight's frames resident across a 3x3 block run.
  Per-camera colour compensation is an affine (or gain-only) model per channel, `color_correction` ("affine" by default, "none" for the uncorrected product); it falls back to the identity when it cannot be solved. Occlusion is a fixed half-DEM-cell ray march, not an exact grid traversal: it stops once the ray rises above the DEM's tallest sample, which is an exact bound and never drops an occluder, so occluders thinner than about one DEM cell can still be missed. Mosaic blending is slightly less faithful than hard seams on the synthetic scene (7.4 vs 7.0 mean error) in exchange for less visible seams.
- **Seamlines:**
  - Multi-scale alpha-expansion with single-threaded push-relabel max-flow. Deterministic, but the seam stage does not use multiple cores.
  - The cost weights (data 0.02, seam 2.0, smoothness 0.30) were tuned on the synthetic block only.
  - Seams may still cross a uniform roof, where all views agree (130 edges around the building vs 236 for the plain best-camera labelling). They are invisible there but not removed.
  - The full 12-camera ortho (rectify + seams + blend) takes ~4.5 s against a 5 s test budget, so the test can be flaky on a loaded machine.
- **BuildOrthomosaic:**
  - No reprojection: `projection` must equal the DEM's EPSG, otherwise it fails with "reproject the DEM first".
  - The automatic resolution is the true ground sample distance measured at each camera's image centre on the surface: slant range / (focal × cos incidence), median over the enabled cameras. It is correct for an oblique flight (a 45-degree camera yields about twice the nadir footprint). **The footprint assumes level ground at the DEM median height**: the incidence term is the vertical (|direction.z|), not the local surface normal, so it does not model a slope or the change in footprint across a slanted surface within one image. A Geographic (EPSG:4326) grid gets the metric result converted to degrees at the surface's latitude. The default is the measured GSD with only a sanity floor of one eighth of the DEM cell; it is not clamped any coarser.
  - Mosaic blending is ~3× slower than average/disabled (28 s vs 9 s for a 1025×779 ortho of 12 images), with everything in memory.
  - The occlusion step is half the DEM cell (independent of the ortho cell, so asking for a finer ortho does not multiply the march cost). The march terminates when the ray climbs above the tallest DEM sample — an exact bound derived from the DEM's statistics, so it never drops a genuine occluder. Occluders thinner than about one DEM cell can be missed.
  - A resolution that would need more than 2^31−1 output cells (or a non-finite one) is refused before the grid is built, rather than overflowing the grid's integer dimensions.
  - `fill_holes` fills only interior holes (natural-neighbour colour, made opaque); it does not inpaint texture.
  - An optional multi-view consensus ghosting filter (`ghosting_filter`, Bool, default off) removes moving objects seen by a minority of overlapping views. It needs **at least three overlapping views** at a cell for a consensus to exist; with only one or two the cell is never marked. A stationary object whose colour differs in every view (a repainted roof, a permanent sign that appears only in newer photos) is the consensus and is not a ghost, so the filter does not remove it. Manual seamline editing remains unavailable. Per-camera gain and affine colour correction are available (`color_correction`; affine is the default, `"none"` restores the uncorrected product).
  - Peak memory is estimated per stage (rectify, seams, blend, finalize; the peak is the largest, not the sum) from the cell count, the summed camera footprint, the plane→local node map and one decoded photograph; the seam stage's push-relabel graph is included at the 2× pyramid level that alpha-expansion actually solves, and a ghosting run counts its full-resolution graph (bounded to the marked cells' neighbourhood, costed at the whole-grid worst case) plus the mask and speckle scratch planes. A run whose estimate exceeds 60% of physical RAM (or `ALPHASHAPE_MEMORY_BUDGET_MB`) is handled two ways:
    - **With the default (automatic) resolution**, the cell is **coarsened automatically** to the finest value that fits (three significant figures), the run completes, and a Warning names the measured GSD, the estimated requirement, the budget and the chosen cell, with how to override it. This is what makes an 8 GB laptop build a small block without a manual setting.
    - **With an explicit resolution**, the run is refused with a message naming a coarser resolution, because an explicit cell is the user's decision and must not be silently changed.
  - Block-wise processing bounds the per-block windows; on the out-of-core path (`out_of_core = "auto"`, the default when the whole-grid working set exceeds a quarter of the budget) the assembled RGBA lives in an on-disk tiled store, while `out_of_core = "off"` keeps the in-memory assembled raster as one piece (see the Orthomosaic core entry above), so a low-memory machine can still be limited by it. When even a 512-cell block cannot fit, the automatic cell is coarsened (with a Warning) or an explicit cell is refused.
  - Ortho from a mesh surface is less complete (91% coverage, error 15 vs 10–11 grey levels) because the DSM is rasterised from the mesh at ortho resolution.
- **Validation scene:** the aerial test scene is synthetic: 12 photos with no lighting or shadows, no lens distortion, and exact GPS. Its outer edges (about 1 m at y = ±45) are not seen by any camera. Accuracy on real imagery is not yet measured.
- Heights are ellipsoidal (WGS84). No geoid model, so DEM heights are not orthometric ("above sea level").

## M10 — GPU layer

- **Scope:** this milestone lands the backend-neutral compute core
  (`src/gpu`): device discovery, buffers, sampled images/samplers, SPIR-V
  kernels, dispatches, validation and CPU fallback, plus the first two
  algorithm ports, GPU PatchMatch (below) and the GPU Poisson solve (below).
  The five original test kernels (saxpy, reduce_sum, 3×3 box filter,
  chain_add, image_sample_test) remain test kernels.
- **One backend:** Vulkan via the platform loader and driver (MoltenVK on
  macOS, the graphics driver on Windows, the distribution ICDs on Linux).
  There is no OpenCL or Metal path; on hosts where no Vulkan loader or driver
  can be loaded, `gpu::available()` is false and every caller must go through
  `with_fallback` (or not use the layer at all).
- **Validated drivers, and which are not:** the device tests run on an Apple M1
  with MoltenVK (Vulkan SDK 1.4.363.0), on x86-64 Ubuntu 24.04 and Windows Server
  2022 with Mesa's CPU Vulkan driver (llvmpipe / lavapipe), and — the only
  hardware lane — on an NVIDIA Tesla T4's Linux Vulkan driver (GitLab CI).
  AMD and Intel hardware drivers and Windows hardware drivers are unverified:
  the Windows CI lane has no GPU, so it exercises lavapipe there.
  MoltenVK is a portability driver: the instance enables
  `VK_KHR_portability_enumeration` and the device enables
  `VK_KHR_portability_subset`; both are probed and enabled only when advertised,
  so the non-portability path runs on Linux and Windows.
- **Both PatchMatch search kernels are built without the SPIR-V optimiser on
  every platform, so the GPU depth search is not faster than it was.** `pm_init`
  and `pm_refine` are the only kernels built this way; every other kernel takes
  `glslc -O`. An optimised module of either changes results on NVIDIA hardware.
  Measured on a Tesla T4 with driver 535.161.07 against the same CPU reference:
  optimised `pm_init` reports 100.00% depth agreement but **0.92% normal
  agreement**, and optimised `pm_refine` reports **93.4% dense agreement** and a
  fused TV-L1 mesh with 1276 boundary edges against the CPU's 1268. The
  unoptimised modules are at 100.00% / 100.0% / 1286 and equal, which is what
  `main` measured and what ships.
  What has been ruled out, so the next attempt starts from there rather than from
  the beginning (also recorded at the top of `pm_math.glsl`): it is not the
  shaders' own undefined behaviour — an out-of-range index in a never-taken
  branch, aggregate `inout` search state, a mutable RNG cursor and a
  fixed-trip-count draw loop were all found and fixed, and the 0.92% did not move
  after any of them, nor across three different generator shapes; not the shared
  cost core, because `pm_init`'s depths, drawn from that same stream at index 0,
  are 100% exact while its normals, drawn at indices 1 and 2, are not. Contraction
  is a separate, also-unresolved factor: see the next two bullets.
  The exemption cannot be keyed on the device: a kernel is compiled and embedded
  when the engine is built, not when a device is selected, and shipping both
  modules would double the shader build. The cost is real and deliberate —
  `[gpu timing]` on the T4 is 4.26 s against the CPU's 32.49 s (7.62x) — and
  accuracy outranks it. Diagnosing further needs T4 hardware and `spirv-dis` of
  both modules.
- **The fix that would make an optimised module agree with the CPU does not
  compile here.** `sample_image()` floors the projected coordinate, and the CPU
  computes the chain from a candidate plane to that coordinate in double as
  separately rounded operations, so a single fused multiply-add moves the sample
  to a neighbouring texel, changes a ZNCC and flips the winner-take-all selection.
  On the Tesla T4, optimised `pm_refine` with only the final coordinates marked
  `precise` is at 93.4% dense agreement. Marking every fuse-capable step of the
  chain — the facing dot, `rho = depth * nb`, the candidate-level bearing dot, the
  camera-frame point, `r2`/`radial_scale`/`xd`/`yd` in the distortion polynomial,
  the final `u`/`v`, and the inverse-depth perturbation — is what the arithmetic
  needs, and it is what `glslc` cannot build: it is OOM-killed (exit 137 at about
  7 GB) on a macOS and a Linux runner at `-O`, at `-Os`, **and at `-O0`**. The
  last of those is the decisive measurement: with no optimiser flag at all,
  NoContraction along that chain alone exceeds a runner's memory. So this
  toolchain cannot produce an exact optimised PatchMatch module at all, and
  without the chain the optimised module is the 93.4% one. Nothing is marked
  `precise` beyond the four ZNCC accumulator declarations that shipped before,
  because at `-O0` a mark changes no arithmetic and only risks the build.
- **GPU PatchMatch's depth search is exact against the CPU, and is tested as
  such.** Both implementations draw the same hypotheses from the same keyed
  stream and evaluate the same ZNCC cost, and the unoptimised modules agree bit
  for bit: 100.0% on the dense fixture and on all three aerial cameras, and the
  fused TV-L1 mesh comes out with the CPU's exact boundary-edge count.
  `PatchMatchGpu.RefineSweepsMatchCpu` gates the search kernel at ≥99% on
  hardware (the older `Iterations = 0` test never reached it; the floor fails the
  93.4% regression but not the 99.8–99.9% that ordinary last-digit rounding
  already produces on the plane and distorted fixtures), and
  `TvFusionGpu.BuildModelMeetsCpuBounds` asserts the fused mesh's boundary-edge
  count is *equal*, which is a discontinuous function of that agreement and the
  sharpest available check. The guarantee is about the refiner's arithmetic, not
  about other drivers' transcendental functions: agreement is exact on the
  drivers tested, and the test's floor leaves room for a driver whose `sin`/`cos`
  round differently.
- **What Linux/llvmpipe and Windows/lavapipe do and do not validate:** they do
  validate the loader path with a system loader and a system ICD, instance/device
  creation, the whole dispatch/buffer/barrier/validation-layer surface, and the
  correctness of every ported kernel (GPU PatchMatch and the GPU Poisson solve
  are checked against their CPU references there). They do NOT validate
  performance at all: llvmpipe and lavapipe are the CPU, so no speed-up statement
  transfers, and the timing/speed-up tests skip themselves via
  `gpu::is_software_device`.
  It also cannot validate anything fp16: llvmpipe's LLVM 20 backend aborts the
  process on the `packHalf2x16`/`unpackHalf2x16` pattern in the TV-L1 dual
  kernel ("Cannot select: ... anyext from i16"), so `tv_l1_fusion_device`
  declines software devices and takes the CPU path (the kernel stays
  hardware-only until that driver limitation changes). lavapipe is the same
  gallium driver, so the same decline applies on Windows.
- **Submission model (WP-10.3, extended by WP-31):** `run_async` + `Ticket`/`wait`
  replace the single synchronous path; `run` is `run_async` + `wait`. The ring is
  two command pools with one fence per slot and a hard cap of
  `kMaxInFlight = 4` un-waited submissions per context (the 5th throws
  `gpu::Error`). Long iteration loops go through `run_batched`, which splits
  them into submissions that each last roughly 50-100 ms. Fence waits poll in
  1 s slices with a 5 s total budget on hardware and 10 min on a CPU driver;
  a timeout or `VK_ERROR_DEVICE_LOST` marks the device unusable for the rest of
  the process and the operation reruns on the CPU. What is *not* verified:
  - **Two queues:** a second compute queue is created only when the selected
    family reports `queueCount >= 2`, and is used only by
    `Submission{.queue = 1}`. Both validated drivers (MoltenVK on M1, llvmpipe)
    expose a single compute queue, so only the single-queue fallback path has
    ever run; the cross-queue path is compiled but unexercised.
  - **Timeline semaphores:** none. Cross-queue and cross-submission ordering is
    a host-side `wait` on the fence, so a producer/consumer split across two
    queues serialises on the CPU between submissions.
  - **Device-local staging on non-unified memory:** the staged copy path is
    implemented (64 MiB ring, chunked, explicit bounds-checked offsets) and is
    exercised on llvmpipe, whose heap is unified but which keeps the staged
    path deliberately. The genuinely non-mappable VRAM case (a discrete GPU
    with a separate host-visible heap) is unverified: no such device was
    available. On an integrated GPU (`info().integrated`) `DeviceLocal` and
    `HostVisible` resolve to the same mappable heap and no staging is used.
  - **PatchMatch stays host-visible** by design
    (`patch_match_gpu_prefers_host_memory()` returns true): its whole grid is
    seeded and read back per call, so a DeviceLocal working set would add two
    grid-sized staged transfers per call for no gain. Poisson's large vectors
    are DeviceLocal.

- **Images and samplers (WP-10.2):** `gpu::Image2D` and `gpu::Sampler` exist
  with `Format{R8Unorm, R8G8B8A8Unorm, R32Float}`, `Filter{Nearest, Linear}`
  and `AddressMode{ClampToEdge, Repeat, MirroredRepeat}`. Bindings are typed
  from SPIR-V reflection (`OpTypeSampledImage` over a 2D `OpTypeImage` ->
  `COMBINED_IMAGE_SAMPLER`), never from the binding number. What is still
  limited:
  - **Combined samplers only.** A bare `OpTypeImage` or `OpTypeSampler` (the
    separate-image/separate-sampler Vulkan form) is rejected at pipeline build
    with "separate images/samplers unsupported"; non-2D dims, storage images
    and any descriptor set other than 0 are rejected the same way.
  - **Three formats, one level.** R8/RGBA8/R32Float; no depth format, no mip
    chain, no array or 3D image, no image writes from a shader (no storage
    images) and no render pass — sampled reads only.
  - **No per-dispatch transitions.** An image is in
    `SHADER_READ_ONLY_OPTIMAL` after its first `upload`; upload/download each
    record their own transitions on a dedicated command buffer and wait for
    in-flight work, so a dispatch never records an image barrier. Reading the
    same image from two dispatches in one `run` is free; writing an image from
    a shader is not supported at all (see above).
  - **Host copies are not cheap.** Each `upload`/`download` allocates a
    temporary host-visible buffer for the whole image and waits for its fence,
    so a per-frame upload pattern would be slow; coarse per-call uploads (the
    intended use) are fine. The staging buffer is freed after the fence
    signals.
  - **No limit checks.** `maxImageDimension2D` and
    `maxPerStageDescriptorSampledImages` are not queried; exceeding them fails
    at `Image2D::create` or pipeline creation with `gpu::Error` (which
    `with_fallback` turns into the CPU path).
  - **Validated on llvmpipe and MoltenVK only** (as above). Both are unified
    memory, so the discrete-GPU image path (device-local VRAM plus a
    host-visible staging copy) is unverified. `image_sampling_supported`
    reports the sampled-image and transfer bits from
    `vkGetPhysicalDeviceFormatProperties`; a device that cannot sample a
    format makes the image tests skip with the driver's rejected feature mask
    logged.
- **Memory kinds:** `make_buffer` (and `Buffer::of`) take a
  `MemoryKind`. `DeviceLocal` allocates with
  `VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE` and stages host copies; `HostVisible`
  allocates persistently-mapped host-visible memory (device-local on unified
  memory). On a discrete GPU a DeviceLocal buffer that the driver still backs
  with a mappable heap is *forced* through the staging ring, so the code path
  does not depend on which heap VMA happened to pick. There is no readback
  budget or eviction; a buffer that does not fit fails with `gpu::Error`.
- **No multi-GPU:** one context owns one device, and `run` never splits a
  dispatch across devices. `enumerate_devices()` reports the full list, but
  selection is a single index.
- **Memory sizing:** `required_memory` is checked against the largest
  device-local heap with a fixed 10% headroom. There is no budget query or
  eviction; a buffer that does not fit fails the allocation with `gpu::Error`.
- **Push constants:** at most one push-constant block, scalars/vectors only;
  the block size is derived from the SPIR-V member offsets. Arrays, matrices or
  nested structs in push constants are rejected.
- **Descriptor sets:** one set per dispatch, allocated from a per-`run` pool.
  The pool is sized to the exact number of storage buffers and combined image
  samplers bound (previously a fixed eight per set, which capped a kernel at
  eight bindings; the PatchMatch kernels use fourteen); a descriptor kind the
  batch does not use is omitted from the pool because a zero `descriptorCount`
  is itself a validation error. There is no descriptor caching or bindless
  access.
- **Golden self-check is per port, not central:** `compare()` and the
  `ALPHASHAPE_GPU_SELF_CHECK` convention exist; GPU PatchMatch
  (`BuildDepthMaps` on the first image) and the GPU Poisson solve (on the first
  solve) are the consumers. Other kernels do not use it.
- **Failure counter is process-global:** `failure_count()` counts every
  fallback, not per-kernel or per-context, and is never reset.
- **Loader failure is terminal:** the first failed `dlopen` attempt is cached;
  setting `ALPHASHAPE_VULKAN_LIBRARY` after `available()` has been called has no
  effect until the process restarts.
- **Validation:** `ContextOptions::validation` enables the layer only when it is
  discoverable. The baked `VK_LAYER_PATH` points into the SDK; on a machine
  where the SDK is removed after build, validation is silently skipped (tests
  skip rather than fail).

### GPU PatchMatch (`stereo::run_patch_match_device`)

The dense-stereo hot spot is ported: `BuildDepthMaps` runs PatchMatch on the
GPU per reference image through `gpu::with_fallback`, and the CPU on any
device failure (logged once, counted by `gpu::failure_count()`).

- **Scheme:** red-black checkerboard propagation with random refinement
  (Galliani, Lasinger & Schindler 2015). Each half-sweep updates one colour
  from its 4 adjacent and 4 distance-3 neighbours' planes, then draws a fresh
  random plane and a perturbed incumbent. The propagation order therefore
  differs from the CPU's sequential sweep; the cost (ZNCC window, the
  k_eff visibility vote rule, `max_cost` cut, sentinel 2.0) is the same
  function.
- **Determinism:** the CPU's stateless splitmix64 stream is reproduced in GLSL
  with 32-bit-word emulation of the 64-bit arithmetic and the same
  (seed, pixel, iteration, stream) key, so both paths draw the same hypotheses
  and the GPU result depends on no scheduling. Two GPU runs are bit-identical.
- **float32 only:** geometry stays in the reference camera frame, but ZNCC
  sums are accumulated in float (the CPU uses double). The dense fixture agrees
  with the CPU on 100.0% of jointly valid pixels within 1% relative depth
  (per-map median relative difference 0.00, max 2.8%); the synthetic plane
  scene agrees on 99.4%, with a median relative depth error of 1.6e-3 against
  the CPU's 1.0e-3 and full coverage.
- **Measured speed-up:** 2.4–2.9x on the M1 for one dense map at downscale 1
  (480x360, 7 neighbours; GPU 1.5 s against CPU 3.7–5.1 s with 8 threads).
  Aerial nadir blocks at downscale 1 are 1.7–1.9x. The 3x target is not
  reached. The rejected variants, all measured: a sample-major loop with an
  accumulator array (1.0x, register spill), a haloed tile in shared memory
  (0.8x, occupancy), candidate depths in shared memory (1.3x, bank
  conflicts), 32-lane workgroups (2.0x), and 128-lane workgroups (2.3x). The
  shipped layout keeps the candidate depths in a per-lane register array and
  stages only the view records and window offsets in shared memory.
- **Not bit-identical to the CPU:** the same hypotheses are drawn and evaluated
  in the same order, so rounding is the only difference, but ZNCC sums are
  float32 (see above). No existing test needed pinning: the CPU tests call
  `run_patch_match` directly, and every end-to-end test passes with the GPU on.
- **Kernel limits:** at most 49 window samples (radius 5 at step 2, radius 3
  at step 1) and 32 neighbours per reference. Larger windows or more
  neighbours fall back to the CPU for that image (`patch_match_gpu_supported`).
- **Fisheye:** the GPU forward model covers the Frame and Fisheye branches;
  only the Frame path (clean and distorted) is tested.
- **Fallback granularity:** per reference image, not per kernel: a GPU failure
  re-runs the whole image on the CPU.

### GPU Poisson solver (`meshing::poisson_solve_with_fallback`)

`screened_poisson()` assembles the discrete system exactly as before and runs
the Jacobi-preconditioned conjugate-gradient solve on the GPU through
`gpu::with_fallback` (CPU on any device failure). Assembly and result
finalisation are shared with the CPU path (`poisson_internal.hpp`), so both
solvers see the same operator, right-hand side, preconditioner and iso level.

- **Two dispatches per CG iteration, one submission per 32 iterations.**
  `poisson_spmv` computes `q = A p`, `p.q` and `alpha` (with the search direction
  `p = z + beta p_old` materialised on the way); `poisson_axpy` computes
  `x += alpha p`, `r -= alpha q`, `z = r / diag`, `r.r`, `r.z`, `beta` and
  `rho <- rz`. Both fuse their reductions with a subgroup shuffle tree plus a
  last-workgroup atomic counter, so a full iteration is one command buffer of two
  dispatches. Measured on llvmpipe: 15 submissions for 480 iterations
  (0.031 submissions/iteration, i.e. the batch is 32 iterations).
- **float32 vectors, double decisions.** M1 shaders have no fp64, so the vectors,
  the stencil and the on-device recurrences are float32. The two reduction
  partials per workgroup are read back and re-summed in compensated double
  (Neumaier) on the host, and the convergence decision is made on that double
  norm. The accepted solution is then checked against a TRUE residual
  recomputed in double (`rhs - A x`); the returned field therefore meets the
  CPU tolerance even though the float32 iterate alone cannot reach it.
- **Kernel safety.** Every shader loop is bounded by a compile-time constant or a
  push constant (the reduction loops run over `gl_NumSubgroups` <= 256 or
  `pc.groups`), every buffer index is checked against a pushed size (`pc.n`,
  `pc.groups`) before it is formed, and the voxel index is additionally guarded
  so the stencil taps are either in-range or provably skipped. Dispatch counts
  are ceil-divisions, and `poisson_gpu_supported` rejects systems whose group
  count exceeds the Vulkan-guaranteed 65535 per axis (CPU fallback instead).
- **Iterative refinement was needed.** On the synthetic sphere the float32 solve
  stalls at ~5e-6 to 8e-6 relative residual, so one refinement round is used: the
  CPU forms `b - A x` in double and the device solves `A d = ...` with the same
  float CG, accumulating `d` in double. Up to 6 rounds are allowed. The round
  count is logged once per process and exposed as
  `poisson_gpu_last_refinements()`.
- **Measured speed-up:** 2.8–3.4x at 128³ against the 8-thread CPU solve (GPU
  ~1.0 s including the refinement round, CPU ~2.8–3.2 s), 480 versus 443
  iterations because of the refinement restart. Measurements during a busy
  period (another executor's build on the same machine) reached 5.4x on the same
  test, so the CPU side is the one that moves; the ~1.0 s GPU figure is stable
  to ±3%. The 5–8x estimate is not reached:
  both paths are memory-bound (the CPU is already using 8 of 8 cores for a
  7-point stencil), and the reference `saxpy` on the same vectors runs at
  ~19–35 GB/s on this machine. Dispatches are ~0.5 ms each at 2 M voxels; the
  fused reduction costs ~0.4 ms of that against a bare `saxpy`.
- **Rejected variants (all measured):** subdividing the vector into vec4 aliases
  (2.1–3.0 ms per dispatch: LLVM's scalar alias path does not coalesce), a
  haloed in-plane shared-memory tile (1.11 vs 1.04 ms), a haloed 32×8×4
  volumetric tile (1.7 ms), a 1024-lane workgroup (0.36 ms against 0.22 ms for
  the submission floor), and restarting CG every batch (408 iterations for a
  worse residual).
- **Grid geometry:** the stencil assumes the CPU's exact 7-point Neumann layout
  and bounds; it is a 3D dispatch indexed `x`-fastest with no integer division.
  Systems beyond 2³¹ voxels, or beyond 65535 workgroups on any dispatch axis,
  fall back to the CPU (`poisson_gpu_supported`).
- **Validated on llvmpipe (Ubuntu VM, Mesa CPU driver).** The full
  `PoissonGpu.*` suite passes there: radius accuracy matches the CPU bounds
  (median 0.024 voxel, p95 0.115 voxel at 64³), GPU-vs-CPU relative L2 is
  2.8e-06 with a 0.0000-voxel median iso-surface vertex distance, the final true
  residual is 2.05e-08 (tolerance 1e-06), two runs are bit-identical, and the
  disabled/forced-failure fallbacks behave (identical to CPU; failure count +1).
  The end-to-end BuildModel point-cloud case matches the CPU test's bounds and
  face count exactly. The 128³ speed-up bound is skipped on software devices:
  measured 0.40x there, because the "device" is the CPU behind the emulated
  queue. **M1 (2026-10-21): 128³ GPU 1.14 s vs CPU 3.60 s (8 threads) = 3.15×, 480 iterations in 15 submissions, one double-precision refinement round; accuracy identical to CPU.**
- **Determinism:** every reduction is a fixed tree order and the host sums the
  partials in index order, so two GPU runs are bit-identical
  (`PoissonGpu.DeterministicRunToRun`).
- **`ALPHASHAPE_GPU_SELF_CHECK=1`** also runs the CPU solver on the first solve
  and logs `gpu::compare` stats plus the relative L2 difference and both
  iteration/residual figures.

### Cross-platform build (macOS arm64 + Linux x86-64)

- **Platforms:** the engine builds and passes its suite on macOS arm64 (clang), Ubuntu 24.04 x86-64 (g++ 13; 763/763, ~45 min on a 4-core VM) and Windows 11 x86-64 (clang-cl 19.1.5 / MSVC ABI; see the Windows section below).
- **Portable random numbers:** `<random>` distributions differ between standard libraries, so the RANSAC and test-scene generators now use our own `portable_rng`. The same seed gives the same samples on every platform. This changed the fixed random draws, and some accuracy bounds turned out to have been tuned to one lucky draw. They were widened after a multi-seed check:
  - `BundleAdjustment.ConvergesOnSingleSidedArc`: 0.02 → 0.05. Across 7 seeds the error ranges 0.024–0.098, so even 0.05 holds only for the pinned seed. The single-sided arc stays genuinely weak, as noted in M5.
  - `BundleAdjustment.FisheyeCameras`: 0.6 → 0.65 (seed spread 0.579–0.615).
  - `AlignCamerasSequence`: camera-centre chord error 0.5% → 0.8% (measured 0.691%); rotation 1.5° → 2.5° (measured 1.93°). Alignment on the 8-image arc is about 40% worse on this draw than the old bounds implied.
- **`-ffp-contract=off`** is set globally so CPU results match across compilers. The CPU no longer fuses multiply-adds, which costs a little speed in tight float loops. GPU kernels may still fuse, so GPU-vs-CPU checks use relative (ulp-scale) tolerances.
- **Argument evaluation order is unspecified, and it broke two seeded fixtures (M5, 2026-10-21).** `Eigen::Vector3d(f(rng), f(rng), f(rng))` and `callee(f(rng), g(rng))` consume one stream in an order the standard leaves unspecified: clang evaluates arguments left to right, g++ right to left. Four tests passed on Ubuntu and failed on the Apple M5 with the *same* seed:
  - `BundleAdjustment.ConvergesOnSingleSidedArc`, `.SelfCalibrationRecoversIntrinsics`, `.CentrePriorsFixTheGauge`: the synthetic scene was built in a different draw order, so macOS saw 1140 observations where Linux saw 1192 (arc case) and every statistic shifted. Fixed with `draw2`/`draw3` in `tests/test_bundle_adjustment.cpp`, which sequence the draws explicitly **in g++'s right-to-left order**, so a seed selects the same scene everywhere *and* the existing bounds keep the scenes they were calibrated on (all 15 `BundleAdjustment.*` now pass on both, printing identical values).
  - `PatchMatch` produced different depth maps on a bit-identical synthetic scene: the initial hypothesis pass matched exactly, but the first refinement sweep diverged because `evaluate_hypothesis(ctx, local, random_depth(rng, ...), random_cone_normal(rng, ...), ...)` consumed the stream in a different order. A greedy discrete optimiser amplifies that one flip into 2000/43200 differing depth-map pixels (median 0.013 m), then a different mesh (19999 vs 20000 faces), and finally `BuildTextureEndToEnd.BakesTheSceneOnTruthPoses` landing on opposite sides of its bound. Fixed by sequencing the draws in `stereo/patch_match.cpp`; the depth, normal and cost arrays are now bit-identical on both platforms.
  - **Rule: any call that draws twice from one engine must sequence the draws into locals first.** `src/` is clean (the only engine draws are `distinct_indices`, one call per sample). The follow-up sweep converted every remaining fixture and added a guard, so the rule is now enforced rather than remembered:
    - **Endpoints fixed** (draws sequenced in g++'s right-to-left order with `draw2`/`draw3`/`draw4`, now shared in `tests/test_rng_helpers.hpp`): `test_absolute_pose.cpp` (rotation axis, pose translation, world points, RANSAC noise), `test_two_view.cpp` (unit ray, noise direction, planar scene), `test_similarity.cpp` (quaternion rotation, cloud, translation, noise), `test_structure_builder.cpp` (point cloud, pixel noise, private cloud), `test_five_point.cpp`, `test_view_selection.cpp`, `test_triangulation.cpp`, `test_tv_fusion.cpp`, `test_tv_fusion_gpu.cpp`.
    - **`std::` distributions removed from the remaining fixtures** (`test_structure_builder.cpp` above all: libc++ and libstdc++ map engine bits differently, which is why that suite printed a worst rotation of 0.0498 vs 0.0624 and 277 vs 279 corrupted tracks from the same seed). Also `test_two_view.cpp`, `test_absolute_pose.cpp`, `test_similarity.cpp`, `test_five_point.cpp`, `test_triangulation.cpp`, `test_view_selection.cpp`, `test_tv_fusion*.cpp`, `test_aerial_fixture.cpp`, `test_atlas_pack.cpp`, `test_depth_filter.cpp`, `test_interpolate.cpp`, `test_tgv_denoise.cpp`, `test_gpu.cpp` and `test_project_roundtrip.cpp`. All now draw through `portable_rng`.
    - **Guard:** `tools/check_rng_order.py` flags two-or-more engine draws in one expression group, any `std::*_distribution` and `std::shuffle`, and runs as the `rng_order_check` ctest over `src/` and `tests/`. It understands that braced initialisers *are* sequenced ([dcl.init.list]/4 — verified identical on clang and g++), so `P p{f(), f()}` is accepted while `g(f(), f())` is not; a legitimate multi-draw statement carries a `// rng-order: ok` marker. `test_matcher.cpp`'s `std::shuffle` became Fisher-Yates over `rng::index_below`. On the touched suites both platforms now print the same numbers (`NoisyRecovery` 0.00521144, `structure_builder` worst rotation 0.0466 deg / centre 0.0134 / rms 0.6565, 276 corrupted tracks filtered 276, `RansacRecoversPoseWithOutliers` 72 iterations / 186 inliers, `RansacWithOutliers` 122 inliers).
    - **Linux values changed where a fixture switched from `std::` distributions to `portable_rng`**, by design: that is the fix (the old Linux values were not reproducible anywhere else). Concretely, `AbsolutePose.RansacWithOutliers` went from `inliers=124 iters=50` to `inliers=122 iters=50`, `TwoView.RansacRecoversPoseWithOutliers` from `86` to `72` iterations, `NoisyRecovery` from 0.00495362 to 0.00521144, and `StructureBuilder` from 0.0624 deg / 0.0170 / rms 0.6616 / 279 corrupt tracks to 0.0466 deg / 0.0134 / rms 0.6565 / 276. Every bound still holds on both platforms with margin (recall/precision remain 1.0; the rotation bound is 0.1 deg against 0.0466). Where a fixture already drew through `portable_rng` and only the argument order was fixed, the printed values are unchanged (`AbsolutePose.RefinementImprovesNoisyPose` before=0.517453, `Triangulation.*`). No bound was loosened; the touched suites run 79 tests, all passing on both platforms, and both full suites are 763/763.
- **The texture gain solve is a robust fit, not plain least squares (same run).** `BuildTextureEndToEnd` requires the mosaic page and the disabled page — identical view assignment, gains only — to agree within 1.0. On the `seq` fixture (one albedo field, no exposure differences) the plain normal equations returned gains 3% off 1.0 (0.969–1.032) and made the mosaic page disagree with the photographs *more* than the uncorrected page did: the gap measured 1.07 against the 1.0 bound. The equations are mostly "these two views agree", but a minority are dominated by silhouettes, grazing views and surface-vs-photo parallax, and unit weights let those steer the fit. `solve_gains` now runs 8 fixed IRLS sweeps with a Huber weight (threshold 0.10 in log units, ~10% disagreement), pulling the seq gains to within a fraction of a percent of 1.0 (mosaic 4.69 vs disabled 4.33 on the M5; 4.64 vs 4.38 on the VM) while a genuinely darkened view still moves (`Bake.ColorCorrectionLevelsViews`: seam deviation 0.040 → 0.005). The sweep count is fixed rather than convergence-tested, so the result stays deterministic.
- **`measure_texture` sampled texels with `std::uniform_int_distribution` (same run).** That distribution is specified only by its output range, so libc++ and libstdc++ selected different texels from the same seed and the two platforms' coverage/consistency statistics were not comparable. It now uses `rng::index_below`, as every other sampler does.

- **Timing budgets** were widened for the slower 4-core VM (ortho 5 → 30 s, Poisson 60 → 120 s, TGV → 60 s). Each one is a wall-clock guard, not a performance target.
- **Shader compile memory:** `glslc` is held to one job at a time, because the large kernels peaked above 5 GB each.
- **Bugs found by the port:**
  - `tvl1_common.glsl` included itself recursively, so the TV-L1 shaders had never compiled. That likely explains the runaway `glslc` memory and possibly the M1 crashes.
  - The GeoTIFF stripped writer let libtiff's in-place predictor corrupt the caller's raster.
- **TV-L1 GPU declines software devices:** `tv_l1_fusion_gpu_supported()` is false on a CPU rasteriser (llvmpipe, lavapipe, SwiftShader, softpipe, swrast) even though the layer itself is available. The dual kernel packs the Chambolle–Pock dual field as fp16 (`packHalf2x16`), and Mesa's LLVM backend *aborts the process* compiling that pattern ("Cannot select: ... anyext from i16") rather than returning a `VkResult`, so `with_fallback` cannot catch it. The decline therefore happens before any tvl1 buffer, kernel or pipeline exists: `gpu::failure_count()` is untouched and the CPU solver returns its own field bit for bit. `tvl1_dual.comp` needs no 16-bit storage extension (`packHalf2x16` is core GLSL) and all accumulations stay fp32; the packing only halves the dual stream. `tv_l1_fusion_gpu_fp16_available(Context&)` exposes the per-context capability, and `TvFusionGpu.HardwareDeclaresFp16` probes it.
- **Test exclusions: none.** `PoissonGpu.*` and `TvFusionGpu.*` are both registered. `TvFusionGpu.*` runs everywhere: the arithmetic/agreement cases take the CPU-fallback path on a software device, and the throughput, fp16 and device-accuracy cases skip there.
- **TV-L1 GPU field drift (WP-10.1b), fixed.** The first hardware run on M1 measured a mean field difference against the CPU solver of **0.0505** against the 0.02 bound (200 iterations). Cause: a "frozen voxel" culling optimisation skipped whole x-blocks whose voxels were unmeasured with a constant 3x3x3 neighbourhood, on the claim that such a voxel is a fixed point. It is only a fixed point while its neighbours stay constant — a change two voxels away reaches it within a few iterations, and a culled voxel then never moved, so the GPU field drifted from the CPU's in the unmeasured region. The fix dispatches every x-block and asserts nothing about individual voxels.
  - After the fix, M1: field mean |diff| **6.3e-05**, max **1.3e-03**, every accuracy test passing.
  - After the fix, Apple M5 (`TvFusionGpu.*`, 11/11 pass): `[tv gpu agreement]` field mean |diff| **6.152e-05**, max **1.333e-03**; sphere level set median **0.055** / p95 **0.214** voxel on both paths (362/400 rays supported); end-to-end `BuildModel` sphere mesh median 0.157 / p90 0.415 voxels with identical faces and boundary-edge count to the CPU.
  - Throughput with every block resident: 96^3, 8 bins, 300 iterations — GPU **0.100 s** vs CPU **0.496 s** (**4.96x**); 128^3, 16 bins — GPU **0.306 s** vs CPU **1.555 s** (**5.08x**); the end-to-end 192^3 fusion runs in 0.30 s against the CPU's 0.94 s. The kernels are memory-bound and the culled blocks were a small share of the working set, so removing the culling cost little.
  - A related indexing defect surfaced on the same run: the block list stored flattened `row * x_blocks + block` ids while both kernels read the entry as a row index (`index = row * nx + x`). The two agree only when `x_blocks == 1` (`nx <= 128`), which is why every sphere/unit case passed; the 192^3 end-to-end grid has `x_blocks == 2` and the kernel read/wrote past the buffer, so Metal raised a GPU address fault and the device was lost. With nothing culled any more the list is the identity over rows.

## M29 — Windows build and installer

### Windows build (M29 WP-29.1 first run)

Built natively on the owner's Windows 11 machine (Ryzen 5 5500U, 6C/12T, 8 GB)
with **clang-cl 19.1.5 from the Visual Studio 2022 17.14 LLVM component + LLVM
libomp, MSVC ABI**, Ninja, `-j4`, `ALPHASHAPE_WARNINGS_AS_ERRORS=ON`. Full
toolchain versions and commands are in `docs/plan/WINDOWS_TOOLCHAIN.md`.

- **Build: zero warnings, zero errors.** The full warning set (`-Wall -Wextra
  -Wpedantic -Wshadow -Wold-style-cast -Wconversion -Wsign-conversion
  -Wdouble-promotion -Wformat=2`, as `-Werror`) compiles every in-tree target.
- **Suite: 710 passed, 50 skipped, 1 disabled, 0 failed in 12.9 minutes** (single
  process, `OMP_NUM_THREADS=4`). The 50 skips are exactly the GPU suites —
  `ALPHASHAPE_GPU=OFF` in this WP, because `alphashape_vulkan.cmake` has no
  Windows `glslc.exe` branch yet (WP-29.2). `PatchMatchGpu.*`, `PoissonGpu.*`
  and `TvFusionGpu.*` skip with "GPU support disabled at build time". The one
  disabled test is `BuildDemPipeline.DISABLED_DepthMapDiagnostic`, which is
  disabled on every platform by design.
- **`Platform.*`: 10/10 pass** — temp directory, 10 000 unique temp paths, a
  dynamic-library symbol lookup and a missing-library error, move semantics on
  the handle, console tty detection, child-process capture (output, exit code,
  large output without deadlock, missing executable), and the environment
  round trip.
- **`alphashape-cli --list-tasks`** runs and lists the registry.
- **Three first-run defects, all portability bugs, all fixed:**
  1. **`ceres` had no sparse backend.** vcpkg's default `ceres` is built with
     `EIGENSPARSE=OFF` and `SUITESPARSE=OFF`, so `sparse_linear_algebra_library_type`
     is `NO_SPARSE` and `ceres::Solve` *terminates the process* on the default
     `SPARSE_SCHUR` linear solver: 23 tests in `BundleAdjustment.*`,
     `StructureBuilder.*`, `AlignCameras*`, `OptimizeCameras*` and
     `FullPipelineDenseNoWorseThanSfm` failed that way. Fixed by installing
     `ceres[eigensparse]` (which turns `EIGENSPARSE` on and pulls METIS). The
     manifest in WP-29.2 must carry that feature explicitly — the default port
     does not.
  2. **Two tests removed files while still holding an `ifstream`.**
     `ExportDem.WorldFileTextWhenEnabled` and `ExportOrthomosaic.WritesGeoTiff`
     read a `.tfw` and then deleted it. POSIX unlinks an open file; Windows
     fails with "the file is being used by another process". Both now close the
     stream before removing.
  3. **`read_image(fs::path)` in `test_build_texture.cpp`.** libc++ and libstdc++
     give `std::filesystem::path` an implicit conversion to the native string
     type; MSVC's does not. Made the `.string()` conversion explicit. (The test
     still passes on macOS and Linux.)
- **Two flag spellings differ under clang-cl** and are handled in
  `cmake/alphashape_platform.cmake`, not per-file: `-ffp-contract=off` must be
  `/clang:-ffp-contract=off` (the driver rejects the bare form, and `-Xclang`
  does not survive clang-cl's parser), and every clang-style warning flag needs
  the `/clang:` prefix because a leading-dash `-Wall` is MSVC `/Wall` (every
  warning, including `-Wc++98-compat`, which is fatal under `/WX` on C++20
  source). `_USE_MATH_DEFINES` is defined for the UCRT's hidden `M_PI`.
- **`-ffp-contract=off` is in effect**, verified with `clang-cl -###` (the flag
  appears in the cc1 command line). The MSVC `/fp:precise /fp:no-contract`
  fallback from M29 §4.1 was **not** needed: clang-cl + libomp configured,
  built and passed the suite on the first lane.
- **The Vulkan loader keeps its `DynamicLibrary` for the process lifetime.**
  The first version of the port released the module at the end of candidate
  probing, which crashed `ExportOrthomosaic.WritesGeoTiff` on Linux
  (`has_instance_extension` jumped into a freed module). Every Vulkan entry
  point is a code address inside the module, so the handle must outlive the
  function table; it is now held in `detail::Loader` and closed by RAII at exit.
- **The Windows lane is `ALPHASHAPE_GPU=OFF` and `ALPHASHAPE_BUILD_PYTHON=OFF`.**
  The GPU branch (`vulkan-1.dll` via `DynamicLibrary`, no baked ICD, `glslc.exe`
  from the SDK) and the `.pyd` build are WP-29.2.
- **Not yet exercised on Windows:** the GUI (not in this tree), the Python
  module, GPU parity (numbers above come from the M1 and the Linux VM), and the
  installer. `WP-29.3` owns numeric parity: the 710 passing tests include every
  accuracy bound unchanged — **no bound was widened for Windows**.

### Windows installer (M29 WP-29.7)

- **Unsigned.** There is no code-signing certificate, so SmartScreen shows its
  "unrecognised app" warning on first run of the installer and of
  `alphashape.exe`. `packaging/windows/README-smartscreen.md` says what that
  means and how to verify the download against the published SHA-256.
- **The GUI is a Windows-subsystem binary**, so a shortcut or Explorer launch
  opens no console window beside it. It is not silent: when a console started
  it, `main()` adopts that console (`AttachConsole(ATTACH_PARENT_PROCESS)` plus
  a `CONOUT$` reopen), so `--help`, `--version`, `--offscreen-smoke` and the log
  stay visible from a command prompt. A redirection handed to the process
  (`Start-Process -RedirectStandardOutput`, `prog > file`) is used as given
  rather than replaced with the console. The other platforms keep a
  console-subsystem executable.
- **The Python module is built against the runner's `actions/setup-python`
  3.12**, not against whatever interpreter vcpkg happens to provide: the
  packaging configure is given `-DPython3_ROOT_DIR=$env:pythonLocation`,
  `-DPython3_FIND_STRATEGY=LOCATION` and `-DPython3_FIND_REGISTRY=NEVER`, so the
  shipped `alphashape.cp312-win_amd64.pyd` is a python.org 3.12 build. A user
  needs CPython 3.12 to import it. `dist/PYTHON-ABI.txt` records the exact
  version, the packaging job fails if the configured version differs from the
  interpreter it was pointed at, and the smoke job installs that same minor
  before importing. A bundled standalone interpreter (so the module works with
  no Python installed at all) is a later improvement and is not in this WP.
- **No server or worker component.** The installer ships the GUI, the CLI and
  the Python module; the distributed worker is Phase 14.
- **No GPU path in the Windows build**, so the installer ships no Vulkan loader
  or ICD (WP-29.2).
- **Component selection is coarse:** deselecting the desktop app still installs
  the shared runtime, PROJ data and licences (the required `core` component),
  and no per-component record is kept, so a later installer cannot remember the
  previous selection. Uninstall removes everything that was staged.
- **PROJ ships `proj.db` but no grids.** vcpkg's `proj` port bundles the
  database and not the grid files, so the installer's grid set is empty and a
  transform that needs a geoid model fails offline with PROJ's "grid not found"
  rather than downloading (which is deliberate: `PROJ_NETWORK` is forced off).
  The size cap that would apply is 32 MiB per file and 64 MiB in total, smallest
  first, and the configure says which case it took. `ALPHASHAPE_PROJ_DATA` can be
  pointed at a full `proj-data` directory to supply them.

## M11 — Multi-instance containers and project format v2 (WP-11.1 – 11.4)

- **Every container is now persisted (WP-11.3).** Markers, marker groups, scale
  bars, camera groups, masks, shapes (features, layers, attributes, groups),
  trajectories, the panorama and tiled models are written to `doc.xml` v2 and
  read back; `ProjectV2.RoundTripsAllContainers` compares the reloaded chunk to
  the original with `Chunk::operator==`. WP-11.11 bound them to Python, so the
  containers and their views are available; the derived-product asset lists
  (`elevations`, `orthomosaics`, `models`, `point_clouds`, `depth_maps_sets`)
  keep their id/label view. Point-cloud and model groups remain the exception
  (see below).
- **`Document::kFormatVersion == 3`; v1 and v2 files are still read.** The
  writer emits only v3: `<document version="3">` with every chunk container, all
  assets of every kind, and bulk entries under `chunks/<chunk_id>/...`.
  `doc_xml.cpp` is a thin dispatcher: `version == 1` goes to `doc_xml_v1.cpp`
  (the pre-M11 layout, flat entry names, exactly as it read before the split),
  `version == 2` or `3` to `doc_xml_v2.cpp` (v3 changed only the depth-map
  sidecar's encoding, ADM1 -> ADM2, so the XML vocabulary is v2's and the codec
  keys off its own magic), and `> 3` or a missing version raises
  `ProjectIOError`. The bump exists so an OLDER build handed a v3 project fails
  with "project format version 3 is newer than this build supports" instead of
  the opaque "depth map file: bad header" its ADM2-less decoder would produce.
  Loading a v1 or v2 project and saving it writes v3
  (`ProjectV2.ReadsVersionOneAndResavesAsVersionTwo`,
  `ProjectV2.ReadsVersionTwoWithAdm1DepthMaps`) — one way only.
- **Deterministic writer.** Attributes and children are emitted in a fixed
  order with two-space indent and LF, so loading a project and re-saving it
  untouched reproduces the same archive byte for byte
  (`ProjectV2.UntouchedChunkResaveIsByteStable`). Containers are written only
  when non-empty (`ProjectV2.EmptyContainersAreOmitted`), and every binary
  entry is magic-tagged (`AKP1`, `AMT1`, `ATR2`, `ADM1`/`ADM2`, `APC1`,
  `AMS1`/`AMS2`, `AOL1`, `AMK1`, `ASH1`, `ATJ1`, `AFR1`, `ATM1`), so a decoder
  cannot be pointed at the wrong layout silently. Depth maps are written as
  `ADM2` (per-map alignment fingerprint and filter mode); `ADM1` is still read,
  its maps decode with fingerprint 0 ("unknown", so never reused) and filter
  mode "mild".
- **The reader is strict inside `<chunk>`.** An unknown *element* is an error (it
  catches writer/reader drift); unknown *attributes* are ignored, per §4.4. The
  same strictness applies to a v2 and a v3 document alike, since they share the
  reader.
- **`ReadReport` is the reader's diagnostic channel (WP-11.4).**
  `read_document(archive, ReadReport* = nullptr)` reports the version it read and
  the conditions it tolerated: an unknown attribute (every element's list is
  enumerated explicitly), a root-level element from a newer revision (inside
  `<chunk>` the same thing is an error), a `<frames>` element with no
  `frames.bin`, a `<panorama>` with no image, and an **absolute** frame path
  that no longer exists. Relative frame paths are not resolved here — that is
  `resolve_frame_paths` in WP-11.9, and doing it twice would duplicate the
  warning. Warnings cap at 256 entries so a pathologically repetitive document
  cannot grow the report without bound. `read_document` normalizes every
  non-`ProjectIOError` failure (a duplicate chunk id, an allocation failure) into
  `ProjectIOError`, so the caller has exactly one type to handle.
- **`write_document` writes the current version only (v3).** The `version`
  argument exists so callers can state what they expect; anything but
  `Document::kFormatVersion` raises rather than silently upgrading. v1 and v2
  are read-only formats.
- **v1 compatibility is verified against the writer that shipped.** The
  pre-M11 writer lives on in `tests/v1_writer.hpp` (test-only), and
  `tests/fixtures/v1_project.zip` (10 KB) is generated by
  `tests/make_v1_fixture.cpp`. `ProjectV2.V1FixtureBytesMatchTheGenerator`
  regenerates it in memory and compares byte for byte, so the checked-in file
  cannot drift from the builder; `LoadsV1Fixture` reads it, and
  `LoadsV1RichProject` does the same on a document this build produces. A
  v1 **M9** project (`LoadsV1M9Project`) is built from `data/aerial_truth_dem`;
  it writes the DEM and the depth maps directly rather than running the stereo
  pipeline, which takes minutes per image on the CI VM.
- **Fuzzing covers the archive, the XML and every sidecar (WP-11.4).**
  `ProjectV2.FuzzCorruptArchives` runs 10 000 deterministic cases (seed
  `0x5eed`, 2 000 under `ALPHASHAPE_SANITIZED_BUILD`) across six mutation
  families — truncation, `doc.xml` bit flips, random attribute values, a renamed
  sidecar, an oversized declared count, and payload bit flips — and requires
  every case to load or raise `ProjectIOError`; nothing else escapes and both
  outcomes must occur. The corpus adds ~13 s to the suite (14 s under ASan), so
  run it alone when timing the build.
- **Hardening the fuzzer drove (each is a real defect it found):**
  * `ZipArchive::parse` accepted a deflate entry whose declared uncompressed size
    was impossible for its compressed length and allocated that buffer before
    inflating. It now rejects anything above Deflate's 1032:1 bound
    (`ProjectV2.RejectsImpossibleDeclaredEntrySize`).
  * `parse_xml` recursed without a depth limit, so thousands of nested tags
    overflowed the stack. It stops at 64 levels.
  * `decode_mask` reserved `width * height` from a 17-byte header — terabytes for
    a hostile pair of dimensions. The claim is now bounded by the remaining
    bytes times the 255-pixel maximum run length.
  * `read_geotiff_info`/`read_geotiff_float` only rejected rasters above 4 TiB.
    A GeoTIFF's dimensions are fixed-width tags, so a tiny file could demand a
    multi-gigabyte allocation. The per-side limit is now 2^20, the payload limit
    4 GiB, and the declared geometry must be plausible for the file's size.
  * A duplicate chunk id reached the caller as `ValueError`; it is a malformed
    project, so `read_document` now reports `ProjectIOError`.
- **Single slots are now the ACTIVE asset (WP-11.2).** `point_cloud()`,
  `model()`, `model_textures()`, `elevation()`, `orthomosaic()` and
  `depth_maps()` keep their signatures and return the *active* asset of their
  kind. The non-const overloads lazily create and activate the first asset when
  the kind is empty, so `chunk.elevation() = dem` still works. Every producing
  task (BuildDepthMaps, BuildPointCloud, BuildModel, BuildDem,
  BuildOrthomosaic) now **appends** a new labelled asset instead of
  overwriting, and BuildTexture bakes into the active model's `textures`.
- **Multi-asset on disk (WP-11.3).** Every asset of every kind is written, each
  with its id, label, group, enabled flag and metadata, and exactly one carries
  `active="true"` per kind. Saving a chunk that holds several assets no longer
  drops the non-active ones. A v1 project, which stored only the active asset,
  still loads that one (`asset_id`/`asset_label` are honoured by the v1
  reader).
- **The v2 write path validates the containers it writes.** `write_v2` runs the
  shared sidecar validators (`validate_tie_points`, `validate_dense`,
  `validate_mesh`, `validate_model_textures`, `validate_products`) plus
  `validate_m11_containers` (masks, markers and their projections/groups, scale
  bars, camera groups, shapes and layers, trajectories, frames, tiled models,
  active ids, and cross-container id uniqueness) before emitting a byte, and the
  reader runs the same set after assembling a chunk. `Chunk::validate()` itself
  remains the broader advisory check (it also enforces `id < next_id()`).
- **`TiledModel` is opaque bytes.** The tiled-model builder and its SLPK/3D
  Tiles writer land in M21; until then the asset only carries a payload
  through unchanged.
- **A Chunk copy deep-clones asset payloads.** `AssetSlot::data` is a
  `shared_ptr`, so the implicit copy would alias payloads; `Chunk`'s copy
  constructor and assignment operator clone every asset (and the panorama
  image) instead. Undo snapshots and chunk duplication can therefore copy a
  chunk and mutate the copy freely. The cost is a full payload copy per
  snapshot — the same as the pre-M11 value-type members.

### Command layer (WP-11.5a)

- **The base layer and every command factory ship (WP-11.5a/b/c).**
  `AbstractCommand`, `StagedMutation`, `CommandTransaction`, `SpillBuffer`, the
  reworked `UndoStack` (macros, depth cap, memory policy) and all the chunk,
  marker, scale-bar, group, camera, asset and CRS factories in
  `model_commands.cpp` are complete and tested.
- **Asset commands never copy a payload.** `AssetSlot::data` is a `shared_ptr`,
  so the fingerprint of every asset command is *move*, not copy: `AddAsset`
  moves the payload into the slot it creates; `RemoveAsset` keeps the displaced
  slot whole (same pointer) and puts it back on revert. A command takes its
  payload back out of the slot on revert so that a later redo re-installs the
  identical bytes rather than a moved-from default.
- **Removing a large asset spills it (§4.7).** `RemoveAssetCommand` retains the
  displaced slot through `SlotHolder`: in RAM at or below
  `kUndoAssetSpillBytes` (64 MiB), encoded through the same sidecar encoder the
  project writer uses and written to `UndoStack::cache_dir()` above it. With a
  payload above the cap and no cache directory the command reports
  `is_memory_bounded() == false` *before* touching the document, so
  `UndoStack::execute` refuses it with `Error("command too large for the undo
  history")` and the caller re-runs instead of undoing. Spill files are
  `undo-model-<pid>-<n>.bin` in the cache directory and are deleted when the
  command dies (`Stack::clear()`, undo-depth eviction, stack destruction).
- **`AddAsset` can land complete or empty.** The `(kind, chunk, label)` overload
  adds an empty, active slot for a caller that fills it immediately; the typed
  overloads (point cloud, model, depth maps, elevation, orthomosaic, tiled
  model, panorama) carry the payload a task returned and complete the slot
  inside `apply`, which is the §4.7 "a task does not push itself; the caller
  wraps its result" shape.
- **Panorama is not vector-shaped.** It is a single optional slot with no active
  id, so `AssetKind::Panorama` is served by `PanoramaCommand` (add / rename /
  remove) and `make_set_active_asset_command(AssetKind::Panorama, …)` throws
  `ValueError`. Typed `AddAsset` refuses a second panorama; `RemoveAsset` carries
  the panorama id and goes through the same `SlotHolder` spill policy as the
  vector kinds.
- **`make_set_chunk_crs_command` takes `CRS`, not `crs::CoordinateSystem`.**
  The plan's §4.7 signature is written against `crs::CoordinateSystem`, which
  does not exist until M12 WP-12.11. The command, the undo wiring and the
  `Chunk::crs()` round-trip ship now over the existing `CRS` descriptor (WKT +
  EPSG); M12 only has to widen the argument type and re-point the factory.
  `validate` refuses a CRS with neither WKT nor a non-negative EPSG code.
- **Staging is container-scoped, not a whole-chunk copy.** A `Chunk` copy
  deep-clones every asset payload, so a marker edit would copy every DEM and
  model twice. `ChunkContainersCommand` snapshots only markers, marker groups,
  scale bars, camera groups, cameras and the id counter; chunk-level commands
  snapshot the chunk vector (shared pointers, no payload copies) and the two
  counters. Commands outside those sets must add their container to
  `ChunkSnapshot` — undo correctness depends on it.
- **Chunk-level ids step backwards on undo.** `AddChunk`/`DuplicateChunk`
  restore `Workspace::next_chunk_id()` and `Chunk::allocate_id()` restores the
  chunk counter on revert, so a redo reuses the same ids. That is what keeps a
  redo id-stable, but it means an id handed out by an undone command can be
  handed out again: code must not cache ids across an undo.
- **Chunk removal keeps one chunk.** Removing the last chunk of a workspace
  throws `ValueError` rather than leaving a chunk-less document (the v2 writer
  and `Chunk::validate()` assume at least one).
- **Group commands cover marker and camera groups only.** `GroupKind` declares
  `PointCloud` and `Model`, but `Chunk` has no `point_cloud_groups()` /
  `model_groups()` container (the plan's §4.2 aliases exist, the storage does
  not), so those two kinds throw `ValueError`. The containers never landed, so
  there are no `addPointCloudGroup`/`addModelGroup` bindings either.
- **`Camera::selected` is persisted, but only when true.** WP-11.8 writes the
  flag as the optional `selected` attribute on a `<camera>` element (absent
  means false, so an unselected camera adds no bytes) and the reader restores
  it. The other two WP-11.5b camera fields remain unsaved: `group` is a
  camera-group membership that no container stores on the camera, and
  `mask_id` belongs to the mask milestone.
- **`AppendDocument` copies the chunks and drops the source path.** Chunk ids
  are offset by the target's `next_chunk_id()` and chunk-local ids are
  preserved (§4.8), but the `source_path` argument is currently only used in
  error messages and command labels. Recording it in `Workspace::meta` (as the
  plan sketches) is not implemented; `AppendProject` (WP-11.6) does not record
  it either.
- **`DuplicateChunk` now REMAPS ids (WP-11.6 replaced the verbatim copy).**
  The 11.5b command used to keep the source's chunk-local ids and `next_id()`;
  it now routes through `core/chunk_ops.hpp`'s `duplicate_chunk`, so a copy can
  be merged with its source without an id collision and every internal reference
  (camera -> sensor, marker -> group, mask/depth map/orthomosaic label ->
  camera, model -> source asset, tie-point camera ids) points at the copy's own
  objects. `Undo.DuplicateChunk` and `ChunkOps.DuplicateIsUndoable` pin both the
  remapping and the exact undo/redo state.
- **Marker projections are normalised on add, not rejected.** A caller-built
  `Marker` may arrive with projections out of camera order (a GUI appends the
  one just clicked); `make_add_marker_command` sorts them into place. A
  repeated camera or a non-finite pixel is an error and nothing is staged.
- **The spill policy is `SpillBuffer`, wired into the asset commands.**
  Payloads above `kUndoAssetSpillBytes` = 64 MiB go to the cache directory;
  without a cache directory the command reports itself unbounded and
  `UndoStack::execute` refuses it with `Error("command too large for the undo
  history")`. `UndoStack::set_cache_dir` is the plumbing the caller feeds
  (`<base>.files/cache`, §4.9), and the project layout (11.9) computes it.
- **`SpillBuffer` handles `Image` only.** That is the one payload with a
  self-describing byte layout available today (panorama assets are the `> 64
  MiB` case in practice). Point-cloud, mesh and depth-map payloads are not
  spillable yet; an asset command that replaced one above the cap reports
  itself unbounded. Generalising the buffer is part of 11.5c.
- **The depth cap drops history silently except at the wall.**
  `kMaxUndoDepth == 100`; dropped entries are counted (`dropped_count()`) and
  `undo_label()` appends `" (older steps dropped)"` **only** on the oldest
  retained step, which is where the user would first notice. There is no
  prompt and no "cannot undo further" dialog — the stack simply has nothing
  beneath it.
- **`dump_undo_stack` is a text aid, not a serializer.** `command_json.*` is
  debug-only (tests and crash reports); the name follows the plan's vocabulary
  but the output is the human-readable form, not JSON, and nothing parses it
  back.
- **Undo/redo is refused while a macro is open.** `begin_macro` applies its
  children immediately (that is what makes a macro usable in a UI event
  handler), so an undo mid-macro would have to reverse half a group. Rather
  than that, `undo()`/`redo()` throw `Error`. An unclosed macro is closed by
  the `UndoStack` destructor, innermost first, so no applied edit is left off
  the stack.
- **`StagedMutation` rolls back `commit()` failures, not `validate()`/
  `stage()` ones.** Both are required to be non-mutating, so a throw there
  leaves the document untouched by construction. A `commit()` that throws is
  restored from the staged snapshot and the error propagates;
  `CommandTransaction::apply` likewise reverts the children already applied
  before rethrowing.


### Chunk operations (WP-11.6)

- **`chunk_ops` lives in core, not algorithms.** The undo command layer needs
  the same id remapping, and core must not depend on algorithms, so
  `src/common/core/chunk_ops.{hpp,cpp}` owns `duplicate_chunk`, `append_chunk`,
  `crs_compatible` and `merge_chunks`. The task adapters under
  `common/algorithm/chunk/` are thin parameter/progress/registration wrappers.
- **Three id namespaces, not one.** Camera ids and frame ids are independent
  counters; every other object (markers, groups, scale bars, shapes,
  trajectories, assets, masks keyed by camera) draws from
  `Chunk::allocate_id()`. A copy remaps cameras and frames into the
  destination's `max(id) + 1` range and takes fresh chunk-local ids for
  everything else, so appending to the end keeps each container sorted.
- **A chunk with no sensors keeps `camera.sensor_id` verbatim.** The remap
  throws when a camera references a sensor the source does not have *and* the
  source has sensors at all. A sensor-less chunk (a bare test fixture, or an
  import that never resolved EXIF) has nothing to translate, so the field is
  carried through exactly as a `Chunk` copy would; otherwise the WP-11.5b
  `Undo.DuplicateChunk` fixture, which builds cameras without sensors, broke.
- **Sensor dedup is exact-identity only.** `(type, width, height,
  pixel_size_um, focal_length_mm, make, model, serial, calibration)`; `label`
  and `fixed_params` are presentation and are deliberately excluded. Two
  sensors that differ only in their fixed-parameter set therefore stay two
  sensors, which is the conservative direction the plan's risk note asks for.
- **Merged regions are the union of the sources' boxes; everything else comes
  from the first source.** CRS, transform and metadata are the first source's;
  camera poses are copied untouched, so a camera centre is preserved to
  bit-exact equality (the test allows 1e-12).
- **`AppendProject` preserves chunk-local ids and offsets only chunk ids.**
  Incoming chunk ids land at `destination.next_chunk_id() + source id`, which
  makes them collision-free with everything the destination has ever allocated
  (also across `Document::save(path, chunks)`).
- **`Document::save(path, chunks)` writes a v2 file holding only the selected
  chunks, with the source's `next_id` unchanged.** The chunk objects are shared
  with the in-memory document, not copied, and the active chunk falls back to
  the first kept chunk when the selection excludes it. The writer still runs
  its full container validation, so a subset save fails on the same defects a
  full save would.
- **`AppendProject`'s `append_doc` only fills gaps.** The source's global CRS
  is taken when this document has none, and each source metadata key is
  adopted only when this document does not already set it; nothing is ever
  overwritten.
- **`MergeChunks` with an empty `chunk_ids` merges the whole workspace** and
  refuses fewer than two chunks; a single-chunk "merge" is an error, not a
  copy, so a mis-bound parameter is never silent.

### Chunk alignment (WP-11.7, `AlignChunks`)

- **Marker-based and reference-based only.** `method="markers"` matches markers
  by exact `label` and needs each one's *estimated* `position` in its own chunk;
  `method="reference"` requires both chunks to be georeferenced in the same CRS
  and records the identity placement. Point-cloud-based alignment (AL-16 in
  full) is covered by `method="points"` on tie points; there is no ICP or
  dense nearest-neighbour path here.
- **The similarity is Umeyama, reused not re-implemented.**
  `sfm::estimate_similarity_ransac(src, dst, threshold, 0x5eed)` from
  `algorithm/sfm/similarity.*` — the same solver `Georeference` and
  `AlignCameras` use. `src` is the ACTIVE chunk's marker positions, `dst` the
  REFERENCE chunk's, so the fit maps the active chunk into the reference frame.
- **Threshold, floor and gate.** The RANSAC inlier band is `3 x median sigma`
  over each pair's mean position sigma (from `Marker::position_covariance`,
  largest eigen-axis), floored at 0.01 m because zero covariances are common and
  a zero band would reject every point. `accuracy_m = 0` sets the residual gate
  to that same band; a positive value overrides the gate but not the band.
- **Camera poses carry the scale.** A similarity is not rigid, so the chunk's
  poses become `pose . S^-1` with `S = [sR | t]`; `A = pose[:3,:3]` is therefore
  `R/s`, and anything computing a camera centre must use `-A^-1 b`, not
  `-A^T b`. `Camera.center` in the Python bindings and the tests were updated
  for this; a caller-side helper that assumes orthonormality will be wrong by
  the scale factor after an alignment.
- **What moves:** camera poses, triangulated track points, marker positions,
  shape vertices, trajectory positions, point-cloud points and normals, mesh
  vertices, the region (axis-aligned bound of the mapped box corners), the
  chunk transform (`T' = T . S`) and the chunk CRS. Depth maps, orthomosaics,
  elevations and texture pages stay in the old frame: they are products of the
  pre-alignment geometry and rebuilding them is the honest fix. Mask and
  keypoint data are image-space and unaffected.
- **The edit is one command pair, not one command.** `make_align_chunks_command`
  installs the geometry, `make_set_chunk_meta_command` writes the reference
  chunk's record; the task wraps both in a `CommandTransaction`. Callers that
  want undo must keep the transaction (or use the same factories). The
  command-based record keys are `AlignChunks/<other chunk id>/matrix` in BOTH
  chunks (active → reference similarity, reference → its inverse), 16
  space-separated doubles, 17 significant digits, row-major. They are results,
  not task parameters, so `test_parity.py`'s drift check counts only
  two-segment `"<Task>/<param>"` keys.
- **Undo retention is unbounded for large payloads.** `payload_bytes()` reports
  the snapshotted point-cloud and mesh payloads, but `AlignChunksCommand` does
  not spill: `SpillBuffer` handles `Image` only (see above), so an alignment of
  a chunk with a multi-hundred-MB cloud retains it in RAM between apply and
  revert. For very large chunks, run the task and then clear/redo rather than
  keeping the entry, until the buffer is generalised.
- **Degenerate cases are refusals, never partial edits.** Fewer than
  `max(3, min_common_markers)` matched markers, a collinear set (Umeyama's own
  second/first singular value test, `> 1e-6`), a non-positive fitted scale, or
  an inlier RMS above the gate all throw before the document is touched. A
  block of exactly three markers cannot be outlier-checked: RANSAC falls back to
  the plain fit and the RMS gate is what rejects it.
- **`reference_chunk_id` defaults to the first other chunk.** That is
  convenient for scripts and unambiguous for two chunks; a three-chunk
  workspace should pass the id. Aligning a chunk onto itself is an error.
- **`Document.align_chunks` has no Python undo entry.** It runs the task
  directly, and like every other task it discards the undo history rather than
  pushing one; `Document.undo`/`redo` cover the command-backed setters
  (WP-11.11). The undo entry exists on the C++ side only.
## M11 — Project layouts: .psz, relative paths, cache, lock (WP-11.9)

- **A `.psz` is read fully into memory.** It is one zip with the same entries
  `project.zip` carries; there is no streaming reader, so the peak cost is the
  archive size plus the decoded document. That is the same bound the in-memory
  `ZipArchive` already imposes on the directory form, but a very large
  single-file project is bounded by RAM rather than by the file.
- **Relative frame paths are resolved only when the file is present.** A
  relative path whose photo is missing stays exactly as written (a warning
  names the resolved location) so an unresolved project still round-trips
  byte-stably; a path that cannot be made relative (another drive/root) stays
  absolute. `Project/AbsolutePaths` records the writer's choice.
- **The cache is per project, not shared.** `<base>.files/cache` holds undo
  spill files and the GeoTIFF codec scratch files and is removed when the last
  `Document` for that path is destroyed. A second engine process working on the
  same project cannot reuse it (the writer lock is what prevents that).
- **The writer lock is advisory.** It is taken by the GUI's project open and
  by explicit `ProjectLock::acquire`; read-only and library consumers do not
  take it, exactly as before. A lock from another host is only considered
  stale once it is older than 24 h (configurable), because its pid cannot be
  checked locally; a lock on this host whose pid is gone is broken at once.

### M11 — close-out

M11 is complete and green; the following are the knowingly partial parts.

- **The project archive is streamed, not held whole.** The writer streams each
  entry straight to disk and the reader parses only the central directory and
  inflates one entry at a time, so a save or load never holds the whole archive
  in RAM. A dense product (depth-map set, point cloud or mesh) whose encoded
  size reaches 256 MiB is written to a scratch file and streamed into the
  archive, and extracted the same way on load, so it is never held as a second
  full-size copy beside the product itself; smaller products take the in-memory
  path. The container is not size-limited: the writer emits Zip64 (PKWARE
  APPNOTE 4.5.3) when an entry, the central directory or the entry count
  overflows the classic 32/16-bit fields, and the reader accepts both layouts,
  so a project with depth maps past 4 GiB saves and loads. The zlib calls are
  chunked, so a single entry larger than 4 GiB compresses and decompresses
  correctly.
- **Shapes are stored in our own container, not a GIS file.** Features, layers
  and groups live in the chunk sidecar with the other containers; there is no
  GeoPackage export yet, so vector data cannot be handed to GIS tools without
  an exporter in a later milestone.
- **Tiled-model payloads are still opaque bytes** (see above): M11 persists
  them, but the builder and a scene-format writer are later work.
- **Multiframe camera layouts are absent.** A `Camera` references one sensor and
  a `Frame` names one camera, so a rig that produces several frames per camera
  position (or several sensors rigidly attached) has no representation.
- **Chunk alignment has no dense point-cloud path.** `AlignChunks` accepts
  `method="markers"`, `"reference"` and `"points"` (tie-point based); ICP or
  nearest-neighbour alignment of dense clouds is not implemented.
- **The job database is SQLite when the configure found it, and a JSON-lines
  file otherwise.** The fallback is single-process (the project lock is what
  keeps a second writer out); only the SQLite backend is safe across processes.
- **Python: `Chunk.addPointCloudGroup` / `addModelGroup` are not bound.**
  `GroupKind` declares those two kinds, but `Chunk` has no point-cloud or model
  group container to put them in, so the factories throw.
- **`Chunk.enabled` is chunk metadata, not a field.** It is the meta key
  `"enabled"` (`"true"`/`"false"`, default true), so it persists with the
  free-form metadata and a meta edit is what changes it.
- **Flattening across depth-map sets is untested.** `Chunk.depth_maps` returns
  every map from every set; the only test that exercises it has a single set,
  so the two-or-more-set case is not covered.

## M12 — Coordinate systems (PROJ)

M12 is complete. WP-12.1 added PROJ discovery and the data layout, WP-12.2
`crs::CoordinateSystem` and the 48-entry built-in list, WP-12.3
`crs::CrsTransform` (axis-normalised, ballpark refused by default, per-thread
pipelines), WP-12.4 datum-transformation selection and pinning
(`available_transformations()`, `with_transformation()`, and a named "install
proj-data" error for a missing grid), WP-12.5 geoids and vertical datums,
WP-12.6 ECEF-anchored local frames, then reference conversion, the CRS
migration of surface frames, DEM and ortho output (the legacy `geo::Projection`
was deleted), raster reprojection (WP-12.9), GeoTIFF GeoKeys (WP-12.10), the
Python `CoordinateSystem`/`chunk.crs` surface (WP-12.11), and this documentation
close-out (WP-12.12). The engine guide is
[`docs/crs-guide.md`](docs/crs-guide.md).

### WP-12.2 — `CoordinateSystem` and the built-in list

- **The built-in list is 48 codes, and §4.6's prose enumerates 56.** The plan's
  own acceptance is "exactly 48", so the list is exactly 48 and keeps every
  named category, trimming the NAD83 / UTM 11N–19N range to its endpoints and
  middle (26911, 26914, 26919) and leaving Tokyo (4301) and Pulkovo 1942
  (4284) to `from_epsg`. Nothing is unreachable: `from_epsg` is not limited to
  the list, only `builtin_crs_list()` and the Python `listBuiltinCRS` are.
- **Names come from PROJ, so the list renames itself.** EPSG:3006 is
  "SWEREF99 TM" in PROJ 9.4 (Ubuntu 24.04) and "ETRS89-SWE [SWEREF 99 TM]" in
  9.9 (Homebrew); EPSG:3035 is "ETRS89 / LAEA Europe" in 9.4 and
  "ETRS89-extended / LAEA Europe" in 9.9. The test asserts each name against
  `proj_get_name` on the machine it runs on, and the golden WKT fixture stores
  names stripped, so one fixture serves both PROJ versions.
- **`operator==` is string identity, not semantics.** It compares the local
  flag, the vertical component and then the authority name/code pair (or the
  canonical WKT when there is no code). Two different spellings of the same CRS
  — EPSG:32633 against `+proj=utm +zone=33 +datum=WGS84` — compare unequal;
  `is_equivalent_to()` is the semantic check and asks PROJ.
- **A stored WKT is re-parsed on every operation.** `CoordinateSystem` holds no
  `PJ*`: each `to_wkt`/`to_proj4`/`is_equivalent_to` builds one on the calling
  thread's context and destroys it. That keeps copies thread-safe and cheap, at
  one `proj_create` parse (~10 µs) per call. `CrsTransform` (WP-12.3) is where
  a long-lived object is the right shape: it parses the two CRSs once per
  thread and keeps the resulting pipeline.
- **WKT2:2019 output is informational between PROJ releases, not stable.** The
  same code renders differently across data releases (ensemble members, datum
  names, `ANCHOREPOCH`, optional `ID[]` blocks), so a stored WKT string is a
  lower-fidelity identity than the authority code. Projects keep both, and
  reading prefers the code; a project written by one PROJ version and read by
  another therefore lands on the same CRS, not the same bytes.
- **`CRS` is still the project DTO.** `Chunk::crs()`/`Document::global_crs()`
  keep returning the deprecated `{wkt, epsg}` pair so the doc.xml readers and
  writers did not have to change in this WP; `Chunk::coordinate_system()` and
  `Document::global_coordinate_system()` are the engine view, and setting one
  keeps the other in step. M13 removes the DTO. The conversions are declared
  unconditionally and throw in a `-DALPHASHAPE_USE_PROJ=OFF` build rather than
  being hidden behind a macro, because a class whose member set depended on a
  compile definition would be a different type per translation unit.
- **`from_name` is first-match, and "WGS 84" is ambiguous.** PROJ gives
  EPSG:4326, 4979 and 4978 the same name, so `from_name("WGS 84")` returns
  EPSG:4326 (the geographic 2D CRS everyone means) and the other two are
  reachable only by code. `builtin_crs_list()` is ordered so that this is a
  documented rule, not an accident of the table.
- **PROJ is not idempotent across `from_wkt` for every CRS.** EPSG:3857 loses
  its `ENSEMBLE` (re-parsed as a `DATUM`) and its `CONVERSION` name on the first
  re-parse, so `to_wkt()` after one `from_wkt()` is not byte-identical to the
  original authority rendering; the second generation is a fixed point, which
  is what `Crs.WktRoundTrip` asserts. Identity is preserved either way: the
  authority code, the name and PROJ equivalence all survive.
- **`from_wkt` does not preserve the input text.** It parses, then stores the
  canonical WKT2:2019 rendering, so `to_wkt()` after `from_wkt()` returns
  PROJ's normalised form rather than the caller's bytes. Equivalence (not string
  equality) is the contract for WKT round-trips.
- **A PROJ string that names a coordinate operation is rejected.**
  `from_proj` appends `+type=crs` when absent; a string that still does not
  describe a CRS (an invalid zone, a bare pipeline) throws `ValueError` rather
  than producing an object that fails later and further away.

- **PROJ data ships as a curated subset in the packaged builds.** The CRS engine
  reads `proj.db` and the geoid/NTv2 grids from a data directory it resolves at
  startup. An AppImage or macOS bundle now carries its own copy; a source build
  uses the installed package (Homebrew `share/proj`, Ubuntu `/usr/share/proj`)
  or `tools/proj-data/` from `tools/stage_proj_data.sh`. The packaged subset is
  `proj.db`, `proj.ini`, the licence/attribution text, every PROJJSON TIN grid
  and a bounded set of raster grids (about 29 MB in the macOS bundle): one
  EGM96 variant (GeoTIFF or GTX, whichever the source package carries) and,
  when the source has it, one continental datum-shift grid always ship, and the
  macOS packager then takes regional grids smallest first until a byte budget
  is spent. EGM2008 (77 MB) and the large national grids are therefore not in
  that archive; a transformation that needs one of them fails offline with
  PROJ's "File not found" unless `ALPHASHAPE_PROJ_DATA` points at a full
  `proj-data` directory, which always outranks the bundled copy. Download the
  grid from `cdn.proj.org` into that directory, e.g.
  `us_nga_egm08_25.tif` for EGM2008. Note that the macOS subset is
  budget-driven (16 MB of grids), not Ubuntu's hand-picked ~8 MB `proj-data`
  set, so the two are not equivalent.
- **Network access is off.** `proj_context_initialize()` forces
  `PROJ_NETWORK=OFF` and every thread context has network access and grid
  caching disabled. A transformation that needs an uninstalled grid fails with
  PROJ's "File not found or invalid"; it never downloads one. This is the
  intended determinism trade-off (§4.1, §7), but it means a user cannot obtain
  a missing grid automatically.
- **One `PJ_CONTEXT` per thread.** `crs::thread_context()` is created on first
  use and destroyed at thread exit. PROJ documents one context per thread;
  sharing one across threads is not supported and is not done here. Code that
  spawns short-lived threads pays one context creation per thread.
- **Data-directory discovery is advisory, not fatal.** A `ALPHASHAPE_PROJ_DATA`
  that does not contain `proj.db` is logged and skipped rather than raising, so
  a stale environment variable cannot break startup; the consequence is that
  the process quietly falls through to a later search step (or to PROJ's own
  search) and may use a different data version than the caller intended.
  `crs::describe_environment()` names the directory that was actually chosen.
- **Version floor is 9.3, discovered at configure time only.** The CMake check
  rejects an older PROJ, but a binary run against a different `libproj` found
  at runtime (e.g. a relocated dylib) is not re-checked. `Crs.ProjVersionAtLeast9_3`
  asserts the runtime version of the linked library in the test suite.
- **`-DALPHASHAPE_USE_PROJ=OFF` is the fallback configuration.** It builds the
  legacy stub and the `Crs.*` tests are not compiled at all (rather than
  skipped), so a fallback build reports a smaller test count by design.

### WP-12.3 — the transform engine

- **A `CrsTransform` holds no `PJ*`; each thread caches its own pipeline in a
  thread-local registry.** PROJ operations are bound to the `PJ_CONTEXT` that
  created them and one context per thread is the documented rule, so the
  pipeline cannot be shared. It is created on the calling thread's first use
  and released either when that thread drops the transform or when the thread
  exits — always before the thread's `PJ_CONTEXT` is destroyed (the registry's
  constructor forces `thread_context()` to exist first, and thread-local
  destructors run in reverse construction order). `create()` builds the calling
  thread's pipeline eagerly so a broken or unavailable transform fails there,
  not inside a task.
- **The registry is keyed by the transform's address and validated by a
  `weak_ptr`.** A destroyed transform leaves its slot behind until the thread
  next looks at that address; the expired `weak_ptr` makes the thread free the
  old pipeline and rebuild rather than run a stale one, which
  `Crs.DestroyedTransformDoesNotPoisonTheThreadCache` covers. Entries for
  transforms a thread never uses again stay until thread exit.
- **Axis order is normalised, never configurable.** Every `CrsPoint` is
  east/lon, north/lat, up, via `proj_normalize_for_visualization()`. A caller
  holding authority-order coordinates (EPSG:4326 lat,lon) must swap them;
  there is no "raw" mode. `Crs.AxisOrderIsEastNorthUp` and
  `Crs.ProjectedToGeographicIsAxisNormalised` pin both directions.
- **Ballpark is refused by default, and the refusal is not a heuristic.** PROJ
  marks an operation as a ballpark (`proj_coordoperation_has_ballpark_transformation`);
  `create()` throws when *no* non-ballpark operation exists for the CRS pair
  and `allow_ballpark` is false. The opening decision reads a partial-
  intersection candidate list (grid availability ignored); a pinned operation
  is judged by its own flag. "No non-ballpark operation exists" means a genuine
  ballpark alone — a datum with no published transformation to WGS 84 (WGS 84 ↔
  OSGB70), a custom `+ellps=` with no datum name. A pair whose real shifts are
  *area-limited* is accepted: PROJ's per-point pipeline applies them where they
  belong, so NAD 27 ↔ WGS 84, WGS 84 ↔ Amersfoort/RD New and NAD27 ↔ NAD83 are
  ordinary pairs even though no single operation covers both whole extents.
  (An earlier build refused those and, wrongly, WGS 84 ↔ EPSG:3035 as well: the
  strict listing asks an operation's area to contain both CRSs' extents, and
  EPSG:3035's extent is wider than the ETRS89 operation's. See the accuracy
  note below.) With `allow_ballpark` a true-ballpark transform reports
  `is_ballpark()` and an accuracy of -1 (PROJ states none).
- **A pair between aligned datums is no longer refused as a ballpark.** This
  *is* a change from before WP-12.4, and a deliberate one. Before, the pipeline
  was built with `AUTHORITY=<the first candidate's authority>`, so for WGS 84 ↔
  ETRS89, NZGD2000, GDA2020, SIRGAS 2000, NAD83(2011), OSGB36 or NTF PROJ built
  a `+proj=noop` and called it a ballpark, which `create()` then refused: the
  real EPSG operation for those pairs exists (a null shift, a Helmert or a grid
  shift), it was simply never asked for. The unpinned pipeline is now the bare
  one, so those 38 pairs are accepted without `allow_ballpark` and transform by
  the EPSG operation PROJ picks per point.
- **Accuracy is the pair's best non-ballpark candidate, not the pipeline's.**
  `accuracy_m()` is the smallest positive `proj_coordoperation_get_accuracy()`
  over the partial-intersection candidate list (or the pinned operation's own),
  -1 when PROJ states none for any of them (a UTM conversion states 0 m, which
  is not the "unknown" sentinel upstream, so 0 never wins). The listing is
  wider than PROJ's default strict one on purpose: a projection's extent can be
  larger than the shift that reaches it (EPSG:3035 against `ETRS89 to WGS 84
  (1)`), and the strict list would call that pair a ballpark. A per-point
  pipeline has no single operation to ask; `description()` shows what the
  pipeline actually is.
- **`preferred_operation` pins an identifier PROJ already lists; it does not
  search `proj.db`.** "EPSG:16033" is matched against each candidate's
  `AUTH:CODE` (case-insensitive, after stripping PROJ's computed wrappers, so
  "EPSG:1693" matches the listed "INVERSE(DERIVED_FROM(EPSG)):1693"). An
  anonymous candidate (PROJ's grid operations often carry no id) cannot be
  pinned, and an unknown id is a creation error rather than a silent fallback
  to the automatic choice. An unpinned transform is deliberately *not* "the
  first listed candidate": PROJ picks the operation per point, so an
  area-limited national operation (Amersfoort→WGS 84 over the Netherlands,
  OSGB36→ETRS89 over Great Britain, NAD83→WGS 84 over North America) applies
  only inside its area and a less accurate one takes over outside it. Pinning
  is how a caller overrides that for every point.
- **Out-of-domain detection relies on PROJ's per-point failure marker.** A
  single point fails when the output is not finite or `proj_errno` is set; a
  batch fails per point on non-finite outputs (`proj_trans_generic` does not
  report which point failed, so `HUGE_VAL`/NaN is the signal). PROJ is
  permissive about some nonsense input — it happily projects longitude 200° or
  latitude 89.9° outside a zone's nominal bounds, and `EPSG:4978 -> 4326`
  returns a value for the ECEF origin — so "outside the zone" is not "outside
  the domain". Only undefined inputs (latitude beyond ±90° for UTM) yield
  `nullopt`.
- **Vertical components are rejected by `create()`,** not silently ignored.
  `TransformOptions::src_vertical`/`dst_vertical` accept only the ellipsoidal
  kind until WP-12.5 can apply a geoid; a set geoid throws `ValueError`. The
  local engineering frame is likewise rejected with a pointer to `LocalFrame`
  (CRS-05, WP-12.6): a local frame is an origin plus rotation, not a CRS pair.
- **The `cs2cs` fixture is generated, not built.** `Crs.MatchesCs2cs` compares
  20 000 points against `tests/fixtures/crs/cs2cs_reference.csv`, generated by
  `tests/make_cs2cs_reference.sh` (PROJ CLI, `-f %.9f`). The file pins the PROJ
  data version it was made with; a PROJ release that changes a projection
  constant moves those last digits, and regenerating the fixture is the
  deliberate act that acknowledges it. CI needs no PROJ command-line tools.

### WP-12.4 — datum transformations and grid shifts

- **The grids are not bundled and are not downloaded.** `crs::CoordinateSystem::available_transformations()`
  lists every operation PROJ knows, including the ones whose grids are absent,
  and reports the missing ones per entry (`DatumTransformation::missing_grids`).
  Applying such an operation *explicitly* — through `with_transformation()`, or
  through a `CrsTransform` pinned by `TransformOptions::preferred_operation` —
  throws `Error("transformation needs grid <name>; install proj-data")`, naming
  the grid PROJ wants and the package that carries it. Nothing is fetched from
  `cdn.proj.org`: the thread context has network access and the grid cache
  disabled (WP-12.1). A user who needs a national grid must install `proj-data`
  (Ubuntu), the Homebrew `proj` data, or point `ALPHASHAPE_PROJ_DATA` at a
  directory containing it. The packaged macOS/Windows builds ship a large but
  curated subset, so some operations work out of the box and some do not; the
  error names the grid rather than saying "File not found", which is the whole
  point of listing a grid operation that cannot run.
- **An optional grid is never reported missing.** PROJ's `+grids=@name` means
  "use this grid if it is installed, otherwise run without it", and PROJ
  carries the `@` into the short name `proj_coordoperation_get_grid_used()`
  reports. That marker is stripped from `DatumTransformation::grids` and the
  grid is never added to `missing_grids`, so a CRS built with
  `+nadgrids=@name` transforms as it did before WP-12.4 instead of failing with
  `transformation needs grid @name; install proj-data`. A *required* grid
  (`+grids=name`) is still diagnosed by name.
- **An absent grid does not make the automatic transform fail.** An unpinned
  `CrsTransform::create()` is PROJ's own pipeline, which keeps every candidate and
  picks per point, so a grid needed by one candidate is not a grid this pair
  needs: OSGB36 → WGS 84 still transforms without OSTN15, falling back to a
  grid-free shift. The diagnosis is therefore made on the pipeline PROJ actually
  built, not on the first listed candidate — which is only the operation PROJ
  would prefer, not the one every point will use. A plain `create()` is refused
  only when the pipeline itself is a single fixed operation that cannot run,
  which is what a custom CRS's `+nadgrids=` produces.
- **Only Helmert (7-parameter / 3-parameter) and grid shifts are exercised by
  the test suite.** The millimetre assertions run against the §4.1.1 and §4.2.3
  formulas with published EPSG parameters (OSGB36 → WGS 84, ED50 → WGS 84),
  which need no grid and so run on every machine. The NTv2/NADCON/OSTN15 cases
  `GTEST_SKIP` with a message naming the grid when it is not installed; CI runs
  the Helmert cases everywhere and the grid cases only where `proj-data` happens
  to be present. Molodensky-Badekas, time-dependent Helmert and the vertical
  methods are reachable through the same API but are not separately asserted;
  they are PROJ's arithmetic, not the engine's.
- **`available_transformations()` lists *candidate* operations, not a routing
  decision.** The entries are ordered by stated accuracy (unknown last) and
  carry each operation's area-independent metadata; no entry is flagged as
  "the one PROJ would use", because PROJ's automatic transform does not use one
  operation for every point. Choosing requires knowing the area of interest;
  area-aware selection is not exposed yet (there is no area parameter on the
  API), so a caller who wants one operation everywhere pins it instead.
- **Pinning is `BOUNDCRS`, so it needs a geographic source.** `with_transformation()`
  returns the source CRS bound to the operation's hub CRS, which is a WKT2
  `BOUNDCRS`; that CRS then has exactly one operation to any target, so a later
  transform uses the pinned shift. PROJ attaches a datum shift to a geodetic
  CRS, so a projected source (EPSG:27700, say) is refused with a message
  pointing at the geographic CRS underneath (EPSG:4277 for that pair) or at
  `TransformOptions::preferred_operation`, which builds the pipeline from the
  listed operation without binding the CRS — that route needs the listed entry
  to carry an identifier, which is why it works for a projection conversion
  (EPSG:32633 → 4326 lists `INVERSE(EPSG):16033`) but not for a concatenated
  operation with the shift baked in (all nine of 27700 → 4326 are anonymous).
- **An anonymous operation cannot be pinned.** A ballpark entry, or a custom
  CRS's `nadgrids=` shift, often carries no authority code: all nine candidates
  of OSGB36 → UTM 30N (EPSG:4277 → 32630) are anonymous, and so is the ballpark
  itself. `with_transformation()` needs an `AUTH:CODE` to recover the operation
  from `proj.db`, so it refuses one with a `ValueError`; `preferred_operation`
  is not a route either, because it matches the same listed identifier and an
  anonymous candidate has none. `allow_ballpark` is the only route for a
  ballpark, and a custom CRS's own shift applies through the CRS definition
  (`from_proj`) rather than by pinning it. `with_transformation()`'s exception
  says this rather than pointing at a route that does not exist.
- **A 3D source pins against a 2D operation.** Datum shifts are stored against
  the horizontal datum, so an operation's source is a 2D geographic CRS even
  when the caller's source is 3D (EPSG:4979). Pinning compares the *horizontal*
  identity — the source demoted to 2D via `proj_crs_demote_to_2D` when the base
  is 3D — so the 2D operations of a 3D-source pair stay pinnable: 35 of the 79
  listed for 4979 → 4267 and 52 of 53 for 4979 → 4269, the same counts as their
  4326 pairs. The `BOUNDCRS` keeps the 3D base, so the ellipsoidal height is
  still carried and a 2D Helmert still passes it through unchanged, exactly as
  the 2D pair does.
- **`with_transformation()` recovers the operation from `proj.db` and orients
  it.** The entry's `AUTH:CODE` is looked up with PROJ's computed wrappers
  (`INVERSE(...)`, `DERIVED_FROM(...)`) stripped, and the stored operation is
  reversed when the entry was the inverse of it (WGS 84 → NAD 27 is EPSG:1693
  NAD 27 → WGS 84 reversed). An operation whose ends are not this CRS (in
  either direction) is refused rather than bound, so an entry copied from a
  different pair cannot apply the wrong shift.
- **`+towgs84` needs no special handling and gets none.** PROJ models a CRS that
  carries `TOWGS84[...]` as a bound CRS, so its Helmert shift is an ordinary
  candidate. `Crs.Towgs84Applied` pins that
  behaviour against the §4.2.3 parameters rather than asserting a bespoke code
  path.
- **A 2D Helmert does not move the ellipsoidal height.** PROJ's geographic-2D
  Helmert pipeline pushes and pops the height around the geocentric step, so
  `z` comes back unchanged; the horizontal result still depends on the input
  height. `DatumShiftMatchesEpsgExamples` asserts the pass-through explicitly
  rather than assuming a height shift.
- **The shift parameters are `proj.db`'s, which can be coarser than the
  registry's.** EPSG:1314 (OSGB36 to WGS 84 (6)) is published with rotations
  to four decimals (0.1502"/0.2470"/0.8421", -20.4894 ppm); PROJ's database
  stores three (0.15"/0.247"/0.842", -20.489 ppm). The difference moves a point
  in Great Britain by about 3 mm, so `DatumShiftMatchesEpsgExamples` compares
  against the parameters PROJ actually applies. Regenerating from the EPSG
  registry would need `PROJ_DATA` pointed at a database built from it; the
  engine deliberately trusts whatever `proj.db` the platform ships, since that
  is what the user's PROJ sees.


### WP-12.5 — geoid store and vertical datums

- **Bicubic and PROJ agree at grid nodes, not everywhere.** `GeoidGrid::undulation()`
  prefers PROJ's `+proj=vgridshift`, which is the same code `cs2cs EPSG:4979
  EPSG:5773` runs, and falls back to a direct GeoTIFF read with Catmull–Rom
  bicubic interpolation. Catmull–Rom is an interpolating spline, so at a grid
  node both return that node's stored sample; between nodes PROJ interpolates
  **bilinearly** (PROJ 9.8 has no bicubic grid-shift option — `+interpolation=bicubic`
  is rejected at pipeline creation), so the bicubic path differs by the grid's
  own curvature over half a cell. Measured on the checked-in 1-degree EGM96
  subset that is up to ~1.2 m; on the 0.25-degree EGM96 grid up to ~0.3 m. The
  gap is a property of the reference data and shrinks quadratically with cell
  size, so a finer geoid always narrows it. `Crs.GeoidBicubicVsProj` therefore
  asserts node agreement (1 mm) and `Crs.GeoidBicubicVsProjOffNode` bounds the
  off-node gap rather than pretending the two are identical everywhere.
- **A grid path containing a space is evaluated by the GeoTIFF reader only.**
  PROJ splits `+grids=` on whitespace and offers no quoting rule, so a project
  whose path has a space in it (this repository's own checkout does) cannot hand
  the file to PROJ at all. `proj_undulation()` reports "unavailable" there and
  `undulation()` answers through Catmull–Rom instead, which is why the fallback
  is a correctness path, not just a build-time one. Both evaluators read the
  same pixel-is-point node convention, so the numbers differ only by the
  interpolation rule above.
- **The grids are not bundled and never downloaded.** `GeoidStore::from_proj_data()`
  lists EGM96 and EGM2008 only when `proj-data` (or the packaged subset) has
  installed their grids, and no network fetch happens on any path. A project can
  carry its own geoid in `<project>.files/geoids/` instead, and that store is
  what `GeoidStore::load()` requires: a project naming a geoid the store does
  not carry fails with `geoid '<id>' is not available` rather than loading with
  ellipsoidal heights in an orthometric slot (which would be tens of metres
  wrong at every point).
- **`VerticalTransform::compound()` needs EPSG codes for both vertical CRSs.**
  PROJ selects the geoid operation from the authority code, so a custom grid has
  none and the compound route refuses it with a message pointing at
  `custom()`. `custom()` applies `H = h - N` around the horizontal transform and
  is exact in the same sense, but it is the engine's arithmetic rather than a
  PROJ pipeline, so a PROJ version that changes how a compound pair is routed
  would not be reflected in it.
- **The NGS benchmark values come from the NGS GEOID web service, not from
  datasheets.** The NGS datasheet retrieval endpoint was unavailable ("Unable to
  connect to the database") when the fixture was generated on 2026-10-29, so
  `tests/fixtures/crs/ngs_geoid_benchmarks.csv` holds NGS's own published geoid
  heights for its **USGG2012** gravimetric model at 50 seeded CONUS positions,
  with the service URL and retrieval date recorded in the file header. USGG2012
  rather than GEOID18: the latter is fitted to NAVD88 GPS-on-benchmark data and
  carries a national datum bias (~0.44 m over CONUS) that would dominate a
  comparison with a global model. Measured RMSE on those points is 0.026 m for
  EGM2008 and 0.284 m for EGM96; the test asserts the spec's 0.10 m / 0.60 m
  ceilings and skips, naming the grid, when the full grid is not installed.
- **Vertical datums ride beside the horizontal WKT, not inside it.** A
  `CoordinateSystem` keeps `VerticalCrs` next to its canonical WKT, so
  `to_wkt()` of a CRS with a vertical datum is the *horizontal* CRS's WKT and the
  datum is written as doc.xml's `<vertical>` child. A tool that reads only the
  WKT therefore sees an ellipsoidal CRS; the compound WKT is assembled on demand
  by `VerticalTransform::compound()`. A geoid whose grid is missing at load time
  fails the store load, so the datum's name is still readable from the XML for
  diagnosis.

### Reference conversion, raster CRS and the close-out

- **Reprojection is per-cell inverse mapping over one plane.** For every target
  pixel centre the source coordinate is found by a transform, evaluated exactly
  on a 16-pixel lattice and bilinearly interpolated between lattice points, with
  the spacing halved until the measured error is at most 0.1 source pixel. The
  target extent is the transformed, densified source boundary (21 points per
  edge). A source that straddles the antimeridian is not wrapped (`+over`-style
  handling is not applied), so far-east samples cannot fold onto the west edge.
- **Extreme projections, the antimeridian and the poles leave nodata.** Target
  cells whose centres PROJ refuses are written as nodata instead of being
  clamped; the inverse transform is singular at a pole. Float rasters are
  nodata-aware bilinear (`kMinValidWeight` 0.5), 8-bit rasters are always
  nearest, and uncovered 8-bit cells are zero (alpha 0 in RGBA).
- **GeoTIFF writes a 16-bit EPSG code, or full WKT2 for everything else.** A
  horizontal EPSG code is written inline only when `0 < code <= 0xFFFF`; a
  custom CRS and any code above 65535 use user-defined 32767 with the WKT2 in
  the citation. A compound or vertical CRS has no GeoTIFF model type, and the
  vertical datum is stored beside the horizontal WKT, so the file records only
  the horizontal part and the orthometric datum is not recoverable from the
  GeoTIFF alone.
- **GDAL's decomposed projection GeoKeys are not interpreted.** The reader
  understands `GTModelType`, `GTCitation`, `GeographicType`, `GeogCitation`,
  `ProjectedCSType` and `PCSCitation` (1024, 1026, 2048, 2049, 3072, 3073
  respectively). Keys 3075 and above — `ProjCoordTransGeoKey`,
  `ProjStdParallel1GeoKey`, and the rest — are ignored, so a file that spells a
  projection only that way falls back to local unless its citation parses as
  WKT.
- **No plate-motion or time-dependent selection beyond what PROJ picks.**
  `CrsTransform` passes no coordinate epoch (`proj_create_crs_to_crs_from_pj`
  gets null options) and the project has no epoch field, so a dynamic operation
  is selected and evaluated as PROJ chooses, not at a caller-supplied date. The
  engine models no deformation over time; it applies whatever static or dynamic
  operation `proj.db` offers for the pair.
- **Nothing is downloaded; where a missing grid surfaces varies.** A pinned
  operation or a fixed pipeline that needs an absent grid throws
  `Error("transformation needs grid <name>; install proj-data")`.
  `GeoidStore::load()` throws `geoid '<id>' is not available` for a grid its
  index names but cannot find, and `GeoidGrid::open()` throws `ProjectIOError`
  for an unreadable file. An unpinned per-point transform may instead use a
  grid-free fallback, because one candidate's grid is not a grid every point
  needs; an optional `+grids=@name` is never reported missing.
- **Geoids are user-supplied or PROJ-installed, plus the test subset.**
  `GeoidStore::from_proj_data()` recognises only `us_nga_egm96_15.tif` and
  `us_nga_egm08_25.tif` (as EGM96 and EGM2008) in the resolved data directory.
  A project can carry its own single-band float32 GeoTIFF, and Python can
  register one with `addGeoid`. The checked-in
  `tests/fixtures/crs/egm96_subset.tif` is a 1-degree test fixture, not a
  shipped model. Packaging copies a curated subset of the platform's PROJ data
  (see the packaged-data note above); it is not an ~80 MB geoid bundle and
  EGM2008's 77 MB grid is excluded.
- **There is no vertical-CRS or geoid editing UI yet.** Geoids and vertical
  datums are set through the engine/Python API and recorded in the project; the
  desktop dialogs cannot add, choose or edit one.

## M13 — markers

- **Circle21h7 is table-only.** WP-13.7 imports and verifies its published code
  table like the other six families, but its published tags are circular, so
  `detect_quads` cannot produce a candidate square. `decode_tag` therefore does
  not claim to decode this family; a circular-aware candidate detector is the
  fix.
- **Reversed-border decoding expects the outer silhouette.** For
  `Standard41h12` and `Standard52h13` the detected quad is the dark region's
  outer boundary. The decoder also accepts a candidate that is exactly the
  reference `width_at_border` square, and when a white perimeter cell cuts one
  extreme row or column off the detected component it grows each side by one
  cell in turn and keeps the side that validates. A component missing two
  adjacent sides is not recovered. An intermediate square (for example the
  inner dark blob bounded by the white frame) is rejected by the border-side
  check rather than decoded.
- **DetectMarkers needs isolated cross targets, and rejects AprilTagCircle21h7.**
  Cross detection supports the checker (bowtie) style and the bar style. Saddle
  candidates that belong to a dense fiducial lattice are rejected, so an
  AprilTag's internal cell corners are never reported as crosses; the same
  guard also suppresses a printed sheet whose crosses are closer together than
  about three target radii. The bar path additionally needs each arm to be
  resolved as a straight ridge, which a very short or heavily occluded arm is
  not. `AprilTagCircle21h7` is named in the parameter choices but the task
  refuses it with a "not supported yet" error: its published tags are circular,
  so `detect_quads` produces no candidate.
- **Non-coded targets are associated to existing markers only by projection.**
  A non-coded detection in a camera with no predicted marker position becomes
  a new marker; the task does not match non-coded targets across cameras. Run
  it once to seed the markers, place their positions, and run it again to
  attach the remaining views.
- **Circle-grid calibration is not implemented.** `calibrateCamera` detects
  chessboard inner corners only; a grid of circular targets has no detector.
- **Per-observation marker sigma is not supported.** Weighting is one accuracy
  per marker (`marker_location_accuracy` plus the reference row accuracy); an
  individual projection cannot carry its own sigma.
- **Per-sensor adaptive selection is absent.** `adaptive_fitting` selects
  distortion terms once for the adjustment; a rig with several sensors cannot
  opt each sensor into its own selection.
- **Rig lever arms for slave sensors are not estimated.** A sensor linked to a
  master shares its calibration but has no estimated baseline to the master.
- **Scale bars between cameras are absent.** `addScalebar` accepts camera
  endpoints in the model, but the adjustment only consumes marker-to-marker
  bars.
- **Circular targets use a conic fit without perspective correction.** The
  ellipse centre is the measurement; the offset of the projected circle's
  centre under oblique viewing is not corrected.
- **Film border masking is absent.** Scanned frames are not automatically
  cropped to the film gate, so a bright film border can seed false fiducials.
- **`Calibration.error()` has no engine value to report.** The calibration
  task records its reprojection RMS in the chunk metadata
  (`calibrate_camera.<sensor>.rms_px`); the model does not store a per-sensor
  error, so no `Calibration.error()` is bound rather than inventing one.
- **`addScalebar` takes numeric defaults, not sentinels.** `reference` and
  `accuracy` default to `0.0` and `0.001`; there is no `None` "unset" spelling.
- **`Chunk.ground_control` is a view.** It groups the referenced Marker
  proxies into `markers`, `control_points` and `check_points`; it is not a
  separate ground-control object with its own editing commands.
- **Ground-control accuracy misses the 5 cm target on the real RTK test block.**
  On the `gcp-rtk` benchmark (a real RTK drone survey with five surveyed GCPs),
  the leave-one-out check-point RMS is:

  | Setup | Horizontal | Vertical |
  |---|---|---|
  | Plain lens model, GCPs only | 7.9 cm | 10.1 cm |
  | 0.3.0 defaults: adaptive model, selected automatically for a block with control points | 6.5 cm | 6.5 cm |
  | Best horizontal: camera RTK with per-photo accuracy + adaptive model | 5.3 cm | 12.2 cm |

  The project target is 5 cm horizontal. Adding the camera RTK positions
  improves horizontal but costs vertical: the camera heights and the GCPs
  disagree by about 10 cm. Investigated and ruled out as the cause:
  - pixel convention;
  - the antenna mount;
  - shutter-to-fix timing;
  - fix status (every photo is RTK-fixed);
  - per-photo weighting;
  - block doming under camera RTK;
  - a reference-frame mismatch;
  - marker refinement (the clicks are already sub-pixel).

  What remains is the block's geometry: the five GCPs cover 17 % of the flown
  area, and focal length and the vertical principal point are almost fully
  correlated (r = −0.96). For a survey that needs vertical accuracy, use the GCPs
  without camera RTK priors. See the real-block section of
  `docs/m13-validation.md`.

## M15 — vignetting (WP-15.11)

- **Only ConvertImages applies vignetting so far.** `ConvertImages` with
  `calibrate_colors` multiplies the photo by the gain; texture baking does not
  use it yet.
- **The model has degree 3 at most.** The task fits a rotationally symmetric
  polynomial in the normalised radius (degree 2 or 3). A lens whose falloff is
  not symmetric about the principal point needs the bivariate model, which is
  available through the C++ API but not selectable from the task.
- **Estimation assumes the scene brightness is unrelated to image position.**
  It averages the falloff over varied photos, so a set where one side is always
  brighter (the sun at the same side in every frame) is read as vignetting. A
  uniform surface or an overcast sky gives the most reliable result.

## M15 — Mask core (WP-15.1)

- **One "set" rule.** A mask byte is set when it is >= 128 (`mask_byte_set`);
  coverage, the algebra, `point_is_masked` and DetectMarkers' `filter_mask` all
  use it, so a grey-level mask value such as 64 is not set anywhere. Masks
  written before this rule with small non-zero bytes (e.g. 1) now read as unset.
- **`relax_coverage` closes with a fixed radius.** It is a morphological
  closing with a chamfer 3-4 disc of the caller's radius (default 64), not a
  radius derived from the mask's coverage gradient; gaps wider than about
  twice the radius stay open.
- **Morphology borders.** Outside the bitmap counts as unset for `dilate` and
  as set for `erode`, so a region touching the image edge is not eroded from
  that side.
- **Old masks get a recomputed coverage.** A project saved before the
  `coverage` attribute existed loads with `kind` generated, no source,
  revision 0 and coverage recomputed from the pixels (not left at 0).

## M14 — Python console (WP-14.19)

- **Packaged builds ship a private Python 3.12 runtime** (python-build-standalone 3.12.16,
  pinned in `packaging/python-runtime/fetch.sh`), which the console and `-r` / `--gui` use, so
  they work on a machine with no Python installed. It sits beside the executable: macOS
  `alphashape.app/Contents/Resources/python-runtime` (libpython in `Contents/Frameworks`),
  Linux `lib/alphashape/python` (.deb under `/usr`, inside the AppImage), Windows
  `bin\python-runtime` (`python312.dll` beside the exe). The interpreter is isolated from the
  environment: `PYTHONPATH`, `PYTHONHOME` and user site-packages are ignored. The runtime
  has no pip and no Tk/IDLE and carries only the standard library, so third-party packages are
  not installed into it; pure-Python packages work from a directory added in Preferences
  (the Python path setting). The `alphashape` module is built into the GUI. Adds about
  35 MB to each installed package. The .tar.gz and .zip archives hold the command-line
  tools and the module for your own Python and do not include the GUI or the runtime.
  Development builds link the Python they were configured against, and a source build with
  `-DALPHASHAPE_GUI_EMBED_PYTHON=OFF` still shows the console as disabled.
- Scripts and console commands run on the GUI thread, so a long loop freezes the window until
  it ends; queue engine work with `alphashape.application().enqueue_task(...)`. Edits a script
  makes directly on the document clear the undo history, and panes refresh only on the next
  task or document event.

## M15 — ConvertImages (WP-15.12)

- **`exr` output is refused.** The build has no OpenEXR; `image_format` accepts
  tif, png, jpg, bmp and tga, all 8-bit. 16-bit and float output, and the other
  formats listed under EF-01, are later work.
- **JPEG cannot carry the mask.** `save_alpha` with `jpg` is an error.

## M15 — close-out (WP-15.16)

- **Packages bundle ONNX Runtime 1.18.1 (CPU only).** The engine finds the copy shipped next
  to the program. A build from source finds ONNX Runtime through `ALPHASHAPE_ORT_LIB` or the
  system library paths. The `alphashape-cli --ml-status` command reports which file was loaded.
- **AI masking is U2-Net only.** Other architectures are not wired in. Any ONNX
  model with a single 3-channel input and a single saliency output works once it is added to
  the model index.
- **The u2net model is downloaded on first use.** After its licence is accepted it is fetched
  from the project's `models-v1` release and verified against the pinned SHA-256. The manual
  directory (`ALPHASHAPE_MODEL_DIR`) still works offline. `masking_mode=ai` fails up front with
  a message naming what is missing: ONNX Runtime, the model file, or the accepted licence.
- **HTTPS downloads need libcurl at build time.** Official builds have it. A build without it
  can only fetch `http://` and `file://` URLs.
- **Defocus masks also flag textureless regions.** The detector measures local contrast, so
  a sharp but uniform area (a clear sky, a blank wall) looks the same as a blurred one and is
  masked. `fix_coverage` closes small holes only; review the mask before using it.
- **LightGBM files are our own implementation of the text format.** The point classifier
  parses and evaluates the documented text model itself and needs no LightGBM library. A model
  we write is meant to load in the upstream library and the reverse, but that
  compatibility has not been verified against the upstream library.
- **The point classifier is trained on ISPRS Vaihingen only.** Classes with no training
  examples (wires, bridge deck, cars in aerial data) are weak. `Chunk.classifyPoints` takes a
  model path; no trained model is distributed yet. `resetClassification` sets points to
  Created (class 0), matching M18's reset.
- **Point-class edits from Python bypass the undo history.** `assignClass`,
  `resetClassification` and `classifyPoints` edit the active point cloud in place and clear
  the document's history. The undoable `AssignClass` task belongs to M18.
- **Sun-sensor reflectance compensation is not implemented.** It needs the sun position (M23);
  `CalibrateReflectance(sun_sensor=True)` is refused.
- **Intelligent scissors runs on a downscaled pyramid level,** so its edge is not pixel-exact.
- **EstimateVignetting has no menu item.** Run it from the Python console or
  `alphashape-cli`; ConvertImages then applies the estimated gain.
- **Mask application to texture, orthomosaic and panorama is a flag plus helper only.** The
  consumers land with their milestones.
- **`apply_masks` does not edit an existing tie-point set.** Already detected keypoints are not
  masked in place; re-run `MatchPhotos` to apply masks.

## Alignment close-out

- **Rolling-shutter readout is only recoverable with a known trajectory.** With
  free camera poses the readout time is unobservable (it trades off against the
  motion), so `OptimizeCameras(fit_rolling_shutter=True)` needs either a
  `frame_interval_s` that ties neighbouring frames to a time base or measured
  poses; otherwise it is refused or left at the entered value.
- **Rolling shutter uses the frame-start pose in two places.** Check-point
  re-triangulation and the pose covariance treat each camera at its frame-start
  pose, so their numbers carry a small bias for a fast-moving rolling-shutter
  camera.
- **Spherical cameras are partly supported.** The polar axis does not project
  (a point on it has no image coordinate). GPU depth maps decline spherical
  sensors and use the CPU path, and depth estimation has not been validated on
  spherical blocks. The OpenCV calibration formats reject spherical sensors.
- **Components cannot be merged from the GUI yet.** `Chunk.components` lists the
  camera sets a hierarchical alignment could not join, but no engine call
  merges them, so the GUI only displays them.
- **Hierarchical alignment is opt-in.** `AlignCameras(group_size=N)` is off by
  default. The 1000-camera case is exercised only by the real-data test, which
  skips when its dataset is absent.
- **The tie-point duration filter is not implemented.** `TiePoints.Filter`
  ranks by the other criteria only.
- **`by_reference` needs measured attitude.** Without attitude the cameras are
  solved normally and then fitted to the references, which is slower and less
  robust than a true attitude-seeded start.
- **Older engines cannot open some new projects.** A project containing
  `<components>` or `<rolling_shutter>` cannot be opened by 0.4.0, whose reader
  is strict about unknown elements.
- **Python sensor edits are not undoable.** Assigning `Sensor.type` or
  `Sensor.rolling_shutter` changes the chunk's sensor in place and clears the
  document history, like the other in-place Python edits (`assignClass`,
  `classifyPoints`); no undoable command covers these two fields yet.
- **ML point classification is verified on synthetic data.** The accuracy of
  `ClassifyPoints` (mIoU on a held-out split) is checked against real data only
  by `ClassifyPoints.VaihingenHoldout`, which skips unless
  `ALPHASHAPE_VAIHINGEN_DIR` is set; no model weights or dataset ship in the repo.
- **Overlap visibility is a cloud z-buffer.** `ClassifyOverlapPoints` decides
  visibility with a coarse per-camera depth buffer of the cloud itself, not a
  full Labatut-style visibility graph, so thin occluders between cameras may be
  missed.

## M18 — point clouds and models

- **Point-cloud sidecar revision APC2.** A point cloud that carries classes, a
  selection or per-point source cameras is stored as `APC2`; a cloud with none of
  those is still written as `APC1`, byte for byte as before, so existing
  projects re-save unchanged. An `APC2` project cannot be opened by an engine
  that predates it (its reader refuses the unknown magic); both revisions are
  read.
- **`ClassifyPoints` accuracy is bounded by the feature set and model.** Classes
  with few training examples (wire classes, bridge deck) are weak.
- **Graph-cuts meshing is capped by a point count.** `BuildModel` with
  `algorithm="graph_cuts"` subsamples larger clouds to `graph_cuts_max_points`.
- **A height field is single-valued.** `surface_type="height_field"` cannot
  represent overhangs. Cells whose samples spread over more than
  `max_height_spread` keep only their top surface (with a warning); the build
  refuses the scene only when most cells are like that.
- **Block-model trimming is geometric.** Cracks at block boundaries are
  prevented by trimming against the shared boundary, not by stitching the
  generated triangles exactly.
- **LAS attributes beyond classes, colour and confidence** (intensity, returns,
  scan angle) are read and kept but not exposed in the Python views.
- **The point-cloud view builds Python lists.** `Chunk.point_cloud` now also
  returns `selected`, `selected_count` and `statistics`; for very large clouds
  read the counts and statistics from a single call rather than repeatedly.
- **Model selections are not stored on the model.** `cropSelection`,
  `removeSelection` and `invertSelection` take the selection as an argument; the
  model view has no `selected` list (point clouds do).

## M18 — RefineModel

- **Face batches are not streamed under `MemoryBudget`.** Refinement runs
  `select_face_views` over the whole mesh once per iteration, so its occlusion
  z-buffers and per-face view lists scale with the full model. Only the
  photographs are bounded (greyscale planes reduced to 2048 px on the long
  side). The 100 000-vertex, 12-view, 10-minute bound is therefore not tested;
  the largest measured fixture is the 2562-vertex synthetic sphere.
- **The shift field is smoothed, not the vertex positions.** The Laplacian term
  blends each vertex's normal-direction shift with the mean of its neighbours'
  shifts, so refinement does not shrink the surface; it cannot, by the same
  token, remove a tangential error.

## BuildTexture memory

- **BuildTexture decodes every enabled camera's full-resolution photo up front and keeps all of them for the bake**, because each texel samples several views. Peak photo memory is therefore about the sum of all decoded photos (roughly 13 GB for 214 photos of 20 MP, 3 bytes per pixel), which can exhaust a 16 GB machine on large blocks.

## Python texture surface

- **`remove_lighting` follows the other texture shortcuts** (`remove_lighting` and `removeLighting` run the `RemoveLighting` task on the active chunk).
- **RemoveLighting limits.** The shading model is nine spherical-harmonic terms of the world normal, so it cannot explain cast shadows; those are found as candidate regions darker than the lit level, kept only if their boundary does not follow a normal edge and every channel darkens by a similar factor, then matted with a Poisson solve. A dark patch of neutral colour on a smooth surface is indistinguishable from a shadow and is lifted too (lower `strength` to keep part of it). Specular highlights are not modelled. The task derives world normals from the mesh and does not read a stored normal map (stored maps are tangent-space).
- **`texture_pages` and `texture_maps` copy the pixels.** Each access builds Python `bytes` for every page, like `model_texture` always has, so reading a large atlas repeatedly costs memory and time; keep the list in a variable.
- **`uv_stats(texture_size)` is computed on demand** from the active model's UVs (it rasterises every face), not cached.

## Python raster tools

- **`Orthomosaic.coverage_area` counts cells, not a vector outline.** It is the
  number of cells with alpha > 0 times the cell area, so a partly covered edge
  cell counts whole. It is never larger than the grid's bounding box.
- **`Orthomosaic.camera(x, y)` reads the seam label of the cell under the
  point.** A point on a nodata cell, or off the grid, returns None; a point
  whose label names a camera the chunk no longer has also returns None.
- **`Orthomosaic.render_preview` box-averages in integer steps.** The scale
  factor is `ceil(long_side / max_side)`, so the preview can be smaller than
  `max_side`; RGB is alpha-weighted and alpha is the plain average. It returns
  raw bytes, not an image object, and does not depend on NumPy.
- **`Elevation.palette` is always empty.** The elevation asset does not store a
  palette (the render and export calls take one per call), so the property
  reports `""`; `Elevation.palettes` lists the built-in names.
- **`Elevation.edited` is the per-cell edit mask, not the patches.** The asset
  keeps a 1-byte flag per cell written by a DEM edit, not the individual patch
  polygons, so the view exposes the mask (`edited`, `edited_cells`) and not a
  list of patches.
- **`Chunk.addShape` / `setShapeVertices` are the only shape edits.** There is
  no shape removal, attribute edit or group edit on the Python surface yet; the
  seam-constraint workflow (add a polyline, nudge its vertices, update the
  orthomosaic) is what these cover.
- **`Chunk.raster_transform` is a chunk-wide default, not a per-asset one.** It
  is stored in chunk meta under `raster/transform` and consulted by
  `ExportRaster` when its own `transform` parameter is empty and by
  `TransformRaster` when `transform` is left at its default (`none`); a task
  that passes another `transform` overrides it. The value is the compact text
  form `RasterTransform.to_text()` writes, so a hand-edited project can carry
  one without the Python class.
- **A transform on an elevation export produces an 8-bit image.** An
  `index`/`pseudocolour` transform normalises the single-band elevation to
  0..255 and writes RGBA, so the output is an image (PNG/JPEG/GeoTIFF), not the
  float grid; `falsecolour` needs a multiband source and is rejected on the
  single-band elevation. On an orthomosaic, `TransformRaster` stores the
  transformed result; `ExportRaster` applies an orthomosaic `transform` to the
  RGBA display raster unless the orthomosaic carries 16-bit bands (then it
  reads the bands).
- **`Camera.primary_channel` is read-only.** It reports the stored sample
  `AddPhotos(primary_channel=...)` recorded (0 when unset); changing it after
  import means re-importing the photos.



## M16 — Out-of-core and scale

- The out-of-core paths (depth maps, fusion volume, texture bake, DEM,
  orthomosaic, point cloud) and their remaining gaps are described in
  `../LIMITATIONS.md`; scale validation is in `docs/scale-validation.md`.
- Measured stage peaks: <!-- scale numbers: pending re-run --> Scale-run
  numbers will be added after the full re-run.
