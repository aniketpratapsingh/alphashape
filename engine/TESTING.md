# Testing

Normal is the configuration whose tests (C++, Python and CLI e2e) must stay
green; the current counts and suite times are measured on CI and recorded in
[Test inventory and current counts](#test-inventory-and-current-counts) below.

## Normal (Release, day-to-day)

```
cmake -S . -B build-norm -DALPHASHAPE_WARNINGS_AS_ERRORS=ON
cmake --build build-norm -j && ctest --test-dir build-norm --output-on-failure
```

## Linux build machine (Ubuntu 24.04, x86-64)

The second supported platform. A remote 4-core box builds and runs the full
suite against distribution packages (g++ 13.3, CMake 3.28, Ninja, Eigen, Ceres,
libtiff/png/jpeg-turbo, GTest, pybind11, Vulkan loader + `glslc`) and Mesa's
llvmpipe software Vulkan driver — no hardware GPU.

The CRS engine uses **PROJ ≥ 9.3** (MIT, dynamically linked) and its data
package. Install it before configuring:

```
# macOS (Homebrew; proj-data comes in as a dependency)
brew install proj

# Ubuntu 24.04 (libproj-dev 9.4, proj-data carries proj.db and the grids)
sudo apt install libproj-dev proj-data
```

CMake finds PROJ either through the Homebrew CMake config package
(`find_package(PROJ 9.3 CONFIG)`) or through `proj.pc` on the distro packages;
if neither is found the configure fails with both install lines. The data
directory is resolved at runtime in this order — `ALPHASHAPE_PROJ_DATA`,
`<exe_dir>/share/proj`, `<project>/../tools/proj-data`, then PROJ's own search
(`proj_context_get_database_path()`). Network access is forced off
(`PROJ_NETWORK=OFF`, `network = off` in `proj.ini`), so a missing grid is an
error rather than a download. `crs::describe_environment()` prints the resolved
paths. `-DALPHASHAPE_USE_PROJ=OFF` builds the legacy three-CRS stub instead and
the `Crs.*` tests are not compiled.

```
# sync the working tree to the build machine (build trees stay remote)
rsync -az --delete --exclude 'build*/' --exclude '__pycache__/' \
    engine/ <host>:Projects/alphashape/engine/

# configure, build, test (tools/guard.sh enforces a wall clock and a memory floor)
tools/guard.sh 900  cmake -S . -B build-linux -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DALPHASHAPE_WARNINGS_AS_ERRORS=ON \
    -DCMAKE_CXX_COMPILER_LAUNCHER=$HOME/Projects/alphashape/tools/ccache \
    -DCMAKE_C_COMPILER_LAUNCHER=$HOME/Projects/alphashape/tools/ccache
tools/guard.sh 2400 cmake --build build-linux -j2
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=passive tools/guard.sh 5400 ctest --test-dir build-linux --output-on-failure -j2
```

- **`-j2`, not `-j4`.** `glslc` peaks above 5 GB per shader on the larger
  kernels, so the shader steps run in a one-slot CMake job pool (see
  `alphashape_vulkan_job_pools`); two concurrent C++ jobs are what a 4-core /
  32 GB machine handles.
- **llvmpipe.** The Vulkan layer loads the system loader (`libvulkan.so.1`) and
  the system ICDs; nothing is baked in at configure time. `gpu::is_software_device`
  identifies the CPU driver: device-correctness tests (buffers, dispatches,
  barriers, PatchMatch, Poisson, validation layer) all run and must pass there,
  while speed-up assertions skip themselves. The GPU TV-L1 fusion path declines
  software devices: its fp16 packing pattern makes llvmpipe's LLVM backend abort
  the process (`Cannot select: ... anyext from i16`).
- **Numeric consistency.** The warning set carries `-ffp-contract=off` on every
  platform, and every seeded scene draws through `base/utils/portable_rng.hpp`
  instead of `<random>` distributions (whose algorithms are implementation-defined,
  so one seed gave different samples under libc++ and libstdc++). Two further
  rules keep one seed selecting the same scene on both platforms:
  - **Never draw twice in one expression.** Argument and initialiser-list
    evaluation order is unspecified (clang left to right, g++ right to left), so
    `Vec3(f(rng), f(rng), f(rng))` consumes the stream differently on each.
    Draw into named locals, or use `draw2`/`draw3`/`draw4` from
    `tests/test_rng_helpers.hpp`, which sequence the draws in g++'s
    right-to-left order, so a seed also keeps the scenes the existing bounds
    were calibrated on.
  - Both rules are enforced by `rng_order_check`, a ctest that runs
    `tools/check_rng_order.py` over `src/` and `tests/`. A statement that
    legitimately makes several draws carries a `// rng-order: ok` marker. Run it
    alone with `ctest --test-dir build-linux -R rng_order_check`.

## Apple Silicon test machine (M5)

The hardware-GPU host: a MacBook Air M5 (16 GB, macOS 26) driven over SSH, no
sudo, Homebrew owned by the login user. It is the only machine on which the
hardware-only paths (TV-L1 fp16 dual kernel, speed-up assertions, the real
MoltenVK device) actually run.

Dependencies (user-owned, so no sudo):

```
export PATH=/opt/homebrew/bin:$PATH
export HOMEBREW_NO_AUTO_UPDATE=1
brew install cmake ninja eigen ceres-solver libtiff libpng jpeg-turbo \
    googletest pybind11 libomp molten-vk vulkan-loader vulkan-headers \
    shaderc spirv-tools vulkan-validationlayers
```

`spirv-tools` supplies `spirv-val` (CMake requires it beside `glslc`), and the
validation layers are needed by `Gpu.ValidationModeReportsNoErrors`. Homebrew
has **no formula for VulkanMemoryAllocator** and the project does not vendor it:
copy `include/vma/vk_mem_alloc.h` from a Vulkan SDK (or the Khronos header of
the same name) into `/opt/homebrew/include/vma/`. Without it a fresh configure
reports `Vulkan SDK or shader tools not found; GPU layer disabled` and every GPU
test silently skips — check `build-mac/src/gpu/generated/gpu/gpu_config.hpp`
shows `ALPHASHAPE_GPU_HAS_VULKAN 1` after configuring.

Configure, build and test (build trees stay on the test machine; sync the source
tree from the development Mac):

```
# from the tree above engine/
rsync -az --delete --exclude 'build*/' --exclude '__pycache__/' \
    engine/ <host>:Projects/alphashape/engine/

export PATH=/opt/homebrew/bin:$PATH
cd ~/Projects/alphashape/engine
../tools/guard.sh 900 cmake -S . -B build-mac -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DALPHASHAPE_WARNINGS_AS_ERRORS=ON \
    -DALPHASHAPE_GPU=ON
../tools/guard.sh 5400 cmake --build build-mac -j4
ctest --test-dir build-mac -N | tail -2      # discovery ran during the link
```

- **No Vulkan SDK is needed on this host.** The system headers, the Homebrew
  loader (`libvulkan.1.dylib` on the default search path) and the Homebrew ICD
  (`/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json`, found by the loader's
  own search path) are used; nothing is baked into the binary. Do not set
  `VK_ICD_FILENAMES`/`VK_DRIVER_FILES` — that would hide the installed driver.
- **GPU tests, one suite at a time** (the guard is a wall-clock watchdog: 124 on
  timeout, 125 on low memory). Never run two suites concurrently — a second
  process competes for the single compute queue and turns a 15 s suite into a
  guard timeout.
  ```
  OMP_NUM_THREADS=4 ../tools/guard.sh 480 ./tests/alphashape_tests --gtest_filter='Gpu.*'
  OMP_NUM_THREADS=4 ../tools/guard.sh 480 ./tests/alphashape_tests --gtest_filter='PoissonGpu.*'
  OMP_NUM_THREADS=4 ../tools/guard.sh 480 ./tests/alphashape_tests --gtest_filter='PatchMatchGpu.*'
  OMP_NUM_THREADS=4 ../tools/guard.sh 480 ./tests/alphashape_tests --gtest_filter='TvFusionGpu.*'
  ```
- **Driver diagnostics.** `MVK_CONFIG_LOG_LEVEL=2` makes MoltenVK print its own
  errors; a `vkQueueSubmit ... Caused GPU Address Fault Error` line there means
  a kernel indexed outside a buffer (the `VK_ERROR_DEVICE_LOST` the layer
  reports afterwards is a symptom, and it poisons the context for every later
  dispatch, so the following `with_fallback` messages are noise). Set
  `VK_LAYER_PATH=/opt/homebrew/opt/vulkan-validationlayers/share/vulkan/explicit_layer.d`
  with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` for validation output.
- **Run the binary, not just ctest, when investigating discovery.** CMake's
  POST_BUILD step runs `alphashape_tests --gtest_list_tests --gtest_output=json:...`
  with a 5 s timeout; running the same command by hand reproduces exactly what
  the build step saw.

## Test inventory and current counts

Measured on CI run 42309528047 (2026-11-06, `main`, head `3f64f7c`). "Tests"
are CTest entries: `gtest_discover_tests` registers every C++ case as its own
test, so the number is not a count of executables.

The `Build / Test shard coverage` job reports **Linux: 2015 tests run across 17
lanes**, **macOS: 2015 tests across 3 lanes**, and **Windows: 1997 tests across
17 lanes**. Linux per-lane wall times from `Total Test time (real)`:

| Lane | Tests | Wall time |
|---|---|---|
| light-1-of-4 | 492 | 384.60 s |
| light-2-of-4 | 492 | 296.80 s |
| light-3-of-4 | 490 | 751.59 s |
| light-4-of-4 | 491 | 756.09 s |
| heavy-depth-pyramid | 1 | 35.31 s |
| heavy-ortho-surface | 5 | 707.44 s |
| heavy-errors-dense-model | 3 | 302.66 s |
| heavy-dem-plane | 6 | 372.28 s |
| heavy-texture-python | 6 | 310.59 s |
| heavy-ortho-truth | 1 | 145.53 s |
| heavy-ortho-ghosting | 2 | 356.74 s |
| heavy-ortho-affine | 4 | 579.63 s |
| heavy-gui-e2e | 1 | 22.07 s |
| heavy-ortho-gain | 4 | 601.08 s |
| heavy-ortho-blocks | 14 | 631.31 s |
| heavy-apriltag-clutter | 1 | 92.78 s |
| heavy-marker-detector-12mp | 1 | 2.19 s |

The per-lane test counts sum to 2014; the coverage job counts 2015 tests in the
generated list, so one entry is not attributed to a lane above. Both numbers
come from the same run. The table is a historical snapshot; the live lane
definitions are `.github/ci/test-lanes.json`.

### Test labels and heavy lanes

`build.yml`'s `plan` job turns `.github/ci/test-lanes.json` into the test
matrix. Every test not named in `heavy` is a light test spread over
`light_shards` stride shards per OS (Linux 4, Windows 4, macOS 2). Each `heavy`
entry is one job of multi-minute tests: heavy lanes run on `main`, nightly and
release, and on pull requests only for the OSes in `heavy_on_pr` (macOS merges
all heavy tests into one lane). Add a lane by its `ctest -R` test names in
`test-lanes.json`; a test belongs in exactly one lane and duplicate lane names
fail the plan job.

Out-of-core and scale validation added these heavy lanes:

| Lane | Tests | What it bounds |
|---|---|---|
| `dem-tiled` | `DemTiled.MemoryBounded4k`, `DemTiled.SavesStreaming`, `DemSamples.MemoryBoundedByPointCount` | 4k² out-of-core DEM under its budget, streaming save, sample memory independent of point count |
| `depth-tiles` | `DepthTiles.MatchesWhole`, `DepthTiles.PrefilterTilePruning`, `DepthTiles.TwentyMegapixelBounded` | tiled vs whole depth maps, tile pruning, 20 MP working set |
| `depth-store-stream` | `DepthReaders.StoreSaveLoadStreams` | streaming save/load of a depth-map store |
| `ortho-tiled` | `OrthoTiled.MemoryBounded`, `OrthoTiled.MemoryByBlockSize`, `OrthoTiled.MemoryByOutputSize`, `OrthoTiled.StoreFillMatchesInMemoryFill`, `OrthoTiled.LargeOrthoLoadsAsStore` | out-of-core orthomosaic memory and store-backed load |
| `ooc-volume` | `OocVolume.CreationBounded` | 512³ brick-volume creation under budget |
| `ooc-sweep` | `OocSweep.MemoryBounded` | streaming primal-dual sweeps over a 512³ volume |
| `ooc-mesh` | `OocMesh.MatchesInMemory`, `OocMesh.MemoryBounded` | brick-wise extraction agreement and memory |
| `cloud-store` | `PointCloudStore.MemoryBounded` | out-of-core point-cloud fusion memory |
| `tiled-bake` | `TiledBake.MemoryBounded` | 8192² tiled texture page memory |
| `geotiff-overviews` | `GeoTiff.StreamingWriterMemory`, `Overviews.ExternalValidator` | streaming GeoTIFF memory and `gdalinfo`/`tiffinfo` validation (this lane installs `gdal-bin` and `libtiff-tools`) |
| `zip-stream-large` | `ZipStream.Zip64LargeEntry`, `ZipStream.StreamingSaveBounded` | 4.5 GiB Zip64 entry and bounded streaming project save |
| `resume` | `Checkpoint.ResumedEqualsFresh`, `Checkpoint.NoScratchLeak`, `Checkpoint.OverheadSmall` | resume equivalence, scratch cleanup and overhead |

The `real` label selects the dataset-gated tests (`Sfm.Eth3d*`,
`Sfm.TanksAndTemples`, `Sfm.HierarchicalThousand`,
`ClassifyPoints.VaihingenHoldout`). They skip themselves unless their
`ALPHASHAPE_*_DIR` variables are set, so the label selects rather than enables
them.

### Scale label

The `scale` label selects the three `Scale.*` tests in
`engine/tests/scale/test_scale.cpp` (registered in `engine/tests/CMakeLists.txt`).
They do not run the pipeline; they judge the results CSV a full pipeline run
leaves behind:

- `Scale.StagesWithinBudget` — every stage row exited 0 and its sampled peak
  resident memory is within `tools/scale/budgets.csv` (including the overall
  budget).
- `Scale.NoScratchLeak` — no bytes or files left in scratch after any stage.
- `Scale.DeterministicAcrossRuns` — with a second run's CSV in
  `ALPHASHAPE_SCALE_DATA_B`, each stage's point, face, DEM-cell and camera
  counts match.

Run them with:

```
ctest --test-dir build-linux -L scale --output-on-failure
ALPHASHAPE_SCALE_DATA=/path/to/results.csv \
ALPHASHAPE_SCALE_DATA_B=/path/to/results-b.csv \
    ctest --test-dir build-linux -L scale --output-on-failure
```

They are not part of the normal suite: every test skips when
`ALPHASHAPE_SCALE_DATA` is unset, and `DeterministicAcrossRuns` also skips
without `ALPHASHAPE_SCALE_DATA_B`. A results CSV is produced by
`tools/scale_run.sh` per stage or by the dispatch-only `scale.yml` workflow
(`gh workflow run scale.yml --ref <branch>`); `tools/measure_rss.sh` is the
RSS sampler. `engine/docs/scale-validation.md` documents the 524-photograph
block, the per-stage budgets, the CSV columns and the workflow; the workflow's
`tools/scale/check_results.py` applies the same budgets without the test
binary.

### Project and data-model suites

- `tests/test_project_layout.cpp` — `ProjectLayout.*`: `.psz` and directory
  round trips, relative and absolute frame paths, missing photos, cache cleanup,
  the advisory writer lock and stale-lock recovery.
- `tests/test_job_db.cpp` — `JobDb.*` and `JobDbFallback.*`: insert, list,
  update, remove, concurrent inserts, reopen, id reuse, torn records and the
  per-project path; both the SQLite backend and the JSON-lines fallback run.
- `tests/test_run_script.cpp` — `RunScript.*`: output capture, non-zero exit,
  timeout kill, 8 KB truncation, output index, `PYTHONPATH` prepending and the
  unsaved-document refusal.
- `tests/test_project_v2.cpp` — `ProjectV2.*`: container round trips, v1/v2
  reads, byte-stable resave, the fuzz corpus, plus `ElementVocabulary`,
  `AttributeVocabulary` and `FormatDocMatchesVocabulary` (61 elements and 231
  attribute pairs pinned against `docs/project-format-v2.md`) and the tamper
  case `RejectsImpossibleDeclaredEntrySize`.
- Python `python_data_model` (`tests/test_data_model.py`): containers, multiple
  assets, marker CRUD with undo, task history, `.psx`/`.psz` save and load,
  append, the chunk API and `Chunk.enabled`.
- Python `TestFormatDrift` (`tests/test_parity.py`): every declared task
  parameter must appear in `doc.xml` with its recorded meta keys, and unknown
  tasks, parameters and wrong value types must be refused.

## Coordinate-system tests

The C++ suites live in `engine/tests/` and are listed in the
`if(ALPHASHAPE_USE_PROJ)` block of `engine/tests/CMakeLists.txt`:

- `test_crs_context.cpp` — discovery order, data publishing, offline grids.
- `test_crs.cpp` — the value type, built-ins, WKT/PROJ-string round trips.
- `test_crs_transform.cpp` — axis normalisation, batch validity, the 20 000-point
  `cs2cs` comparison.
- `test_datum_transform.cpp` — candidate listing, pinning, ballpark refusal,
  Helmert and grid shifts.
- `test_geoid.cpp` — grid evaluation, the store, NGS benchmarks.
- `test_local_frame.cpp`, `test_euler_angles.cpp`,
  `test_reference_convert.cpp`, `test_surface_frame.cpp` — frames, angles and
  reference/CRS migration.
- `test_reproject.cpp` and `test_geotiff_crs.cpp` — raster reprojection and
  GeoKey encoding.

Python coverage is `engine/python/tests/test_crs.py`.

These sources are **compiled only when PROJ is enabled**. With
`-DALPHASHAPE_USE_PROJ=OFF` they are absent from the test binary rather than
skipped, so the test count is smaller by design. They need the PROJ library and
`proj.db`, not the PROJ command-line tools; the `cs2cs` reference values are
checked in. Cases that need a grid the host does not have call
`GTEST_SKIP()`, naming the file: the NTv2/NADCON/OSTN15 datum cases, the
EGM96/EGM2008 benchmark when the full grid is absent, and a vertical/compound or
greater-than-65535 GeoKey case when the local `proj.db` has no such CRS. CI runs
the grid-free Helmert cases everywhere.

### Fixtures and regeneration

All fixtures are under `engine/tests/fixtures/crs/` and are checked in; the
tests read them without network access.

- `egm96_subset.tif` — a 1-degree EGM96 subset (181 × 361 float32 samples),
  made by keeping every fourth node of NGA's `us_nga_egm96_15.tif`. Regenerate
  with `python3 make_egm96_subset.py [--full /path/to/us_nga_egm96_15.tif]`;
  without `--full` the script downloads the source from `cdn.proj.org`, and it
  needs `numpy`, `tifffile` and `imagecodecs`. Only the generator touches the
  network; the engine never does.
- `ngs_geoid_benchmarks.csv` — 50 seeded CONUS positions with NGS's USGG2012
  geoid heights. Regenerate with `python3 make_ngs_benchmarks.py` (network to
  the NGS service); `--check` verifies the recorded values without rewriting.
- `builtin_wkt_skeletons.txt` — the normalised WKT2:2019 skeletons for the
  48-code built-in list. `make_skeletons.cpp` compiles against the local PROJ
  and writes one `<epsg> <skeleton>` line per code; regenerate it whenever the
  built-in list or the PROJ data release changes.
- `cs2cs_reference.csv` — 20 000 reference points for EPSG:4326 → EPSG:32633,
  generated from an explicit 32-bit LCG by `tests/make_cs2cs_reference.sh
  [count] [output]`. That script invokes `cs2cs -f %.9f`; the checked-in file
  pins the PROJ data version it was made with, so regenerating it is a
  deliberate acknowledgement of a numerical change.

### Regenerating everything: `alphashape_crs_fixtures`

The CMake target is opt-in: it is defined only when `ALPHASHAPE_USE_PROJ` is on,
is not part of `all` (the helper executable is `EXCLUDE_FROM_ALL` and the custom
target is not declared `ALL`), and is never a ctest. Run it explicitly:

```sh
cmake --build build --target alphashape_crs_fixtures
```

It builds and runs `make_crs_skeletons`, writing
`builtin_wkt_skeletons.txt` as above. When CMake found a Python 3 interpreter
(`find_package(Python3 COMPONENTS Interpreter)`), it also runs
`make_egm96_subset.py` and `make_ngs_benchmarks.py`; when no interpreter is
found those two steps are skipped and configure still succeeds. On a Unix host
it runs `make_cs2cs_reference.sh`, which needs `cs2cs` on `PATH`. The target
performs network access for the EGM96 source and the NGS service; the test
suite itself does not. Review the generated diffs before committing them,
because the fixtures intentionally record a PROJ data version.

## Markers, GCP and calibration tests

The marker/GCP/calibration surface is covered by these Python suites, all
registered in `engine/python/CMakeLists.txt` and run by `ctest`:

- `python/tests/test_markers.py` — marker placement, projections, groups,
  `ground_control`, scale bars, detection, refinement, tracking and the
  `optimizeCameras` refusal contract.
- `python/tests/test_reference.py` — `importReference`/`exportReference`, the
  `columns`/`columns_order` selection and the control/check-point split.
- `python/tests/test_calibration.py` — `Sensor.calibration`/`fixed_params`,
  `Calibration.p3`/`p4`/`covariance_matrix`, save/load, `Sensor.makeMaster`,
  `calibrateCamera`, `exportSTMap` and the `fiducial_type` spelling.
- `python/tests/test_calibration_io.py`, `test_marker_sheet.py` and
  `test_reference_settings.py` — the codecs, printable sheets and accuracies.

`python_gcp_validation` runs `engine/tests/run_gcp_validation.py --synthetic
--ablations`: it builds the 12-image synthetic GCP block five times (exact;
reference noise only; projection noise only; consumer-GNSS only; and both
noises) and fits each from 9 control points. The exact and GNSS-only scenarios
must stay within 2 mm 3D total RMS (pipeline exactness), the 1 cm reference
scenario must keep the 3 held-out check points within 2 cm 3D total RMS (the
scenario's own bound), and the two noisy-image scenarios must stay within
1.5x the first-order covariance prediction propagated through the true
geometry. The same script has a `--real <dir> --gcp <csv>` mode for a real
aerial block. It runs five alignments of the light fixture; no network access
and no extra data are needed.

## Bug-hunting (Debug + ASan + UBSan + Eigen NaN init)

```
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DALPHASHAPE_SANITIZE=ON \
    -DALPHASHAPE_EIGEN_NAN_INIT=ON -DALPHASHAPE_BUILD_PYTHON=OFF \
    -DALPHASHAPE_WARNINGS_AS_ERRORS=ON
cmake --build build-san -j
ASAN_OPTIONS=detect_leaks=0:abort_on_error=0 UBSAN_OPTIONS=print_stacktrace=1 \
    ctest --test-dir build-san --output-on-failure -j4
```

- `ALPHASHAPE_SANITIZE` instruments our targets (not Homebrew libraries) and
  defines `ALPHASHAPE_SANITIZED_BUILD`, which may widen a *timing* budget only.
- `ALPHASHAPE_EIGEN_NAN_INIT` defines `EIGEN_INITIALIZE_MATRICES_BY_NAN` for our
  TUs only: any NaN failure is a real bug until proven otherwise.
- Python is off (its interpreter is not ASan-instrumented), so `cli_e2e` does
  not run; LeakSanitizer is unsupported on macOS arm64, hence `detect_leaks=0`.
- `cmake/sanitizers/asan.supp` suppresses one third-party false positive: the
  GoogleTest JSON printer tripping ASan's container-overflow check during
  CMake's build-time discovery (single-quoted: the tree path has a space).
