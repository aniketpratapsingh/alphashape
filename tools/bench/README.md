# Quality benchmark

A weekly, real-data quality check: download a public aerial or laser dataset, run the
CLI pipeline on it at default settings, and record what came out. Two runs of the same
commit on the same dataset should produce the same numbers; a run whose numbers moved the
wrong way against the last one is a regression.

The images and reference products are **not** in this repository and are not redistributed
from it. Every dataset is fetched from the publisher at run time and verified against
[`datasets.json`](datasets.json). [`DATASETS.md`](DATASETS.md) records what was surveyed,
what was chosen, each licence, and why.

## What it measures

Two families of metric. The reference-free ones always run; the reference-based ones run
only when the publisher ships a matching reference product.

**Reference-free** — is the product complete and sharp on its own terms?

| Metric | What it says |
|---|---|
| Ortho covered fraction | share of the mosaic's grid that came from an image |
| Holes inside the convex hull | gaps inside the surveyed area, with their count and area in m² |
| Effective resolution | how much resolution the mosaic actually carries, as a multiple of the mosaic's own cell size (a matched-blur MTF50-equivalent measured on a full-resolution window) |
| Gradient energy | raw sharpness, the quantity the effective resolution is derived from |
| Seam step | median brightness step (fraction of full scale) along the mosaic's seams, found from the colour because the GeoTIFF export carries no seam labels; a per-camera gain error reads as a step here |
| DEM nodata fraction | share of DEM cells with no measurement |
| Cameras aligned | aligned / total cameras in the saved project |
| Reprojection RMS | the engine's own bundle-adjustment RMS, parsed from its `AlignCameras` output, plus an independent re-projection from the saved project (see below) |

**Reference-based** — does it agree with someone else's answer?

| Metric | Reference | What it says |
|---|---|---|
| Ortho offset | a reference orthomosaic | residual plan-view offset in metres, from Hann-windowed phase correlation of locally standardised Sobel gradient magnitude (colour-invariant) over a 3x3 tile grid, combined by median over confident tiles; reported with the tile MAD and the confident-tile count, and null when fewer than three tiles are confident. The old luminance correlation is kept one release as `offset_m_legacy` |
| Ortho colour error | a reference orthomosaic | median and p90 local colour residual after one global per-channel affine fit; the fit absorbs a white-balance difference, so a spatially varying gain error survives as the residual |
| DSM ΔZ | a reference DSM | the raw median offset (a vertical-datum difference, reported with both datums named) and, after removing it, the NMAD and the 68/95 percentiles of \|ΔZ\| — the spread the reconstruction itself contributes, which is what the gate compares |
| Cloud accuracy / completeness | a laser scan | ETH3D's definition at 2/5/10 cm, after voxel normalisation |

Reprojection RMS is an internal-consistency measure, not an accuracy one: a self-consistent
but wrongly scaled model scores well. The report never presents it alone for that reason,
and the reference-based rows are what actually say whether the model is right.

Every reference-based metric first reads both products' CRSs. A reference in a different CRS
is reprojected onto ours with rasterio and the report says so; a reference that states no CRS
against a product that does is a hard error, because there is no defensible way to compare
them by coordinate value. Neither comparison is ever made silently.

There is also an **independent** re-projection: `run_bench` re-projects every triangulated
tie point from the saved project's own poses and calibration, which is a cross-check on
both the project writer and the metric. It is reported beside the engine's RMS and gated,
and the report prints whether the two agree. They do agree: the writer emits the sensor
type as `frame`/`fisheye`, and the projection compares case-insensitively (an earlier
version compared against `Frame`, so every frame camera was projected with the fisheye
model and the figure read ~160 px). If the cross-check row ever says "disagrees", read
that as a bug in the project writer before trusting either number.

## Running it locally

Two prerequisites: the CLI, and Python 3 with the metrics dependencies.

```sh
# The CLI. Any build works; point ALPHASHAPE_CLI at it.
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DALPHASHAPE_GPU=OFF
cmake --build build --target alphashape-cli
export ALPHASHAPE_CLI="$PWD/build/src/apps/cli/alphashape-cli"
```

```sh
# The metrics dependencies. rasterio reads GeoTIFF, laspy the reference LAZ clouds,
# Pillow writes the side-by-side PNG, numpy does the maths.
python3 -m pip install numpy rasterio Pillow 'laspy[lazrs]'
```

Then:

```sh
# What would be downloaded, from where, and under which licence. No network access.
python3 tools/bench/run_bench.py --dataset aerial-nadir --list

# A full run: fetch (cached), pipeline, metrics. Takes tens of minutes on real photographs.
python3 tools/bench/run_bench.py --dataset aerial-nadir \
    --work build/bench --json build/bench/metrics-aerial-nadir.json

# The report. Without --previous it is a first run and always passes.
python3 tools/bench/report.py \
    --current build/bench/metrics-aerial-nadir.json \
    --out build/bench/report.md --png build/bench/compare.png
```

`--work` is reused between runs: archives that already match their SHA-256 are not
downloaded again, and extracted trees are left in place. Point it at a directory with some
room — the aerial dataset is about 2.2 GB of downloads.

### The unit tests

```sh
python3 -m unittest discover -s tools/bench/tests -v
```

They need only numpy, run in well under a second, and are wired into the workflow's plan
job so a broken metric is caught before an engine is built or a dataset downloaded. Every
number they assert has an answer known by construction: a ramp whose interpolation is
exact, a mask with a counted number of holes, a shift applied by hand, a camera whose
projection is checked against a hand-computed pixel.

## The weekly workflow

[`.github/workflows/quality-bench.yml`](../../.github/workflows/quality-bench.yml) runs
every Monday at 04:17 UTC and on demand.

1. **Plan** — resolves the dataset list, computes the cache key from the manifest's
   content, and runs the unit tests.
2. **Build** — builds only the CLI (no GUI, no Python module, no GPU), uploads it.
3. **Bench**, one job per dataset:
   - restores the dataset cache keyed on the manifest hash,
   - downloads and verifies anything missing,
   - runs the pipeline, timing each stage and recording peak RSS,
   - compares against the last **successful** run's metrics for the same dataset,
   - uploads the report, the metrics JSON, the side-by-side PNG and the CLI log,
   - writes the report to the job summary,
   - publishes the new baseline — when the run passed, or when a regression was
     [accepted by hand](#accepting-a-regression-on-purpose).

Both datasets are bounded in two ways, because 20–24 MP frames at the default dense
settings do not fit a weekly job on a shared CPU runner — the first version of this
benchmark spent over five hours in BuildDepthMaps and was cancelled:

- **a 30-image cluster**, chosen as the 30 images nearest the flight's centre (the median GPS
  position, or file order where the frames carry no GPS) rather than a strided sample across
  the whole flight, which would only just overlap and produce sparse depth maps for the wrong
  reason. The cluster is deterministic and every selected file name is printed in the log and
  listed in the report;
- **`MatchPhotos keypoint_limit_per_mpx=250`**, a quarter of the default density: at
  20–24 MP per frame the default is 20 000+ keypoints per image, and the resulting matching
  ran the first working CI attempt out of memory at 97%;
- **`BuildDepthMaps downscale=8`**, which quarters the depth-map pixel count while leaving
  the grid finer than the imagery's own ground sample distance;
- **`BuildOrthomosaic resolution=0.10 refine_seamlines=false`** on the aerial set: a 2.4
  cm mosaic of a 0.048 km² site is 83 million cells, and the refined seam search is an
  alpha-expansion over 30 camera labels per cell — 20 billion label operations, which
  overran the stage budget at both 2.4 cm and 5 cm.

Both are recorded in every metrics JSON and printed at the top of the report, and every
stage carries a 40-minute budget so an overrunning stage fails with its own name rather
than waiting out the job. `DATASETS.md` gives the arithmetic.

A run fails only on a **regression against the previous run of the same dataset**. It
never fails on an absolute value: real-data results move with the scene, the season and
the publisher's own processing, so an absolute gate would go red for reasons no commit
caused. The tolerances are in [`thresholds.json`](thresholds.json): fraction-valued
metrics are gated by a relative move, lengths and heights by an absolute move in metres.
A metric with no tolerance is reported and never fails a run.

A failing run does **not** replace the baseline, so a regression keeps failing until it is
fixed rather than being silently adopted as the new normal. The one exception is a
regression a human has accepted on purpose — see
[below](#accepting-a-regression-on-purpose).

The first run of a dataset has no baseline, so it always passes and simply establishes
one.

Two rules keep a redefinition from being mistaken for a regression:

* **A metric with a `metric_version` is only compared when both runs share it.** The
  ortho offset was redefined once (global luminance correlation -> per-tile gradient
  one) and its value changed by design; comparing across that would have failed the
  first run after the change for a reason no commit caused. The report names any metric
  it skipped for this reason.
* **A per-tile metric's limit widens with its own scatter.** The ortho offset is a
  median over tiles, so its limit is `max(0.05 m, 2 x tile MAD)` — a reference that
  agrees with itself only to 8 cm gets a 16 cm gate rather than failing on its noise.
  The ingredients (`offset_dispersion_m`, `tiles.confident`) are in the metrics JSON.

### Measuring a non-default configuration

The on-demand run also takes an optional `depth_params` input: extra `BuildDepthMaps`
keyword arguments, space separated, e.g. `cost_type=census`. It exists so a change to a
depth-map parameter can be measured on the same dataset as a control run, which is the
only way to answer "is this better" with evidence rather than an argument.

```sh
gh workflow run quality-bench.yml --ref <branch> \
  -f dataset=aerial-nadir -f depth_params=cost_type=census
```

`dem_params` is the same input for `BuildDem`, with identical validation and the same
experiment rules; use it to measure a DEM-only change such as the exact Sibson fill:

```sh
gh workflow run quality-bench.yml --ref <branch> \
  -f dataset=aerial-nadir -f dem_params=sibson_exact_max_sites=20000
```

`ortho_params` is the same input for `BuildOrthomosaic`. It is how the per-camera gain
compensation (`color_correction=affine`) is measured against a control run of the same
dataset:

```sh
gh workflow run quality-bench.yml --ref <branch> \
  -f dataset=aerial-nadir -f ortho_params=color_correction=affine
```

`optimize_params` is the same input for `OptimizeCameras`, with one difference: the task is
not part of the control pipeline, so a non-empty value also inserts it after
`AlignCameras`. It is how automatic distortion-term selection is measured against the
fixed-term default:

```sh
gh workflow run quality-bench.yml --ref <branch> \
  -f dataset=aerial-nadir -f optimize_params=adaptive_fitting=true
```

The engine's own refinement summary (image RMS before -> after the solve) is captured into
the metrics JSON as `optimize_log` and printed near the top of the report.

`reps` runs the same dataset several times and reports every run, the per-metric median and
the range. It is the input that tells a real effect from a configuration's own scatter:

```sh
gh workflow run quality-bench.yml --ref <branch> \
  -f dataset=all -f reps=3 -f optimize_params=adaptive_fitting=true
```

A repeated run keeps one directory per run (`build/bench/reps/rep1`, `rep2`, ...), records
each run's alignment pose hash, and writes a `repetitions` block into the metrics JSON:
the runs, the medians, the min/max and a medoid (`selected_run`) whose complete metrics are
the primary document the report compares. Identical alignment hashes across runs mean the
alignment was bit-identical; a differing hash means some stage moved, and the hash is the
evidence rather than a caveat. `reps=1` (the default everywhere) is byte-for-byte the
historical output and has no `repetitions` key.

The GCP dataset's protocol does not insert `OptimizeCameras` — it always runs — so a
dispatched `optimize_params=adaptive_fitting=true` selects its adaptive variants instead
(`--adaptive-fitting`), and any other OptimizeCameras parameter is recorded but has no
effect there. The pass/fail verdict reads `camera_rtk_engine_defaults` (camera RTK
references plus the GCPs with the engine's own lens default, the configuration the
product ships); `camera_rtk_gcps` pins the plain lens and is reported beside it as the
reference row. A repeated GCP run skips the manifest's report-only diagnostics (a dozen
extra leave-one-out variants): paying for them on every repetition would not fit the job
ceiling, and the repeated comparison uses the three standard variants.

`match_params` is the same input for `MatchPhotos`. It is how denser matching is measured
against a dataset whose manifest caps `keypoint_limit_per_mpx` for the runner's memory:
naming the key replaces the cap, and any other key leaves it in place. The GCP protocol
receives the keypoint density as `--keypoint-limit` and every other key as
`--match-param key=value` for the block's single alignment.

```sh
gh workflow run quality-bench.yml --ref <branch> \
  -f dataset=gcp-rtk -f match_params=keypoint_limit_per_mpx=1000
```

All four parameters are merged over the dataset's own overrides for their task, so the
measured `downscale` of the control run is kept and the two runs stay comparable. They are
validated at the boundary — keys `[a-z_]+`, values `[A-Za-z0-9_.-]+`, no repeated key — and
reach the script through an environment variable, never interpolated into a shell line.

Such a run is an **experiment**, and differs from a normal run in three ways:

- it is **never published as the baseline**, so the following week's run still compares
  against the last control run;
- it **never fails the regression gate** — its report names every metric that moved, but a
  red check on "the experiment was worse this week" would block the branch being evaluated
  rather than inform it;
- its verdict reads `experiment` rather than `pass`, and the report says so above the
  numbers.

An experimental baseline is also refused on the way in: when the newest successful runs
have no baseline artifact the lookup walks back to one that does, and a restored baseline
that itself records `depth_params`, `dem_params`, `ortho_params` or `optimize_params` is
only ever compared against, never gated on.

Every scheduled, push and ordinary manual run passes an empty string, which is the same
argv and the same metrics JSON as before this input existed.

### Accepting a regression on purpose

Sometimes a change is clearly the right trade: one metric moves the wrong way while the
rest improve enough to cover it. The gate must still show that move — but a failed run
never publishes a baseline, so without a way to adopt the trade-off every later week would
fail against a baseline nobody can reach any more.

An on-demand run can accept the trade-off explicitly. Dispatch it on the **default
branch**, with no `depth_params`, no `dem_params`, no `ortho_params` and no
`optimize_params`, and a reason of at most 200 printable characters:

```sh
gh workflow run quality-bench.yml --ref main \
  -f dataset=aerial-nadir \
  -f accept_regression="depth defaults: ortho offset +0.10 m, every other metric improved"
```

An accepted run differs from a normal one in these ways, and in no others:

- the verdict is **still computed and still reads FAIL** — the report names every
  regressed metric with previous → current and its limit, headed `FAIL (accepted)`;
- the **job does not fail** on it, and the run **publishes its metrics as the new
  baseline**, so next week compares against the numbers this trade-off produced;
- the reason, the **dispatching actor**, the run id and the exact accepted moves are
  written into the metrics JSON under `accepted_regression`, and repeated in an
  **Accepted regression** section of the report — the published baseline explains
  itself months later.

The input is refused with an error, and the run fails before reporting, when it is
combined with `depth_params`, `dem_params`, `ortho_params` or `optimize_params` (an
experiment measures a configuration and is never a baseline), or when the run is not on
the default branch. That
second rule matters: a feature branch must never move the baseline the whole project is
measured against, so the accepting run is dispatched on `main` *after* the change is
merged.

Every schedule-triggered run has no dispatch inputs at all, so its behaviour is unchanged.

## The datasets

| Name | Flight | Images | Reference products | Licence |
|---|---|---|---|---|
| `aerial-nadir` | nadir drone | 102 | orthomosaic + DSM + dense cloud, from the publisher's own OpenDroneMap run | CC BY 4.0 |
| `terrestrial-laser` | oblique handheld DSLR | 42 | registered terrestrial laser scan (ETH3D `terrains`) | CC BY-NC-SA 4.0 |
| `gcp-rtk` | nadir RTK drone | 176 | 5 surveyed GCPs (35 image observations) + a 5-point survey CSV | GPL-3.0 |
| `odm-brighton-beach` | DJI drone | 18 | none (the fixture reads no reference) | BSD-2-Clause |

`terrestrial-laser` scores accuracy and completeness against the laser scan. ETH3D also
publishes per-image occlusion masks, in a separate archive this benchmark does **not**
download; accuracy is therefore scored over the whole scan and is a lower bound, because a
correct reconstruction of a surface the scanner could not see counts as an error.
Completeness is unaffected. `DATASETS.md` records why the masks are not applied.

`terrestrial-laser` is ETH3D's `terrains` training scene. Its non-commercial licence
permits downloading it to evaluate; it does not permit redistribution, so the job downloads
it in CI and never commits or publishes it. If this project's use ever becomes commercial,
drop that dataset from the run — the workflow treats each dataset as its own job for
exactly that reason.

`DATASETS.md` has the full survey, including the datasets that were considered and
rejected.

## Adding a dataset

1. Find images plus a reference product from the same publisher, under a licence that
   permits downloading for evaluation.
2. Add an entry to `datasets.json`. Every file that is downloaded needs its publisher URL,
   its SHA-256 and its exact byte count; the byte count is checked first so a truncated
   download fails before it is hashed. Reference files that come out of an archive name the
   archive member in `archive_member`, and a file served by the same archive as another
   reference sets `from_archive` to that reference's `path` so the archive is fetched once.
3. Document the survey in `DATASETS.md` — the licence, the flight type, what the reference
   actually is, and why this dataset and not the alternatives.
4. Check the manifest without touching the network:
   `python3 tools/bench/run_bench.py --dataset <name> --list`.
5. Run it once locally to confirm the archive layout matches the manifest. The
   `expected_images` count is checked against what the archive actually extracts, so a
   wrong glob fails immediately rather than producing a score over a partial set.

A dataset with no reference product works: the reference-free metrics run on their own and
the report says in its provenance block that no reference metric ran, rather than omitting
the rows.

To add the dataset to the weekly run, add its name to the `dataset` input's `options` list
in the workflow. It is picked up automatically once the manifest has it, because the plan
job derives the matrix from the manifest.

## Layout

```
tools/bench/
  DATASETS.md          the survey: what was evaluated, chosen, licensed and rejected
  datasets.json        the manifest: URLs, SHA-256, byte counts, reference members
  run_bench.py         download, verify, extract, run the pipeline, call the metrics
  metrics.py           the metric maths (numpy only) plus lazily-imported readers
  report.py            Markdown, the side-by-side PNG, and the regression verdict
  accept_regression.py the manual escape hatch: record and adopt an accepted regression
  is_experiment.py     classify a metrics file as a control run or an experiment
  thresholds.json      the regression policy
  tests/               unit tests for the metrics and the verdict
```

## The small fixture

`odm-brighton-beach` is 18 geotagged DJI photographs from an OpenDroneMap sample
repository, pinned to one commit and one archive hash. It is the fixture behind
[`quality-fixture.yml`](../../.github/workflows/quality-fixture.yml), which runs on pull
requests that touch alignment, matching, feature detection or the bench itself, and on
`main`. It is small enough for a regular runner (the job is meant to finish in well under
20 minutes) and runs the default pipeline: MatchPhotos, AlignCameras, BuildDepthMaps,
BuildPointCloud, BuildDem, BuildOrthomosaic. Only the dense stages are shrunk (see
`param_overrides_reason` in the manifest); registration runs at the engine's defaults.

What the job records and does with it:

| Quantity | Treatment |
|---|---|
| Cameras registered | **Gated.** Must be at least `gate.min_cameras_registered` in `datasets.json`. The floor may be raised in a pull request and is never lowered: the job compares it with the default branch's manifest and fails on a lower value. |
| Reprojection RMS (engine's and the independent re-projection) | Reported |
| Wall time per stage | Reported |
| Peak resident memory per stage | Reported (see the note in the report on how it is read) |
| MatchPhotos breakdown | Reported: detection, description, pair selection, descriptor matching, geometric verification |

The breakdown comes from the engine's Debug-level timing lines. The CLI prints them when
`ALPHASHAPE_LOG_LEVEL=debug` is set; unset, its output is unchanged. Detection and
matching run on several threads, so their parts are measured as thread time summed over the
workers and the stage's wall time is shared out in proportion; pair selection and the later
stages are measured directly. `fixture_report.py` renders it:

```sh
ALPHASHAPE_LOG_LEVEL=debug python3 tools/bench/run_bench.py \
    --dataset odm-brighton-beach --work build/bench \
    --json build/bench/metrics-odm-brighton-beach.json
python3 tools/bench/fixture_report.py --dataset odm-brighton-beach \
    --metrics build/bench/metrics-odm-brighton-beach.json --log build/bench/cli.log
```
