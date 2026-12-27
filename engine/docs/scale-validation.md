# Scale validation

The unit and benchmark suites run on blocks of tens to a hundred photographs.
Users process blocks of several hundred 18 MP frames, and the out-of-core paths
(depth maps, point cloud, mesh, DEM, orthomosaic) exist so that such a block fits
in memory. The scale run checks that claim on a real block, stage by stage, on a
16 GB GitHub runner.

## What it runs

- **Photographs.** The `images/` directory of the OpenDroneMap `odm_data_zoo`
  repository, pinned to one commit: 524 JPEGs of 4896 x 3672 pixels (about 3.7 GB),
  with GPS in the EXIF headers. The data is released under CC0-1.0; thanks to the
  OpenDroneMap project for publishing it. Nothing is committed here: the runner
  downloads the commit's source tarball, writes only the photographs, and checks
  every file's size and git blob SHA-1 against `tools/scale/odm_zoo_images.txt`.
  Fetched files get a fixed modification time, so the input hash and depth-map
  fingerprints stay identical across the jobs that fetch them again.
- **Pipeline.** Six stages, each its own job, the project handed on as a
  compressed artifact:

  | stage | tasks | parameters other than the defaults |
  | --- | --- | --- |
  | `align` | create project, `MatchPhotos`, `AlignCameras` | `keypoint_limit_per_mpx=250` |
  | `depth` | `BuildDepthMaps` | `downscale=4` ("medium" quality), `resume=true` |
  | `cloud` | `BuildPointCloud` | |
  | `mesh` | `BuildModel` | `out_of_core=on` |
  | `dem` | `BuildDem` | |
  | `ortho` | `BuildOrthomosaic` | |

  `downscale=4` is what a user running a block of this size picks, and is the
  task default. The 250 keypoints per megapixel are the density the quality
  benchmark uses on a 16 GB runner; at the task default of 1000 the keypoints of
  524 frames do not fit beside the memory limit. Extra settings for a task come
  from the environment of `tools/scale_run.sh`, as `SCALE_SET_<Task>="key=value ..."`.
- **Chained depth stage.** Depth maps of the full block take longer than one
  runner job allows (the job limit is 6 h). The depth stage therefore runs as up
  to six chained jobs (`depth1` to `depth6`): each invokes the CLI with
  `--time-budget 18900` (5 h 15 min) and `--save-on-cancel` on `BuildDepthMaps`
  with `resume=true`. A link stopped by its budget saves the project with the
  depth maps finished so far and the task's resume/checkpoint folder under
  `<project>.files/scratch`, exits 3 (partial, resumable), and the next link
  downloads that project, continues from the finished cameras, and repeats. The
  chain stops as soon as a link exits 0; the point-cloud job depends on all six
  links and selects the artifact of the link that completed. The artifact packer
  excludes scratch except the `resume-*` checkpoint folder a partial link keeps;
  a completed stage still leaves scratch empty. The scratch measurement ignores
  that folder only on a partial (exit 3) link.
- **Memory limit.** Every stage runs with `ALPHASHAPE_MEMORY_LIMIT_MB=12288`. The
  design target is a 16 GB machine; a runner has 16 GB in total and the operating
  system needs part of it, so the limit and the budgets below are scaled down.

## Budgets

`tools/scale/budgets.csv` holds the peak resident memory (process tree, sampled
every 200 ms) each stage may reach:

| stage | budget |
| --- | ---: |
| align | 6 GB |
| depth maps | 8 GB |
| point cloud | 8 GB |
| mesh (out of core) | 2 GB |
| DEM | 1.5 GB |
| orthomosaic | 2 GB |
| any stage | 12 GB |

A stage also fails the run when it exits non-zero, or when anything is left in
its scratch directory (`<project>.files/scratch` and the run's temporary
directory) after a successful run. A chained stage is judged by the sum of its
links: wall seconds add up, the peak is the largest link's peak, and the exit
code and product counts are the last link's. A partial link (exit 3) is allowed
only before a link that completes with exit 0.

## Running it

On GitHub, from the Actions tab or

```
gh workflow run scale.yml --ref <branch>
```

Inputs: `max_images` (use only N photographs; a small N makes a smoke run),
`select` (how `max_images` picks them: `nearest`, the N nearest the first
photograph by GPS, a compact patch, the default; or `first`, the first N in
filename order, which is one flight line of the block) and `keypoints`. The
final job uploads `results.csv`, the budgets, and the tail of every stage log,
and writes the verdict table to the run summary.

Locally, with a built `alphashape-cli`:

```
export ALPHASHAPE_CLI=/path/to/alphashape-cli
tools/scale_run.sh --fetch scale-data/images
tools/scale_run.sh --stage align --project scale-work/site.psx --images scale-data/images
tools/scale_run.sh --stage depth --project scale-work/site.psx
...
python3 tools/scale/check_results.py scale-results/results.csv
```

Each stage appends a row to `scale-results/results.csv`:
`stage,seconds,peak_mb,project_bytes,scratch_bytes_after,scratch_files,points,faces,dem_cells,cameras,exit_code`.
A chained stage appends one row per link (all with the stage's name); the judge
aggregates them as described above. `tools/measure_rss.sh <csv> -- <command>` is
the memory sampler on its own.

## CLI cancellation flags

`alphashape-cli --project <file.psx> --task <Task>` accepts two opt-in flags for
long tasks that support resuming:

- `--time-budget <seconds>` cancels the task (through its progress cancellation
  hook) when the wall-clock budget elapses. SIGINT and SIGTERM are handled as a
  cancel request when either opt-in flag is given. Off by default; a task without
  the flags behaves as before.
- `--save-on-cancel` saves the project when the task is cancelled (by the budget
  or a signal) before exiting. The exit code is 3 ("partial, resumable") when
  the saved project can be continued; without this flag a cancellation is still
  an error with exit code 1. With `resume=true` on `BuildDepthMaps` the saved
  project keeps the finished maps and the checkpoint folder, and a later run
  with `resume=true` continues from them.

Example depth link:

```
tools/scale_run.sh --stage depth --project scale-work/site.psx \
  --time-budget 18900 --save-on-cancel
# SCALE_SET_BuildDepthMaps="resume=true"
```

## Tests

`engine/tests/scale/test_scale.cpp` holds three tests, labelled `scale` and
skipped unless `ALPHASHAPE_SCALE_DATA` names a results CSV:

- `Scale.StagesWithinBudget`: every stage ran, exited 0, and stayed within its budget.
- `Scale.NoScratchLeak`: no bytes or files left in scratch after any stage.
- `Scale.DeterministicAcrossRuns`: with a second run's CSV in
  `ALPHASHAPE_SCALE_DATA_B`, the point, face, DEM-cell and camera counts of every
  stage are equal.

Select them with `ctest -L scale`. The same budgets are applied by
`tools/scale/check_results.py`, which the workflow uses (the workflow does not
build the test binary).
