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

## Measured results

First run on `main` (workflow run 49162778584, 4-vCPU GitHub runner, 12 GB
limit). Every budget was met and no stage left scratch behind, but **the run did
not exercise the full block**: `AlignCameras` registered only 13 of the 524
photographs (RMS 0.93 px; georeferenced from the 13 with RMS 19.4 m), so every
later stage worked on 13 cameras. The memory numbers below therefore describe a
13-camera block, not a 524-camera one, and say nothing yet about the out-of-core
paths at the intended size.

| stage | seconds | peak MB | budget MB | scratch left | result |
| --- | ---: | ---: | ---: | ---: | --- |
| align (524 photographs, 13 registered) | 6721 | 3453 | 6144 | 0 | met |
| depth maps (13 maps, downscale 4) | 695 | 780 | 8192 | 0 | met |
| point cloud (613,358 points) | 15 | 762 | 8192 | 0 | met |
| mesh (17,929 faces, out of core) | 21 | 623 | 2048 | 0 | met |
| DEM (992 x 1298 cells) | 54 | 881 | 1536 | 0 | met |
| orthomosaic | 761 | 1475 | 2048 | 0 | met |

The alignment stage took 1 h 52 min of the run; the align peak (3.4 GB) is the
only figure measured against the full 524-photograph input. A meaningful scale
measurement of the later stages needs the block to register (for example with
different `MatchPhotos` settings through `SCALE_SET_MatchPhotos`, or after the
alignment itself is improved).

### Full-block run with the depth stage chained

Workflow run 51938347877 (`stages=all`, 4-vCPU GitHub runner, 12 GB limit, 524
photographs). A single job cannot hold the depth stage, so it ran as five
chained links of at most 18,900 s each (`--time-budget`, `--save-on-cancel`,
exit code 3, resumed through the saved project); a sixth link was skipped
because the fifth finished the stage. The alignment registered 507 of the 524
photographs (the bar is 498). Wall time of the depth stage is the sum of its five links.
The DEM and orthomosaic stages were run separately against the saved project of this
run (`stages=dem` and `stages=ortho` with `from_run=51938347877`), because in the
original run the DEM stage was over its memory budget and the orthomosaic stage
was stopped by the 350-minute job limit before it finished; both were fixed
afterwards.

| stage | run | seconds | peak MB | budget MB | result |
| --- | --- | ---: | ---: | ---: | --- |
| align (507 of 524 registered) | 51938347877 | 8093 | 3452 | 6144 | met |
| depth maps (505 maps, 5 links) | 51938347877 | 86839 | 1594 (largest link) | 8192 | met |
| point cloud (82,495,372 points) | 51938347877 | 553 | 2892 | 8192 | met |
| mesh (322,037 faces, out of core) | 51938347877 | 1116 | 981 | 2048 | met |
| DEM (10984 x 6700 cells) | 52180559833 | 2796 | 593 | 1536 | met |
| orthomosaic (1581 blocks) | 52297643636 | 13305 | 1587 | 2048 | met |

Every stage is within its memory budget on the full block and left no scratch
behind. The depth stage is the only one that needs more than one job: its five
links sum to 86,839 s (about 24 h), against a 6 h limit per job. Wall time varies
between runners: wall time differed by about 35 % between
runners in the runs observed, so the seconds above are one observation, not a bound.
