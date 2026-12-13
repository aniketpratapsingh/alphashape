Added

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
