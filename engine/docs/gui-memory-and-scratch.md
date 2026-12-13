# Memory and scratch in the GUI

## The Queue pane

View > Queue shows every job of the session as a table.

| Column | What it shows |
|---|---|
| Task, State, Progress | The task, pending / running / succeeded / failed / cancelled, and the overall percent |
| RAM | While the job runs: how far this process's resident memory has grown since the job started. Next to it, the estimate made when the job began (`est. 3 GB (cold model)`, or `(measured)` once the task has three recorded runs in this project). A finished job keeps the peak it reached (`peak 2 GB`) |
| Scratch | The size of the scratch folders the job created, measured on a background thread at most every few seconds |
| Status | The stage while running; the failure text for a failed job |

When the task's own rule would take its out-of-core path under the memory limit now in force
(BuildDem, BuildPointCloud, BuildDepthMaps and BuildOrthomosaic have one), the RAM cell ends with
`out-of-core`; the tooltip gives the in-memory working set the rule compared with the limit. The
figure comes from the same constants and comparison the tasks use, applied to the sizes the
estimator derives for the chunk, so it is a prediction: a DEM or orthomosaic that has no grid yet
is sized from the cameras and the dense cloud.

The growth figure is the whole process's resident memory, sampled about once a second while a
job runs. It includes anything else the application did in that time.

## A job that ran out of memory

A job that fails because a memory request does not fit the limit ends with

    memory budget exceeded: need 12.4 GB, budget 8.0 GB

in its Status cell. Select it and press **Retry with lower settings...**: the task's dialog opens
with the job's settings and the task's out-of-core switch turned on (`out_of_core` = `on`, or
`depth_storage` = `disk` for BuildDepthMaps). Change anything else you want and run it again.

## Preferences > Advanced

* **Memory limit** (MB, Automatic = 0). The most memory a job may plan to use. Automatic takes a
  share of the machine's memory. A change applies to jobs started after it. The environment
  variable `ALPHASHAPE_MEMORY_LIMIT_MB` overrides this setting; while it is set, the dialog says
  so and shows the value in force.
* **Scratch soft limit** (MB). A job whose scratch folder grows past it logs one warning and
  keeps running. Applies to scratch folders created afterwards.
* **Clear scratch...** removes scratch folders left behind by jobs that no longer run, from the
  temporary directory and from the open project's `.files/scratch`, after a confirmation. A
  folder whose owning process is alive is never removed, and neither is one touched in the last
  ten minutes.
