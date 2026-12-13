Added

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
