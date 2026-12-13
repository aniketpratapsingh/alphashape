Added

- **Resume interrupted builds.** `BuildDepthMaps`, `BuildModel`, `BuildDem` and
  `BuildOrthomosaic` take a new `resume` parameter (default off). A cancelled or
  killed run keeps a progress file in a scratch folder named after the project, the
  task and its settings, and a later run with `resume` on continues from the finished
  cameras, phases and sweep blocks, tiles, or blocks instead of starting over, with
  the same output as an uninterrupted run. The folder survives an application restart
  (the startup sweep keeps it while its progress file is under seven days old), is
  discarded when the run changes settings or inputs, and is removed on success. The
  Queue dock offers **Resume** for a cancelled job of such a task, which queues it
  again with the same settings. The per-task granularity is in LIMITATIONS.md.

Changed

- **BuildOrthomosaic: cancelling now ends the job as Cancelled.** The block loop threw
  a plain error on a cancel request, so the job queue showed it as Failed.
