Added

- **CLI: `--time-budget` and `--save-on-cancel` for resumable long tasks.**
  `alphashape-cli` can cancel a task when a wall-clock budget elapses (or on
  SIGINT/SIGTERM when either opt-in flag is given) and, with
  `--save-on-cancel`, save the project and exit with code 3 (partial,
  resumable) so a later run with `resume=true` continues from the finished work.
  Both flags default off; without them a cancelled task still fails with exit
  code 1. The scale-validation workflow now chains the depth-maps stage across
  up to six jobs using these flags, judging the stage by summed wall time and
  maximum peak memory.
