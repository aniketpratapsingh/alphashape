Fixed

- **No abort at exit when a project outlives `main()`.** The process-wide memory
  budget was an ordinary function-local static, so a document or store that was
  destroyed during static destruction (a fixture or application singleton that
  first used the budget after it was created) handed its cache permit back to a
  budget that was already gone and the process died with `mutex lock failed:
  Invalid argument` after all work had finished. The budget now lives for the
  whole process.
