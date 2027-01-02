Fixed

- **GPU: a failure before a transfer is submitted no longer switches the GPU
  off.** If a buffer or image copy failed after its fence was created but
  before the first submit, the cleanup that runs when buffers are destroyed
  waited the full fence timeout on that never-submitted fence, then marked the
  device lost for the rest of the process. The transfer and ring fences now
  start signalled, so a fence with no work queued counts as idle.
