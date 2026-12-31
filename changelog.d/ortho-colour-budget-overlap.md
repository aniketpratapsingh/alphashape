Fixed

- **BuildOrthomosaic: full resolution kept under a tight memory budget.** The
  memory plan charged the colour-correction pass as if every photograph saw
  every sampled point (about 2 GB for a 214-photograph survey), which used up
  most of a small machine's budget and made the automatic resolution fall back
  to a coarser cell, or refuse the run. The charge now follows how deeply the
  photograph footprints overlap, but only for a run that the old charge would
  have coarsened or refused (a run that already fitted keeps its block layout
  exactly), so a run the tiled pipeline can build keeps the
  requested or default resolution. When the last-resort coarsening is still
  needed, the warning now names the largest part of the plan and gives the
  predicted peak and the budget.
