Fixed

- **BuildDem out-of-core: large holes no longer take a one-sided rim fill.**
  Holes wider than a per-tile window can see (coarse EDT over 64 cells) go
  wholly to a whole-grid coarse pass instead of having their rim filled from one
  partial window; smaller holes still fill per tile with the halo. The coarse
  pass averages at least 2x2 fine cells per coarse cell (instead of one cell
  per store tile, which made a 512-cell tile an 8-bit coarse grid) and uses only
  measured cells, not values the per-tile fill had already written. The
  per-tile fill likewise masks its window to measured cells, so a fill written
  by an earlier tile cannot seed a cascade into later tiles. The
  store-backed DEM agrees with the in-memory one on steep relief with large
  holes spanning tile borders: at least 99.9% of cells outside the holes within
  1e-3 of the height range, and the hole fill within the documented bound.
