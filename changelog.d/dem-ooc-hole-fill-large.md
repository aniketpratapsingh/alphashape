Fixed

- **BuildDem out-of-core: large holes no longer take a one-sided rim fill.**
  A per-tile window stopped filling cells more than its halo from any valid cell
  and left them to the whole-grid coarse pass. The coarse pass now averages at
  least 8x8 fine cells per coarse cell (instead of one cell per store tile,
  which made a 512-cell tile an 8-bit coarse grid) and uses only measured cells,
  not values the per-tile fill had already written. The store-backed DEM agrees
  with the in-memory one on steep relief with large holes spanning tile borders:
  at least 99.9% of cells outside the holes within 1e-3 of the height range,
  and the hole fill within the documented bound.
