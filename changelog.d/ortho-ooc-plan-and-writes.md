Fixed

- **BuildOrthomosaic out of core no longer runs in tiny blocks when the grid fits
  or when camera footprints are small.** A store-backed run whose whole-grid
  estimate fit the budget was planned at the `band_rows` default of 256 cells
  (12x11 blocks at 2851x2658) instead of the largest block side that fits; the
  `band_rows` default is now 0 (pick the largest fitting side, up to one block
  over the whole grid) and an explicit non-zero value still forces that side. The
  store memory model charges the cameras' summed footprints clipped to the
  busiest window instead of each reaching camera times the whole window, which
  had forced sparse/high-overlap flights into 256-cell blocks while their
  measured peak stayed flat. The output store's tile edge follows the block
  side, so a block writes aligned whole tiles rather than read-modify-writing a
  larger tile per quadrant. The orthomosaic now also honours
  `ALPHASHAPE_MEMORY_LIMIT_MB` like the other tasks and reports it in its error
  messages. Out-of-core output now uses those larger blocks, so pixels at block
  seams can differ slightly from earlier versions and sit closer to the
  whole-grid in-memory result. A resumed run keeps the block and store-tile
  layout the interrupted run was written with even if the memory limit changed.
