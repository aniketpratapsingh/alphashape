Fixed

- **Alignment places cameras that share no tracks with the registered ones.** When no
  camera could be resected (each camera is verified against its neighbours but no
  point is seen by three views, as on a block with little overlap) the solver stopped
  after the initial pair. A camera verified against at least two registered cameras
  is now placed from those pair geometries, then refined by bundle adjustment. The
  log reports how many cameras were placed this way.
