Added

- **`bridge_registration` for AlignCameras (on by default).** When no camera
  can be resected (each camera is verified against its neighbours but no point
  is seen by three views, as on a block with little overlap) the solver used to
  stop after the initial pair. A camera verified against at least two registered
  cameras is placed from those pair geometries, then refined by bundle
  adjustment. The log reports how many cameras were placed this way. Pass
  `bridge_registration=off` to restore the old stopping rule.
