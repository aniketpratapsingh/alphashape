Fixed

- **A missing geoid grid is now an error everywhere.** PROJ builds a compound
  (horizontal + vertical) pipeline without the geoid grid and then applies no
  height shift, so camera and marker references in orthometric heights (for
  example EPSG:7854 + AHD, or WGS 84 + EGM96) were silently read as ellipsoidal,
  putting a block tens of metres off. `VerticalTransform::compound`,
  `ConvertReference` and the georeference step now fail with a message naming
  the grid and how to get it; `AlignCameras` logs it as a warning and leaves the
  chunk un-georeferenced. Behaviour with the grid installed is unchanged.
