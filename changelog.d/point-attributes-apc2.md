Added

- **Point-cloud attributes.** `PointCloud` now carries per-point `selected` flags and
  `source_camera` ids next to `classes`; the project sidecar gains an `APC2` revision
  for them (clouds without the new attributes still write byte-identical `APC1`, and
  both are read). Adds LAS 1.2 / 1.4 class-code mapping, class name parsing and
  attribute-size validation.
  LAS 1.2 export maps Car and Manmade to Unclassified (1.4 uses codes 64 / 65).
