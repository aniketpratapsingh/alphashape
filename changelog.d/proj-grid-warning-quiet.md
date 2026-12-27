Fixed

- **PROJ no longer prints missing-grid warnings during a transform.** Listing the
  candidate datum operations for a pair instantiates grid-based operations a
  curated `proj-data` bundle may omit (for WGS 84 / GDA2020 it tries
  `au_icsm_GDA94_GDA2020_conformal_and_distortion.tif`, which the selected
  grid-free operations do not need). The engine already diagnoses a missing grid
  with an actionable error, so PROJ's default stderr messages for those expected
  probes are suppressed. A run on EPSG:7854 (GDA2020 / MGA zone 54) is quiet.
