Fixed

- **BuildDem: memory no longer grows with the number of depth pixels or cloud
  points.** The builder gathered every plane-frame sample (40 bytes each) into
  one array before choosing the extent and resolution, so a 524-photo block
  reached 12.4 GB resident in the DEM stage against a 1.5 GB budget even
  though the raster itself was already built tile by tile. Samples are now kept
  in memory up to a cap derived from the memory limit (about 2%, 16 to 256 MiB)
  and the rest are written to a scratch file. The robust extent and the
  automatic resolution are computed from streamed passes that give exactly the
  values the in-memory code gives, and the store-backed build redistributes the
  samples into one file per output tile and reads one tile's samples at a time.
  A build whose samples fit under the cap, and every build without a memory
  limit, runs the previous code unchanged. A build whose samples spill always
  uses the store-backed path unless `out_of_core=off` is set, which reads them
  back.
