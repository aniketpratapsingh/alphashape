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
- **Scale validation: `stages=dem` re-runs the DEM stage from an earlier run.**
  With `-f stages=dem -f from_run=<run id>` the workflow skips every earlier
  stage and starts the DEM stage from the `scale-project-mesh` artifact of the
  named run (kept 3 days), so a DEM change can be measured in under an hour.
  The default `all` is unchanged.
