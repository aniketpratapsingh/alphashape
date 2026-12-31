Changed

- **BuildDepthMaps: faster patch-match search (performance).** The per-neighbour
  correlation kernel works on four window samples at a time with AVX2 on x86-64
  (chosen at run time from the CPU), takes the floor of a sample position without
  a library call, skips the edge clamps for samples whose four taps are inside the
  image, and no longer costs a candidate plane twice for the same pixel. Every
  depth, normal and confidence value is bit-for-bit unchanged. With
  `ALPHASHAPE_LOG_LEVEL=debug` the task now prints per-stage and per-phase wall
  times (view selection, decode, search setup/init/sweeps, filter, repair).
