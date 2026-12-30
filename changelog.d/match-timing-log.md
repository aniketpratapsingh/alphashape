Added

- **CLI: `ALPHASHAPE_LOG_LEVEL`.** Set it to `debug` (or `trace`) to print the
  engine's finer diagnostics. MatchPhotos now logs, at Debug level, the wall time
  of each of its stages and a split of detection (decode, scale space, extrema,
  selection, description) and of matching (descriptor matching, geometric
  verification). Unset, the output and the results are unchanged.
