Fixed

- **Scratch trees: two live trees with one job id no longer share a directory.**
  Two out-of-core products held at once in one process (a second orthomosaic or
  DEM built or loaded while the first is still open) used the same
  `<job-id>-<pid>` scratch tree, so the later one overwrote the earlier one's
  tiles and the first to be released removed the other's. A taken name now gets a
  numeric suffix.
