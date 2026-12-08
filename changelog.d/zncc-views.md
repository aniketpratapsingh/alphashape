Added

- **BuildTexture: photoconsistency view selection (opt-in).** New
  `photoconsistency`, `zncc_window` and `min_zncc` parameters rank each face's
  candidate photographs by zero-mean normalised cross-correlation against the
  other views that see it, so a view spoiled by a transient occluder loses to
  the consensus. `photoconsistency` defaults to off, so default texture output
  is unchanged.
