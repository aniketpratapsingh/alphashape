Changed

- **MatchPhotos: faster descriptor matching (identical results).** The
  brute-force Hamming scan now works on cache-sized blocks of train descriptors,
  runs a single chunk when it is already inside a parallel region instead of
  repeating per-thread column state, and pair batches are four per thread so the
  schedule balances uneven pairs. The sparse estimated-lens re-verification
  pass runs its pairs in parallel. Matches, inliers and registration are
  unchanged.
