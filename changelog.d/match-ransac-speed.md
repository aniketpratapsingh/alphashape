Changed

- **Photo matching: faster geometric verification.** The fundamental and
  essential RANSAC loops used to verify each candidate pair now stop scoring a
  hypothesis as soon as it can no longer beat the best one so far, skip the
  second-view error for points already rejected by the first, and draw samples
  without re-initialising the index table on every iteration. The chosen model,
  inlier set and iteration count for a given seed are unchanged.
