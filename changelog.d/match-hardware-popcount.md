
Changed

- **Photo matching: faster descriptor matching.** The brute-force matcher
  now uses hardware popcount (AVX2 or popcnt on x86-64, NEON on arm64),
  chosen at run time from the CPU, so release binaries still run on older
  processors. The forward and cross-check searches also share one pass over
  the distance matrix instead of computing it twice. Every match list, its
  order and every tie-break are unchanged.
