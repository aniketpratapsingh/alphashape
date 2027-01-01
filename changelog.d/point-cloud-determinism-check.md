Changed

- **Reproducibility is documented and tested.** Depth maps and the fused point
  cloud are bit-identical across thread counts and repeat runs on one machine; a
  new test guards this, and the quality-fixture workflow now rebuilds the cloud at
  several thread counts and fails if any export differs from the run's own.
  Results can still differ in the last bits between CPU models (see
  `LIMITATIONS.md`).
