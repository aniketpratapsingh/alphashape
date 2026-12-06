Added

- **GPU M-LDB descriptors (opt-in).** Descriptor extraction can run on the GPU, one 32-lane workgroup per keypoint, for either a host-built or a device-built scale space. It follows the same switch as the GPU scale space (`ALPHASHAPE_GPU_DOG=1` or `MldbParams::use_gpu`) and is off by default, so default output is unchanged. The kernel repeats the host arithmetic operation for operation (no fused multiply-add, exact division and square root), and the device test reports the exact share of identical descriptors and bytes. A device failure falls back to the host and is counted and logged.
