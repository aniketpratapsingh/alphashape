Added

- **GPU Hamming matching.** The exact brute-force descriptor matcher now runs its 2-nearest-neighbour search on the Vulkan device when one is available and the search is large (at least 2048 x 2048 descriptors, at most 400 000 per side). The matches are identical to the CPU scan's; the ratio test, cross-check and ordering stay on the CPU, a device failure falls back to the CPU and is counted, and `ALPHASHAPE_GPU=0` turns the device path off.
