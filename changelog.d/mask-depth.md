Added

- **Masks in depth maps.** `BuildDepthMaps` gains `apply_masks` (default on)
  and `filter_mask` (default off). A masked reference pixel gets no depth
  (depth -1, cost 2.0); masked samples, in the reference window or on a
  neighbour, leave the matching cost, which is normalised by the samples that
  remain; `filter_mask` also drops a pixel when at least half of the samples
  supporting it were masked. The GPU PatchMatch kernels take the mask as a
  packed one-byte-per-pixel buffer and follow the same path as the CPU. Depth
  maps built with masks get their own reuse fingerprint, so editing a mask
  rebuilds the affected maps. New `mask::depth_mask_removal` is the meshing
  hook that drops a camera's depth samples for voxels seen through masked
  pixels.
