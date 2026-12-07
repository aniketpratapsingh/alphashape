Added

- **BuildModel: volumetric masks.** New opt-in `volumetric_masks` (default off, output unchanged), `mask_carve_dilation` (default 0) and `min_carve_votes` (default 2) parameters. For `source_data="depth_maps"`, voxels seen through masked pixels by at least `min_carve_votes` views, and not lying on or behind a surface measured by an unmasked view, are carved out as free space, so masked objects leave no surface. Other sources raise a ValueError.
