Added

- **AlignCameras: hierarchical alignment (opt-in).** New `group_size` parameter (default 0 = unchanged incremental alignment; 3 or more cuts the camera graph into groups of at most that many cameras, aligns each, merges the groups through their shared tracks and refines the result). Camera sets that cannot be merged are kept as chunk components, readable as `chunk.components`. Default alignment results are bit-identical.
