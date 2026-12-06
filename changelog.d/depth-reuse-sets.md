Added

- **BuildDepthMaps: set bookkeeping and `replace_active`.** Each depth-map set now records its revision, camera count, parameter hash (FNV-1a) and creation time in its metadata, and the new `replace_active` option (default off, so every run still adds a set) overwrites the active set in place instead. Reuse by content hash already existed (`reuse_depth`, default unchanged); projects saved earlier load unchanged. Tests in `test_depth_reuse.cpp` cover reuse, pose and mask invalidation, multiple sets and the project round trip.
