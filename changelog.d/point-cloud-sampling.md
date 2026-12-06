Added

- **FilterPointCloud task and uniform sampling.** `chunk.filterPointCloud(point_spacing=..., source=[], target=[])` thins the active point cloud to one point per cubic cell (the point nearest the cell centre survives, confidence is merged by maximum; `source` limits thinning to the named classes, `target` prefers the named classes as survivors) as a single undoable edit. `BuildPointCloud` gains opt-in `uniform_sampling` (default false) and `points_spacing` (0 = the median distance to the 6th nearest neighbour); defaults leave existing output unchanged.
