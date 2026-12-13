Added

- **BuildPointCloud: out-of-core fusion.** A new `out_of_core` parameter
  (`auto`, `off` or `on`, default `auto`) fuses the depth maps into an on-disk
  point cloud store instead of one in-memory cloud, so a dense cloud larger than
  the memory budget can be built. The back-projected samples go through an
  external sort keyed by voxel cell and each cell is reduced with the in-memory
  arithmetic, so the stored cloud has the same points, attributes and order as
  the in-memory result. `auto` switches on only when the estimated point data
  exceeds a quarter of the memory budget, so a cloud that fits keeps its
  byte-identical output. `ExportPointCloud` (PLY, LAS, LAZ) and project save
  stream from the store, a large point cloud in a project loads as a store, and
  the Python `Chunk.point_cloud_chunks(max_points)` iterator walks it in slices.
  Tasks that read the point vectors load the cloud they work on, with a logged
  warning; `uniform_sampling` needs the whole cloud, so `on` refuses it and `auto`
  stays in memory.
