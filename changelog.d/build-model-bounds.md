Fixed

- **BuildModel: reconstruction volume.** The chunk region is now the meshing
  volume for every `source_data` (it was ignored for depth maps), and without a
  region the volume is a robust per-axis extent of the tracks or cloud. A large
  aerial block no longer meshes with a voxel taller than its terrain relief.
  Output changes only when a region is set; scenes without one keep their volume.
