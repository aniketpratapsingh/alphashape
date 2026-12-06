Added

- **CalculatePointNormals task.** `chunk.calculatePointNormals(neighbours=12, orient=True)` fits a plane to each point's nearest neighbours and orients the normals towards the contributing camera when the cloud records `source_camera`, else consistently with the highest point facing +Z (a minimum-spanning-tree walk over the neighbour graph). `chunk.alignPointNormals(camera)` flips all normals to face a camera and `chunk.invertPointNormals()` negates them. New explicit actions: BuildPointCloud output and every default are unchanged.
