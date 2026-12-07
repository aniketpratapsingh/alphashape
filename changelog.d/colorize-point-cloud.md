Added

- **ColorizePointCloud task.** `chunk.colorizePointCloud(source_data="images", cameras=[], keep_colors=False)` colours the point cloud from the photographs (each point is blended from its best three views by view-angle and border weight, with occluded views rejected by a low-resolution depth buffer of the cloud itself) or, with `source_data="orthomosaic"`, from the active orthomosaic by plane position. `keep_colors=True` keeps existing colours and fills only the rest. New explicit action: BuildPointCloud output and every default are unchanged.
