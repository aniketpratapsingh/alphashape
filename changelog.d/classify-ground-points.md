Added

- **ClassifyGroundPoints task.** `chunk.classifyGroundPoints(max_angle=10, max_distance=1, max_terrain_slope=10, cell_size=50, erosion_radius=0, source_class="Unclassified", return_number=0, keep_existing=False, algorithm="axelsson")` labels the bare-earth points of the dense cloud as class Ground with Axelsson adaptive TIN densification (default) or a cloth simulation filter (`algorithm="csf"`). It is a new explicit action (one undoable class edit): BuildPointCloud output and every default are unchanged, and the new algorithms are opt-in.
