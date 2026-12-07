Added

- **BuildModel: graph-cuts meshing.** New opt-in `algorithm="graph_cuts"` (default `"auto"`
  keeps today's choice per source, output unchanged) with `graph_cuts_max_points`,
  `graph_cuts_smoothness` and `graph_cuts_weak_support`. The oriented point cloud or tie points
  are tetrahedralised (new exact 3-D Delaunay with `orient3d`/`insphere` predicates) and the
  cells are labelled inside/outside by a visibility min-cut with a weak-support term. The
  push-relabel max-flow of the orthomosaic seamline labelling now lives in
  `base/algorithm/maxflow` and is shared (seamline output is unchanged).
