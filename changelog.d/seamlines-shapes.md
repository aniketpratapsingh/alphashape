Added

- **BuildSeamlines task and seamline editing.** `BuildSeamlines` writes the orthomosaic's
  seams to the shape layer "seamlines" as polylines (one per boundary between two
  cameras' regions, attributes `left_camera` / `right_camera`, simplified to half a cell),
  as `chunk.buildSeamlines()`. Shapes drawn into the same layer are hard constraints: a
  polygon with a `camera` attribute assigns its interior to that camera, a polyline with
  `left_camera` / `right_camera` pins a seam along itself, and the task re-blends only
  the processing blocks near the edit (new `BuildOrthomosaic` parameters
  `seamlines_layer`, `seamlines_base`, `seamlines_edit_radius`). `refine_seamlines`
  "content" / "roof_edges" re-solves the seams at full resolution, the latter pulling
  them onto DEM discontinuities (`seam_roof_edges`, `roof_gradient_threshold`);
  `roof_edge_interpolation` straightens building tops in the working DEM copy. All new
  behaviour is opt-in and off by default: the default `BuildOrthomosaic` output is
  byte-identical.
