Added

- **RemoveLighting task (texture delighting).** Fits a second-order spherical-harmonic
  shading model to each diffuse page against mesh-derived world normals, divides it out,
  mattes hard cast shadows with a Poisson solve over the shadow boundary, and blends the
  result by `strength` (default 0.5; 0 leaves the pages byte-identical). Available as
  `chunk.remove_lighting()` / `chunk.removeLighting()` and as Workflow > Remove Lighting.
  New task only: no existing output changes.
