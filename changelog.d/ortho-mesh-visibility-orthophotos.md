Added

- **Mesh visibility for the orthomosaic; per-camera orthophotos.** BuildOrthomosaic has a
  new opt-in `visibility` parameter (`"surface"` default, `"mesh"`): with `"mesh"` the
  chunk's mesh is rasterised into a per-camera depth buffer and a ground point hidden
  behind any triangle (a wall or overhang a height field lacks) is left uncovered, on
  top of the surface occlusion test. New task ExportOrthophotos writes one orthorectified
  image per camera, `<stem>_<camera label>.tif` (or `.png` with `image_format="png"`),
  cropped to the camera's footprint, RGBA with alpha 0 where the camera does not see the
  surface, plus a world file. It takes the surface from the DEM, the mesh or the dense
  cloud (`surface_data`) and accepts the same `visibility` option. Defaults are
  unchanged: with `visibility` unset BuildOrthomosaic output is byte-identical.
