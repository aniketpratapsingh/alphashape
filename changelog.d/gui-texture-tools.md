Added

- **GUI texture tools.** The viewport has a texture layer combo (Diffuse, Normal, Occlusion, Displacement, taken from the model's texture maps and composited into the displayed page on the CPU) and a UV overlay (chart outlines, texel-density heat map, fill ratio and overlap readout; View > Show UV Layout). Model > Assign Images... pins faces to a camera through the `AssignImage/<faces>` entries that `use_assigned_images` reads, as one undoable edit. Remove Lighting is not part of this change. Defaults and saved projects are unchanged.
