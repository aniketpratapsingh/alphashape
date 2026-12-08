Added

- **BuildTexture: texture transfer and assigned images.** New opt-in parameters
  `transfer_texture` (carry another model's texture pages onto this model's UV layout
  by closest-surface sampling, so the two models may have different topology),
  `source_model`, `transfer_uv` (copy the source layout when the faces match, with a
  clear face-count error otherwise) and `use_assigned_images` (the chunk meta entries
  `AssignImage/<first>-<last>` force a camera, named by id or label, as the only view
  of those faces). All default to off, so existing output and ImportModel are unchanged.
