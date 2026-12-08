Added

- **BuildTexture: normal, occlusion and displacement maps.** New `texture_type`
  parameter (`diffuse` by default, so default output is unchanged) bakes a
  tangent-space normal map, a ray-cast ambient-occlusion map (`occlusion_rays`,
  `occlusion_radius`, default 0.05 x the bounding-box diagonal) or a per-chart
  displacement map from the geometry alone, page by page over multi-page
  layouts. `use_occlusion_texture` also bakes the occlusion map beside the
  colour pages (off by default). Maps are stored in the project as new optional
  `<texture_map>` elements; projects without maps are written byte-identically,
  and older files load unchanged. Files that carry maps can only be read by this
  version or later (earlier readers ignore the extra elements and drop the maps).
