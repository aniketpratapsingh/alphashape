Added

- **BuildUV: orthophoto, adaptive orthophoto, spherical and camera mappings.**
  `mapping_mode` now accepts `orthophoto` (top-down projection, u east, v
  south), `adaptive_orthophoto` (near-horizontal faces share one top-down
  chart, walls use the generic charts; works with `page_count`), `spherical`
  (equirectangular around the model centre, seam faces pulled to the image
  edge) and `camera` (projection through the new `camera_label` parameter,
  falling back to the next aligned camera for faces it cannot use). The
  default stays `generic` and its output is unchanged. No project-format
  change: the layouts use the existing UV tables, so any version that opens
  textured projects opens these.
