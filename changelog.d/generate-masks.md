Added

- **Mask generation (`GenerateMasks`).** Builds per-camera masks from a photo's
  alpha channel (`alpha`), a mask file per photo (`file`, with `{filename}`,
  `{camera_label}` and `{index}` in the template, bilinear resample, threshold
  128), the backdrop colour (`background`, corner median or a given colour, with
  a Euclidean `tolerance`) or the silhouette and depth band of a model
  (`model`). `operation` replaces, unions, intersects or subtracts from the
  existing masks and `fix_coverage` closes small holes. Adds the alpha-preserving
  `read_image_rgba` decode, a perspective z-buffer (`render_depth` and
  `render_mask`) and a Workflow menu entry. The `ai` and `defocus` modes are not
  available yet.
