Added

- **Texture bake on the GPU (opt-in).** The per-texel colour pass, the hole fill
  and the gutter dilation of `bake_texture` can run as Vulkan compute kernels
  (`bake_texel`, `bake_fill`). It is off by default because it samples in single
  precision and so differs from the CPU page by about one grey level (mean); set
  `ALPHASHAPE_BAKE_GPU=1` to enable it. Unsupported inputs (more than 16 views,
  pages over 8192, very large photographs) and any device failure fall back to the
  CPU bake, and failures are counted by `gpu::failure_count()`.
