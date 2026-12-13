Added

- **BuildTexture: out-of-core page baking.** New `out_of_core` (`auto`, `off` or
  `on`, default `auto`) and `bake_tile` (default 1024) parameters. With it on,
  each diffuse page is baked tile by tile into an on-disk page store, using the
  same per-texel colour code as the in-memory baker over a window with a halo, so
  no page-sized buffer is held; the per-face view assignment is read per tile
  from a table in scratch. `auto` switches on only when one page's in-memory bake
  would exceed a quarter of the memory budget, so a page that fits keeps its
  byte-identical in-memory result. Natural blending needs the whole page: `on`
  refuses it and `auto` stays in memory. `ExportTexture` and project save compose
  one page at a time; other consumers compose the pages into memory with a logged
  warning (see LIMITATIONS.md).
