Added

- **Python texture API.** `Chunk.texture_pages`, `texture_page_count`,
  `texture_maps` (kind, pages, range) and `uv_stats()` expose the baked pages and
  UV layout statistics, and `build_uv`, `build_texture`, `export_texture`,
  `import_texture` and `resize_texture` (plus camelCase twins) run the texture
  tasks. Purely additive; no default output changes. `removeLighting` is not
  bound because the task does not exist yet.
