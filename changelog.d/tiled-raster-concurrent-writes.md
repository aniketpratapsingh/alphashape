Changed

- **Tiled raster store: concurrent tile writes.** `write_tile()` now encodes,
  deflates and writes each tile outside any store-wide lock, so several threads
  can write distinct tiles at once; only the decoded-tile cache and the
  per-directory creation are synchronised. Writing the same tile from two
  threads at once remains unsupported.
