Added

- **BuildUV: multi-page atlases.** `page_count` now accepts 1 to 100. Charts are
  balanced across the pages by area, each page is packed on its own, and the new
  per-face `Mesh::uv_page` table (stored in the model sidecar only when more
  than one page is used) says which page a face addresses. BuildTexture bakes
  every page. The default `page_count = 1` is unchanged: no page table is
  written and the output and project bytes are identical to before. UDIM tile
  naming helpers are included for export. A project whose
  model uses more than one page opens only in 0.7.0 or later; 0.6.0 and earlier
  refuse it with an "unknown flag bits" error.
