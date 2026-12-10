Added

- **Multispectral texture pages.** `BuildTexture` gains
  `texture_type="multispectral"`, which bakes one page group per spectral band
  instead of a single colour page. The bands are named in `texture_bands` (up to
  8) and reuse the base band's UV layout and per-face view selection, so every
  band's page covers the same faces and the pages stack texel for texel. Page
  ids are `band * page_count + page`. `band_palettes` optionally colours each
  band's grey page through a named ramp. `ExportTexture` writes a multispectral
  model as `<stem>_b<band>_<page>.<ext>`. The bands are streamed one group at a
  time under the memory budget, so only one band's photographs are resident.
  An ordinary diffuse bake is unchanged and byte-identical.
