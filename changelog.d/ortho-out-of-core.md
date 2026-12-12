Added

- **BuildOrthomosaic: out-of-core output.** New `out_of_core` (`auto`, `off` or
  `on`, default `auto`) and `band_rows` parameters. With the store on, every
  processing block's result is written to an on-disk tiled store instead of one
  grid-sized RGBA buffer, the hole fill runs window by window from the store, and
  the finished orthomosaic keeps the store as its backing: `ExportOrthomosaic`
  streams a plain GeoTIFF from it tile by tile, and a project save streams it
  into the project archive. `auto` switches on only when the whole-grid working
  set exceeds a quarter of the memory budget, so an orthomosaic that fits keeps
  its byte-identical in-memory output. `multiband` and
  `hole_fill_method="texture"` need the whole grid: `on` refuses them and `auto`
  stays in memory. Consumers that need every pixel (colourisation, pansharpening,
  raster transforms, the Python `data` accessor, the GUI preview) materialise the
  grid on demand with a logged warning.
