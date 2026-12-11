Added

- **Python raster transforms and the primary channel.** A `RasterTransform`
  value type mirrors the engine's transform (type, expression, index name, band
  map, range, palette, false-colour bands) with repr, equality and a text
  round-trip. `Chunk.raster_transform` (and `rasterTransform`) stores the
  chunk's default transform in chunk meta through the undoable Set Chunk
  Metadata command; `ExportRaster` and `TransformRaster` use it when their own
  `transform` parameter is left empty, and an index/pseudocolour transform
  turns an elevation export into an 8-bit image. `Camera.primary_channel` (and
  `primaryChannel`) reports the stored sample a camera decodes from (0 when
  unset). With no transform set, every output is byte-identical.
