Added

- **Raster calculator, transform raster dialog and DEM measurement tools.** Tools > Raster
  Calculator... opens an expression editor over the active orthomosaic's bands (B1..B8) with
  vegetation-index presets (NDVI, GNDVI, NDRE, EVI, SAVI) that fill the expression and the band
  selectors, a live preview on a window of at most 1024 px computed off the GUI thread from a
  downsampled copy of the bands, a palette choice, a min/max readout, and inline parse errors
  with the character position; Apply runs the `TransformRaster` task with the chosen transform
  (index, pseudocolour or false colour). Tools > Transform Raster... exposes the same task's
  parameters as a form with a source-asset selector. The Ortho tab gains Profile and Volume
  measurement tools: Profile samples the active DEM along a drawn polyline at the DEM's cell
  size and shows distance vs height with length and height range; Volume integrates the DEM
  against a constant or best-fit base plane and shows cut/fill/area. Both save the gesture as a
  shape with its attributes as one undoable command. The `TransformRaster` task gains opt-in
  band-transform parameters (`transform`, `expression`, `index_name`, `band_map`, `palette`,
  `reverse_palette`, `min_value`, `max_value`, `nir_band`, `red_band`, `green_band`); the
  default `none` leaves every existing output byte-identical. The default startup layout and
  every existing output are unchanged.
