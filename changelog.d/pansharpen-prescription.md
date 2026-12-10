Added

- **Pansharpening and prescription maps.** `PansharpenOrthomosaic` fuses a
  multiband multispectral GeoTIFF with a panchromatic band (a second GeoTIFF,
  or the chunk's orthomosaic reduced to grey) by Brovey, Gram-Schmidt or PCA,
  with optional phase-correlation co-alignment and a configurable blur for the
  simulated low-resolution pan. The fused stack is written as a multiband
  float32 GeoTIFF. A QNR quality metric (D_lambda, D_s) measures the fusion.
  `GeneratePrescriptionMap` evaluates a vegetation index (a built-in preset or
  a calculator expression) over a multiband GeoTIFF, splits it into management
  zones by quantile or explicit breaks, writes a palette-coloured zone raster,
  and adds the zone outlines to the chunk's "prescription" shape layer with
  `zone` and `mean_index` attributes. Exposed in Python as
  `pansharpen_orthomosaic` / `pansharpenOrthomosaic` and
  `generate_prescription_map` / `generatePrescriptionMap`. Both are new tasks;
  no existing output changes.
