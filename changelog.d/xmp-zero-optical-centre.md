Fixed

- **AddPhotos: zeroed XMP optical-centre placeholders keep the principal point
  centred.** Some cameras (an Autel XT705 packet) write
  `CalibratedOpticalCenterX`/`Y` as `0` beside a valid
  `CalibratedFocalLength`. Reading 0 as an absolute pixel coordinate moved the
  principal point to the image corner (`cx = -width/2`), breaking matching and
  alignment on the RTK block (21 of 176 cameras registered instead of 169). An
  optical centre outside the image is now ignored for that axis; the focal
  length still applies.
