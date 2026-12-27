Changed

- **Scale validation: `max_images` selects a compact GPS patch.** A small
  scale run used to take the first N photographs in filename order, which for
  this block is one flight line with little forward overlap. The fetch script
  now chooses the N photographs nearest the block's first photograph by EXIF
  GPS position, reading the positions while it streams the source tarball, so a
  smoke run is a spatially compact, overlapping patch. The full 524-photograph
  run is unchanged.
