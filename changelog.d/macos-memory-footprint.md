Fixed

- **macOS: orthomosaic working buffers return their memory when freed.** The
  system allocator keeps the pages of freed buffers between about 128 KB and
  8 MB mapped, so the resident size of a long out-of-core orthomosaic build
  drifted up to about 100 MB above what it used, by an amount that changed from
  run to run. The per-block tiles, the blend planes, the seam solver's arrays and
  the photo tile cache now come from page mappings that are unmapped when freed.
  Results are unchanged; Linux and Windows are unchanged.
