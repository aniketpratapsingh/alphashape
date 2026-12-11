Added

- **Depth-map store.** An on-disk, tiled, compressed store for a set of depth
  maps, a reader adapter that presents it and the in-memory maps behind one
  interface, and a one-pass downscaled image decode (8-bit and luminance) that
  matches the two-step path bit for bit while holding only a few source rows.
