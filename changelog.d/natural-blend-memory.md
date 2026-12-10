Fixed

- **Texturing: natural blending memory.** Natural blending no longer keeps a
  full page and weight pyramid per camera in memory, so peak memory no longer
  grows with the number of cameras. The output is byte-for-byte unchanged.
