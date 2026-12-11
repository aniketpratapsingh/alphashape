Added

- **Tiled raster and photo views with a bounded tile cache.** The Ortho and Photo tabs now
  read through a shared level-of-detail tile cache (256 px tiles, least-recently-used, 512 MB
  byte budget) instead of holding a full-resolution copy of the orthomosaic, DEM or photo. The
  tiles are cut from the document inside the read lock on a worker thread, so no raster copy
  and no chunk pointer ever leaves the lock; the view keeps only the cache and an overview of
  at most 2048 px for the zoomed-out state. A frame larger than the GPU's maximum texture size
  therefore tiles correctly, which is the default path rather than a fallback.
- **Ortho tab: DEM hillshade, pointer readouts and zoom shortcuts.** The DEM can be drawn as a
  grey ramp or a hillshade; the status strip shows the world coordinate under the pointer and
  the pixel value there (the DEM height, or the ortho's RGB); sampling is nearest at 1:1 and
  above and linear below; F fits, 1 is 1:1, and plus/minus zoom in and out.
- **Photo tab: display rotation, mask overlay toggle, marker crosshairs and pick point.** The
  photo can be turned by 0/90/180/270 degrees, the mask overlay toggles, the marker flags carry
  their labels, and `pickPoint` returns the full-resolution pixel under the pointer and the 3-D
  point it reprojects to (the marker's estimated position on a flag, else the ray through the
  pixel intersected with the DEM height or the marker plane). The same zoom shortcuts apply.
