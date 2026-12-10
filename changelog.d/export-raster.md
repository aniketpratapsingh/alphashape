Added

- **ExportRaster / ImportRaster tasks.** One `ExportRaster` task writes the active
  elevation or orthomosaic in any supported format (GeoTIFF, COG, GeoPackage,
  MBTiles, KMZ, XYZ/TMS tiles, ASC, BIL, contours, PNG/JPEG/BMP), with a target
  CRS, cell size, region window, boundary clip, split-in-blocks, world file, KML
  overlay, palette and tile zoom levels; the format is inferred from the path
  extension when `format` is empty. `ImportRaster` reads a GeoTIFF or COG back
  into a new chunk asset. New tasks only: ExportDem and ExportOrthomosaic keep
  their schemas and outputs unchanged.
