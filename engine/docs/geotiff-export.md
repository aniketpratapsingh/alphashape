# GeoTIFF export options

`ExportDem`, `ExportOrthomosaic` and `ExportRaster` (format `tif`) write a
GeoTIFF through the same option set. Every option below defaults to the earlier
behaviour, so an export that sets none of them produces the same pixels and the
same horizontal georeferencing as before. `ExportDem` additionally records which
heights the file holds in the vertical GeoKeys (see [Ellipsoidal and orthometric
heights](vertical-heights.md)); that is metadata only.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `tiled`, `tile_size` | true, 256 | Tiled layout, tile edge (multiple of 16). |
| `strip_height` | 0 | Rows per strip. A positive value selects a stripped layout and overrides `tiled`. |
| `compression` | empty (Deflate) | `none`, `deflate`, `lzw`, `packbits` or `jpeg`. |
| `jpeg_quality` | 90 | 1 to 100. JPEG is for 8-bit grey or RGB only; anything else is refused. |
| `overview_levels` | 0 | 0 none, N exactly N levels, -1 automatic. |
| `cog`, `bigtiff` | false | Cloud-Optimized layout; force a BigTIFF container (chosen automatically above 4 GB). |

Deflate and LZW use a predictor (horizontal differencing for integer samples,
the floating-point predictor for float32).

## Overviews

Each overview is half the size of the level above (rounded up), the mean of 2x2
cells. Cells equal to the nodata value, and NaN, are left out of the mean; a
block with no valid cell becomes nodata. RGBA colour is weighted by alpha.

* With a tiled layout the levels follow the Cloud-Optimized order (directories
  first, smallest level's tiles next, the full-resolution tiles last) and the
  whole raster is held in memory while the file is built.
* With `strip_height` set, or when a store-backed raster is exported, the
  base image is written strip by strip and each level is built from the rows of
  the previous one. Only a couple of strips per level are in memory. The levels
  are reduced-resolution subfiles (NewSubfileType 1) listed after the base
  image; their strips are interleaved with the base image's in the file. JPEG
  needs the tiled layout and is refused here. Automatic levels (`-1`) keep
  halving while the smaller level stays at 256 pixels or more on its longer
  edge.

The reader reads the base image and ignores the other directories.

## LZW

The LZW codec (`model/raster/lzw.hpp`) follows the TIFF 6.0 specification:
9 to 12 bit codes packed most significant bit first, Clear 256, End 257, first
entry 258, and the early switch of the code width. The strip writer uses it for
`lzw`; reading goes through libtiff, which decodes the same streams.
