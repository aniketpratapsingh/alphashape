/// GeoTIFF 1.1 (OGC 19-008r4) writer/reader for GeoRaster. Implements the
/// GeoTIFF subset directly against TIFF 6.0 via libtiff: ModelPixelScale (33550),
/// ModelTiepoint (33922), GeoKeyDirectory (34735), GeoAsciiParams (34737) and
/// GDAL_NODATA (42113). No GDAL.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "model/crs/coordinate_system.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape {

/// Pixel compression of a written GeoTIFF. `Default` keeps the historical
/// behaviour (Deflate when GeoTiffOptions::deflate is set, none otherwise); any
/// other value overrides `deflate`.
enum class GeoTiffCompression { Default, None, Deflate, Lzw, Jpeg, Packbits };

/// How a GeoRaster is laid out in the GeoTIFF container. `epsg` selects the
/// GeoKey model: 0 = unknown/local (user-defined model type), 4326/4xxx =
/// geographic (x = lon deg, y = lat deg), any other non-zero code = projected.
struct GeoTiffOptions {
    int epsg = 0;
    /// The CRS to record in the GeoKeys. When engaged and set (not the local
    /// frame), its EPSG code travels in the type key, or, for a custom CRS
    /// with no code, its full WKT2 definition travels in the citation key
    /// (GDAL's convention). When absent (or the local frame), `epsg` above is
    /// the fallback and behaves exactly as before.
    ///
    /// Optional rather than a bare `CoordinateSystem` so a build without PROJ
    /// can still construct `GeoTiffOptions`: an unengaged optional never
    /// touches the CRS engine's symbols.
    std::optional<crs::CoordinateSystem> crs;
    bool tiled = true;
    int tile_size = 256;  // multiple of 16
    bool deflate = true;  // ADOBE_DEFLATE + predictor (2 for u8, 3 for float)
    std::optional<double> nodata;  // GDAL_NODATA (42113), ASCII

    // --- Extended layout options. Every default reproduces the historical
    // writer's bytes exactly. ---

    /// Pixel codec. Lzw/Deflate use a predictor (2 for u8, 3 for float). Jpeg
    /// is only valid for 8-bit raster with 1 or 3 channels and requires a
    /// tiled or stripped layout of 16-aligned blocks (tile_size already is).
    GeoTiffCompression compression = GeoTiffCompression::Default;
    int jpeg_quality = 90;  // 1..100, Jpeg only
    /// Write the Cloud-Optimized GeoTIFF layout: every IFD (full resolution
    /// first, then the overviews) precedes all pixel data; overview tiles come
    /// first (smallest level first) and the full-resolution tiles last. Needs
    /// a tiled layout. Any non-zero `overview_levels` implies this layout.
    bool cog = false;
    /// Reduced-resolution levels written inside the file (each half the size of
    /// the previous, 2x2 mean, nodata cells left out of the mean). 0 = none,
    /// N > 0 = exactly N, < 0 = as many as it takes for the smallest level to fit
    /// in one tile (strip layout, see `strip_height`: as many as keep the
    /// smaller level at 256 pixels or more on its longer edge).
    ///
    /// With a tiled layout the levels follow the Cloud-Optimized order and the
    /// whole raster is held in memory. With `strip_height` > 0, or in a
    /// streaming write, the base image is written strip by strip and each level
    /// is built from the rows of the previous one, so memory does not grow with
    /// the raster; the levels are reduced-resolution subfiles listed after the
    /// base image, and strip data of all levels are interleaved in the file.
    int overview_levels = 0;
    /// Rows per strip. 0 keeps the layout chosen by `tiled`; > 0 selects a
    /// stripped layout (overriding `tiled`) with that many rows per strip. A
    /// streaming write with overviews and no strip height uses strips of about
    /// 1 MiB. JPEG strips need a multiple of 16.
    int strip_height = 0;
    /// Force a BigTIFF container (it is also chosen automatically when the
    /// payload would not fit a classic 4 GB TIFF).
    bool bigtiff = false;
    /// EPSG code of the vertical CRS, written as VerticalCSTypeGeoKey (4096).
    /// 0 = none.
    int vertical_epsg = 0;
    /// VerticalCitationGeoKey (4097): a human-readable name of the vertical
    /// reference, e.g. "WGS 84 ellipsoidal height" or "EGM96 height". Empty =
    /// no key. Metadata only: pixel values are unaffected.
    std::string vertical_citation;
    /// VerticalUnitsGeoKey (4099): EPSG linear unit code of the heights (9001 =
    /// metre). 0 = no key.
    int vertical_units = 0;
};

/// Parses a compression name ("", "default", "none", "deflate", "lzw", "packbits", "jpeg";
/// case-insensitive). Throws ValueError on anything else.
GeoTiffCompression parse_geotiff_compression(const std::string& name);

/// Writes a single-band float32 GeoTIFF (DEM / elevation raster).
void write_geotiff(const std::string& path, const GeoRaster<float>& raster,
                   const GeoTiffOptions& options = {});

/// Writes a single-band float32 GeoTIFF from a window reader instead of a
/// whole-grid buffer, so a raster larger than memory can be written tile by
/// tile. `read_window(x0, y0, w, h, out)` fills `out` (row-major, w*h samples)
/// with the window whose top-left pixel is (x0, y0); pixels outside the grid
/// must read as `options.nodata` (or 0). The writer holds one tile at a time.
/// `grid` describes the full raster. Throws ValueError for a non-positive grid
/// or a tiled layout with a bad tile size.
using GeoTiffWindowReader =
    std::function<void(int x0, int y0, int w, int h, float* out)>;
void write_geotiff_float_streaming(const std::string& path, const RasterGrid& grid,
                                   const GeoTiffWindowReader& read_window,
                                   const GeoTiffOptions& options = {});

/// Writes an 8-bit GeoTIFF (1, 3 or 4 interleaved channels) from a window reader
/// instead of a whole-grid buffer, so a raster larger than memory can be written
/// tile by tile. `read_window(x0, y0, w, h, out)` fills `out` (row-major,
/// channel-interleaved, w*h*channels samples) with the window whose top-left
/// pixel is (x0, y0). The writer holds one tile (tiled layout) or one row at a
/// time. The Cloud-Optimized layout (`cog`, or any `overview_levels`) is streamed too
/// and its bytes equal `write_geotiff` on the same pixels; it holds one band of
/// `tile_size` rows per level and spills each reduced level to a scratch file
/// next to `path`.
using GeoTiffWindowReaderU8 =
    std::function<void(int x0, int y0, int w, int h, std::uint8_t* out)>;
void write_geotiff_u8_streaming(const std::string& path, const RasterGrid& grid, int channels,
                                const GeoTiffWindowReaderU8& read_window,
                                const GeoTiffOptions& options = {});

/// Writes an 8-bit GeoTIFF with 1 (grey), 3 (RGB) or 4 (RGB + unassociated
/// alpha) channels.
void write_geotiff(const std::string& path, const GeoRaster<std::uint8_t>& raster,
                   const GeoTiffOptions& options = {});

/// Writes a 16-bit unsigned GeoTIFF with 1 to 8 channels (a multiband spectral
/// raster). Samples are written exactly, with no rescaling. JPEG compression is
/// rejected (it is 8-bit only).
void write_geotiff(const std::string& path, const GeoRaster<std::uint16_t>& raster,
                   const GeoTiffOptions& options = {});

/// Writes a multiband float32 GeoTIFF: one single-channel plane per band, all
/// on the same grid, stored band-interleaved (PLANARCONFIG_CONTIG). This is the
/// output of a pansharpened stack and the input the multiband reader expects.
/// Throws ValueError for an empty stack, mismatched grids, or more than 8
/// bands.
void write_geotiff_multiband(const std::string& path,
                             const std::vector<GeoRaster<float>>& bands,
                             const GeoTiffOptions& options = {});

/// Everything about a GeoTIFF that can be learned without decoding pixels.
struct GeoTiffInfo {
    RasterGrid grid;
    int channels = 0;
    int bits_per_sample = 0;
    bool is_float = false;
    /// EPSG code carried by the GeoKeys, 0 when the file is user-defined/local
    /// or names a CRS from another authority.
    int epsg = 0;
    /// The CRS the file records, in reader priority order: an EPSG type key,
    /// else WKT parsed from the citation key, else the local frame. Absent
    /// only in a build without PROJ (which has no CRS engine to build one).
    std::optional<crs::CoordinateSystem> crs;
    bool tiled = false;
    std::optional<double> nodata;
    /// VerticalCSTypeGeoKey (4096), 0 when absent or user-defined.
    int vertical_epsg = 0;
    /// True when VerticalCSTypeGeoKey is present as user-defined (32767).
    bool vertical_user_defined = false;
    /// VerticalCitationGeoKey (4097), empty when absent.
    std::string vertical_citation;
    /// VerticalUnitsGeoKey (4099), 0 when absent.
    int vertical_units = 0;
};

/// Reads the header/GeoTIFF tags of `path`. Throws ProjectIOError if the file
/// is not a readable single-planar-contiguous TIFF.
GeoTiffInfo read_geotiff_info(const std::string& path);

/// Reads a float32 single-band GeoTIFF. Throws ProjectIOError if the file is
/// not 32-bit IEEE float.
GeoRaster<float> read_geotiff_float(const std::string& path);

/// Reads a float32 single-band GeoTIFF tile by tile, handing each tile's pixels
/// to `write_window(x0, y0, w, h, data)` (row-major, w*h samples) instead of
/// building the whole grid, so a raster larger than memory can be loaded into a
/// store. Returns the file's header info (grid, CRS, nodata). Throws
/// ProjectIOError if the file is not 32-bit IEEE float.
using GeoTiffWindowWriter =
    std::function<void(int x0, int y0, int w, int h, const float* data)>;
GeoTiffInfo read_geotiff_float_streaming(const std::string& path,
                                         const GeoTiffWindowWriter& write_window);

/// Reads an 8-bit GeoTIFF. Throws ProjectIOError if the file is not 8-bit
/// unsigned integer.
GeoRaster<std::uint8_t> read_geotiff_u8(const std::string& path);

/// Reads an 8-bit GeoTIFF tile by tile (or in bands of scanlines for a stripped
/// file), handing each window's pixels to `write_window(x0, y0, w, h, data)`
/// (row-major, channel-interleaved, w*h*channels samples) instead of building the
/// whole grid, so a raster larger than memory can be loaded into a store.
/// Returns the file's header info (grid, CRS, channel count). Throws
/// ProjectIOError if the file is not 8-bit unsigned integer.
using GeoTiffU8WindowWriter =
    std::function<void(int x0, int y0, int w, int h, const std::uint8_t* data)>;
GeoTiffInfo read_geotiff_u8_streaming(const std::string& path,
                                      const GeoTiffU8WindowWriter& write_window);

/// Reads a 16-bit unsigned GeoTIFF with 1 to 8 channels. Throws ProjectIOError
/// if the file is not 16-bit unsigned integer.
GeoRaster<std::uint16_t> read_geotiff_u16(const std::string& path);

/// ESRI world file (.tfw/.jgw): 6 lines = psx, 0, 0, -psy, x of TOP-LEFT PIXEL
/// CENTRE, y of top-left pixel centre.
void write_world_file(const std::string& path, const RasterGrid& grid);

}  // namespace alphashape
