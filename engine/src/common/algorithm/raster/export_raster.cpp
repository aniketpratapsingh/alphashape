#include "common/algorithm/raster/export_raster.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "base/io/xml_writer.hpp"
#include "base/io/zip.hpp"
#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/elevation/contours.hpp"
#include "common/algorithm/elevation/palette.hpp"
#include "common/algorithm/raster/raster_transform.hpp"
#include "common/core/assets.hpp"
#include "common/core/chunk.hpp"
#include "image/io/codec.hpp"
#include "image/io/write_formats.hpp"
#include "model/crs/coordinate_system.hpp"
#include "model/crs/transform.hpp"
#include "model/raster/geotiff.hpp"
#include "model/raster/writers/geopackage.hpp"
#include "model/raster/writers/grid_text.hpp"
#include "model/raster/writers/kmz.hpp"
#include "model/raster/writers/mbtiles.hpp"
#include "model/raster/writers/tile_pyramid.hpp"
#include "model/raster/writers/xyz.hpp"

namespace alphashape::raster {
namespace {

namespace fs = std::filesystem;

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

/// The extension of `path` without the dot, lower-cased ("" when none).
std::string extension_of(const std::string& path) {
    const fs::path file(path);
    std::string ext = file.extension().string();
    if (!ext.empty() && ext.front() == '.') {
        ext.erase(ext.begin());
    }
    return lower(ext);
}

/// The world-file path for a GeoTIFF at `path`: same directory and stem with a
/// ".tfw" extension.
std::string world_file_path(const std::string& path) {
    const fs::path file(path);
    return (file.parent_path() / (file.stem().string() + ".tfw")).string();
}

/// The sibling .kml path for a GeoTIFF at `path`.
std::string kml_path(const std::string& path) {
    const fs::path file(path);
    return (file.parent_path() / (file.stem().string() + ".kml")).string();
}

/// The engine CRS of a container CRS, when there is one and the build has PROJ.
std::optional<crs::CoordinateSystem> engine_crs(const CRS& recorded) {
#if defined(ALPHASHAPE_USE_PROJ)
    if (!recorded.is_set()) {
        return std::nullopt;
    }
    try {
        return static_cast<crs::CoordinateSystem>(recorded);
    } catch (const ValueError&) {
        return std::nullopt;
    }
#else
    (void)recorded;
    return std::nullopt;
#endif
}

std::string source_wkt(const std::optional<crs::CoordinateSystem>& engine, const CRS& recorded) {
#if defined(ALPHASHAPE_USE_PROJ)
    if (engine.has_value() && engine->is_set()) {
        try {
            return engine->to_wkt(crs::WktDialect::Wkt1_GDAL);
        } catch (const Error&) {
            return recorded.wkt;
        }
    }
#else
    (void)engine;
#endif
    return recorded.wkt;
}

/// The transform request an export's CRS / region / boundary options describe.
elevation::TransformRequest transform_request(const RasterExportOptions& options,
                                              float nodata_in, float nodata_out) {
    elevation::TransformRequest request;
    if (options.epsg != 0) {
        request.target.epsg = options.epsg;
    }
    request.resolution_x = options.resolution;
    request.resolution_y = options.resolution;
    request.region = options.region;
    request.nodata_in = nodata_in;
    request.nodata_out = nodata_out;
    request.boundary = options.boundary;
    return request;
}

/// True when the export asks for any grid change (CRS, cell, window, cut).
bool needs_transform(const RasterExportOptions& options) {
    return options.epsg != 0 || options.resolution > 0.0 || options.region.has_value() ||
           !options.boundary.empty();
}

/// Rewrites the source sentinel to the requested one. The transform layer does
/// this when it runs; this covers the plain "export as built" path, where a
/// custom `nodata` must still match the cells it declares.
void remap_nodata(GeoRaster<float>& raster, float from, float to) {
    if (from == to) {
        return;
    }
    for (float& v : raster.data) {
        if (v == from) {
            v = to;
        }
    }
}

GeoTiffOptions geotiff_options(const CRS& crs, const RasterExportOptions& options) {
    GeoTiffOptions out;
    out.epsg = crs.epsg;
#if defined(ALPHASHAPE_USE_PROJ)
    if (crs.is_set()) {
        try {
            out.crs.emplace(static_cast<crs::CoordinateSystem>(crs));
        } catch (const ValueError& error) {
            throw ValueError("ExportRaster: the stored CRS could not be read (" +
                             std::string(error.what()) + ")");
        }
    }
#endif
    out.tiled = options.tiled;
    out.tile_size = options.tile_size;
    out.deflate = true;
    out.compression = parse_geotiff_compression(options.compression);
    out.jpeg_quality = options.jpeg_quality;
    out.cog = options.cog;
    out.overview_levels = options.overview_levels;
    out.strip_height = options.strip_height;
    out.bigtiff = options.bigtiff;
    out.vertical_epsg = options.vertical_epsg;
    return out;
}

/// A KML GroundOverlay for a north-up raster, written next to a GeoTIFF.
void write_kml_overlay(const std::string& path, const RasterGrid& grid, const CRS& crs,
                       const std::string& image_name) {
    // The overlay's corners are the raster's outer corners in lon/lat. A
    // projected CRS needs PROJ; without it, or for a local frame, the KML is
    // skipped rather than written with wrong coordinates.
#if defined(ALPHASHAPE_USE_PROJ)
    if (!crs.is_set()) {
        return;
    }
    const crs::CoordinateSystem from = static_cast<crs::CoordinateSystem>(crs);
    const crs::CoordinateSystem to = crs::CoordinateSystem::from_epsg(4326);
    const crs::CrsTransform transform = crs::CrsTransform::create(from, to);
    const double min_x = grid.origin_x;
    const double max_x = grid.origin_x + static_cast<double>(grid.width) * grid.pixel_size_x;
    const double max_y = grid.origin_y;
    const double min_y = grid.origin_y - static_cast<double>(grid.height) * grid.pixel_size_y;
    const auto corner = [&transform](double x, double y) {
        const std::optional<crs::CrsPoint> p =
            transform.forward(crs::CrsPoint{x, y, 0.0});
        return p.value_or(crs::CrsPoint{0.0, 0.0, 0.0});
    };
    const crs::CrsPoint nw = corner(min_x, max_y);
    const crs::CrsPoint se = corner(max_x, min_y);
    XmlWriter xml;
    xml.open("kml", {{"xmlns", "http://www.opengis.net/kml/2.2"}});
    xml.open("GroundOverlay");
    xml.element("name", fs::path(path).stem().string());
    xml.open("Icon");
    xml.element("href", image_name);
    xml.close();
    xml.open("LatLonBox");
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.12g", nw.y);
    xml.element("north", buffer);
    std::snprintf(buffer, sizeof(buffer), "%.12g", se.y);
    xml.element("south", buffer);
    std::snprintf(buffer, sizeof(buffer), "%.12g", se.x);
    xml.element("east", buffer);
    std::snprintf(buffer, sizeof(buffer), "%.12g", nw.x);
    xml.element("west", buffer);
    xml.close();
    xml.close();
    xml.close();
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    const std::string text = xml.str();
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    out.close();
    if (!out) {
        throw ProjectIOError("cannot write '" + path + "'");
    }
#else
    (void)path;
    (void)grid;
    (void)crs;
    (void)image_name;
#endif
}

/// The tile options a tile-format export describes.
TileOptions tile_options(const RasterExportOptions& options, const std::string& format,
                         bool elevation) {
    TileOptions out;
    const std::string profile = lower(options.global_profile);
    if (profile.empty()) {
        out.profile = format == "kmz" ? TileProfile::Geodetic : TileProfile::Mercator;
    } else {
        out.profile = parse_tile_profile(profile);
    }
    out.tile_size = options.tile_size;
    out.levels = options.tile_levels;
    out.max_zoom = options.max_zoom;
    out.jpeg_quality = options.jpeg_quality;
    out.format = elevation ? TileFormat::Png : parse_tile_format(options.tile_format);
    return out;
}

PyramidInfo write_container(const std::string& format, const std::string& path,
                            const PyramidProducer& produce, const RasterExportOptions& options,
                            const CRS& crs, const std::optional<crs::CoordinateSystem>& engine,
                            const TileOptions& tile) {
    const std::string name = options.layer_name;
    if (format == "gpkg") {
        GeoPackageOptions gpkg;
        gpkg.table_name = name.empty() ? "tiles" : name;
        gpkg.srs_wkt = source_wkt(engine, crs);
        return write_geopackage(path, produce, gpkg);
    }
    if (format == "mbtiles") {
        if (tile.profile != TileProfile::Mercator) {
            throw ValueError("ExportRaster: MBTiles holds Web Mercator tiles; use "
                             "global_profile=mercator");
        }
        MbtilesOptions mb;
        mb.name = name.empty() ? "tiles" : name;
        return write_mbtiles(path, produce, mb);
    }
    if (format == "kmz") {
        if (tile.profile == TileProfile::Source) {
            throw ValueError("ExportRaster: KMZ needs global_profile mercator or geodetic");
        }
        KmzOptions kmz;
        kmz.name = name.empty() ? "tiles" : name;
        kmz.folder_depth = options.folder_depth;
        return write_kmz(path, produce, kmz);
    }
    // "xyz" / "tms"
    XyzOptions xyz;
    const std::string scheme = lower(options.tile_scheme);
    if (scheme != "xyz" && scheme != "tms") {
        throw ValueError("ExportRaster: tile_scheme must be xyz or tms");
    }
    xyz.tms_rows = scheme == "tms";
    xyz.write_metadata = options.save_scheme;
    xyz.title = name.empty() ? "tiles" : name;
    return write_xyz_tree(path, produce, xyz);
}

void log_pyramid(const std::string& format, const PyramidInfo& info, const std::string& path) {
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ExportRaster: " << format << " " << info.tiles_written
                            << " tiles, zoom " << info.min_zoom << ".." << info.max_zoom
                            << " -> " << path;
    }
}

/// Writes an RGBA raster as a plain image (PNG/JPEG/BMP). JPEG has no alpha, so
/// transparent cells become black (or white when `white_background`).
void write_plain_image(const std::string& path, const GeoRaster<std::uint8_t>& rgba,
                       const RasterExportOptions& options, OutputFormat format) {
    if (rgba.channels != 4) {
        throw ValueError("ExportRaster: an image export needs an RGBA raster");
    }
    const std::size_t pixels = static_cast<std::size_t>(rgba.grid.width) *
                               static_cast<std::size_t>(rgba.grid.height);
    Image image(rgba.grid.width, rgba.grid.height, 3);
    std::vector<std::uint8_t> alpha(pixels, 255);
    for (std::size_t i = 0; i < pixels; ++i) {
        const std::uint8_t a = rgba.data[i * 4U + 3U];
        alpha[i] = a;
        for (int c = 0; c < 3; ++c) {
            std::uint8_t v = rgba.data[i * 4U + static_cast<std::size_t>(c)];
            if (a == 0 && options.white_background) {
                v = 255;
            }
            image.at(static_cast<int>(i % static_cast<std::size_t>(rgba.grid.width)),
                     static_cast<int>(i / static_cast<std::size_t>(rgba.grid.width)), c) = v;
        }
    }
    WriteOptions write;
    write.jpeg_quality = options.jpeg_quality;
    const bool keep_alpha = format == OutputFormat::Png || format == OutputFormat::Tiff;
    write_image_file(path, image, keep_alpha ? &alpha : nullptr, format, write);
}

/// Splits `raster` into blocks and calls `write_block` for each, with the
/// block's own grid. The blocks exactly partition the raster.
template <typename T>
void for_each_block(const GeoRaster<T>& raster, int block_width, int block_height,
                    const std::function<void(const GeoRaster<T>&, int row, int col)>& write_block) {
    const int bw = block_width > 0 ? block_width : raster.grid.width;
    const int bh = block_height > 0 ? block_height : raster.grid.height;
    const int cols = (raster.grid.width + bw - 1) / bw;
    const int rows = (raster.grid.height + bh - 1) / bh;
    for (int br = 0; br < rows; ++br) {
        for (int bc = 0; bc < cols; ++bc) {
            const int x0 = bc * bw;
            const int y0 = br * bh;
            const int w = std::min(bw, raster.grid.width - x0);
            const int h = std::min(bh, raster.grid.height - y0);
            GeoRaster<T> block;
            block.grid = raster.grid;
            block.grid.width = w;
            block.grid.height = h;
            block.grid.origin_x = raster.grid.origin_x +
                                  static_cast<double>(x0) * raster.grid.pixel_size_x;
            block.grid.origin_y = raster.grid.origin_y -
                                  static_cast<double>(y0) * raster.grid.pixel_size_y;
            block.channels = raster.channels;
            block.data.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) *
                              static_cast<std::size_t>(raster.channels));
            for (int r = 0; r < h; ++r) {
                for (int c = 0; c < w; ++c) {
                    for (int ch = 0; ch < raster.channels; ++ch) {
                        block.at(c, r, ch) = raster.at(x0 + c, y0 + r, ch);
                    }
                }
            }
            write_block(block, br, bc);
        }
    }
}

/// The per-block path: "<stem>_<row>_<col><ext>".
std::string block_path(const std::string& path, int row, int col) {
    const fs::path file(path);
    const std::string stem = file.stem().string() + "_" + std::to_string(row) + "_" +
                             std::to_string(col);
    return (file.parent_path() / (stem + file.extension().string())).string();
}

/// Writes one elevation raster (already transformed) in a non-tile format.
void write_elevation_file(const std::string& path, const std::string& format,
                          const GeoRaster<float>& raster, const CRS& crs,
                          const RasterExportOptions& options) {
    if (format == "asc") {
        write_asc_grid(path, raster, options.nodata, options.text_digits);
        return;
    }
    if (format == "bil") {
        write_bil_grid(path, raster, options.nodata);
        return;
    }
    if (format == "contours") {
        elevation::ContourOptions co;
        co.interval = options.contour_interval;
        co.base = options.contour_base;
        co.simplify_tolerance = options.contour_tolerance;
        co.nodata = options.nodata;
        const ShapeLayer layer = elevation::build_contours(raster, co);
        elevation::write_contours_geojson(path, layer, crs.epsg);
        return;
    }
    if (format == "png" || format == "jpg" || format == "jpeg" || format == "bmp") {
        if (options.palette.empty()) {
            throw ValueError("ExportRaster: an image export of an elevation raster needs a "
                             "palette (set `palette`)");
        }
        Elevation shown;
        shown.raster = raster;
        shown.nodata = options.nodata;
        elevation::PaletteOptions colours;
        colours.name = options.palette;
        const GeoRaster<std::uint8_t> rgba = elevation::render_dem_rgba(shown, colours);
        OutputFormat out = OutputFormat::Png;
        if (format == "jpg" || format == "jpeg") {
            out = OutputFormat::Jpeg;
        } else if (format == "bmp") {
            out = OutputFormat::Bmp;
        }
        write_plain_image(path, rgba, options, out);
        return;
    }
    // GeoTIFF / COG
    GeoTiffOptions gt = geotiff_options(crs, options);
    gt.nodata = static_cast<double>(options.nodata);
    if (format == "cog") {
        gt.cog = true;
        gt.tiled = true;
    }
    write_geotiff(path, raster, gt);
    if (options.world_file) {
        write_world_file(world_file_path(path), raster.grid);
    }
    if (options.kml) {
        write_kml_overlay(kml_path(path), raster.grid, crs, fs::path(path).filename().string());
    }
}

/// Writes one orthomosaic raster (already transformed) in a non-tile format.
void write_orthomosaic_file(const std::string& path, const std::string& format,
                            const GeoRaster<std::uint8_t>& raster, const CRS& crs,
                            const RasterExportOptions& options) {
    if (format == "png" || format == "jpg" || format == "jpeg" || format == "bmp") {
        OutputFormat out = OutputFormat::Png;
        if (format == "jpg" || format == "jpeg") {
            out = OutputFormat::Jpeg;
        } else if (format == "bmp") {
            out = OutputFormat::Bmp;
        }
        write_plain_image(path, raster, options, out);
        return;
    }
    // GeoTIFF / COG
    GeoTiffOptions gt = geotiff_options(crs, options);
    if (format == "cog") {
        gt.cog = true;
        gt.tiled = true;
    }
    if (options.alpha) {
        write_geotiff(path, raster, gt);
    } else {
        // Drop the alpha plane. Nodata cells keep their (zero) colour, which is
        // how imagery without an alpha channel expresses "no data".
        GeoRaster<std::uint8_t> rgb;
        rgb.grid = raster.grid;
        rgb.channels = 3;
        rgb.data.resize(static_cast<std::size_t>(rgb.grid.width) *
                        static_cast<std::size_t>(rgb.grid.height) * 3U);
        for (std::size_t i = 0; i < rgb.data.size() / 3U; ++i) {
            rgb.data[i * 3 + 0] = raster.data[i * 4 + 0];
            rgb.data[i * 3 + 1] = raster.data[i * 4 + 1];
            rgb.data[i * 3 + 2] = raster.data[i * 4 + 2];
        }
        write_geotiff(path, rgb, gt);
    }
    if (options.world_file) {
        write_world_file(world_file_path(path), raster.grid);
    }
    if (options.kml) {
        write_kml_overlay(kml_path(path), raster.grid, crs, fs::path(path).filename().string());
    }
}

/// The RasterTransformOptions an export's transform fields describe.
RasterTransformOptions transform_options(const RasterExportOptions& options) {
    RasterTransformOptions out;
    out.type = parse_raster_transform(options.transform);
    out.expression = options.transform_expression;
    out.index_name = options.transform_index;
    out.band_map = options.transform_band_map;
    out.min_value = options.transform_min;
    out.max_value = options.transform_max;
    out.palette = options.transform_palette;
    out.reverse_palette = options.transform_reverse_palette;
    out.nir_band = options.transform_nir_band;
    out.red_band = options.transform_red_band;
    out.green_band = options.transform_green_band;
    return out;
}

}  // namespace

std::string resolve_export_format(const std::string& path, const std::string& format) {
    std::string name = lower(format);
    if (name.empty()) {
        name = extension_of(path);
    }
    if (name == "tiff") {
        name = "tif";
    }
    if (name == "jpeg") {
        name = "jpg";
    }
    static const std::vector<std::string> kFormats = {
        "tif", "cog", "gpkg", "mbtiles", "kmz", "xyz", "tms", "asc", "bil", "contours",
        "png", "jpg", "bmp"};
    if (std::find(kFormats.begin(), kFormats.end(), name) == kFormats.end()) {
        std::string list;
        for (const std::string& f : kFormats) {
            list += (list.empty() ? "" : ", ") + f;
        }
        throw ValueError("ExportRaster: unknown format '" + name + "'; use " + list);
    }
    return name;
}

bool is_tile_format(const std::string& format) {
    return format == "gpkg" || format == "mbtiles" || format == "kmz" || format == "xyz" ||
           format == "tms";
}

void export_elevation(const GeoRaster<float>& dem, const CRS& crs,
                      const RasterExportOptions& options) {
    if (dem.empty() || dem.grid.width <= 0 || dem.grid.height <= 0) {
        throw ValueError("ExportRaster: the elevation raster is empty");
    }
    if (dem.channels != 1) {
        throw ValueError("ExportRaster: the elevation raster must be single-band");
    }
    if (options.path.empty()) {
        throw ValueError("ExportRaster: path is required");
    }
    const std::string format = resolve_export_format(options.path, options.format);
    if (format == "kmz") {
        throw ValueError("ExportRaster: KMZ holds imagery; an elevation raster cannot be "
                         "written as a super-overlay");
    }

    // Apply the CRS / region / boundary request through the transform layer.
    GeoRaster<float> raster = dem;
    CRS out_crs = crs;
    if (needs_transform(options)) {
        const elevation::TransformRequest request =
            transform_request(options, options.source_nodata, options.nodata);
        raster = elevation::transform_raster(dem, crs, request);
        out_crs = elevation::transform_output_crs(crs, request);
    } else {
        remap_nodata(raster, options.source_nodata, options.nodata);
    }

    // An index/pseudocolour transform turns the single-band elevation into an
    // 8-bit image. It is applied after the CRS/region work so the transform
    // sees the final grid, and only when the caller asked for one: an empty
    // `transform` leaves the float path untouched and byte-identical.
    if (!options.transform.empty() && lower(options.transform) != "none") {
        const RasterTransformOptions transform = transform_options(options);
        if (transform.type != RasterTransformType::None) {
            if (transform.type == RasterTransformType::FalseColour) {
                throw ValueError("ExportRaster: falsecolour needs a multiband source; an "
                                 "elevation raster is single-band");
            }
            if (format == "asc" || format == "bil" || format == "contours") {
                throw ValueError("ExportRaster: a raster transform produces an image; it "
                                 "cannot be written as " + format);
            }
            BandImage source;
            source.bands = 1;
            source.bits = 32;
            source.planes.push_back(raster);
            const GeoRaster<std::uint8_t> rgba = transform_to_rgba(source, transform);
            // The transform is already applied; clear it so the RGBA writer
            // does not run it a second time.
            RasterExportOptions image_options = options;
            image_options.transform.clear();
            export_orthomosaic(rgba, out_crs, image_options);
            return;
        }
    }

    if (is_tile_format(format)) {
        const std::optional<crs::CoordinateSystem> engine = engine_crs(out_crs);
        const TileOptions tile = tile_options(options, format, /*elevation=*/true);
        const float nodata = options.nodata;
        const PyramidProducer produce = [&raster, &engine, &out_crs, tile, nodata](
                                            const TileSink& sink) {
            return write_tile_pyramid(raster, nodata, engine, out_crs.epsg, tile, sink);
        };
        const PyramidInfo info =
            write_container(format, options.path, produce, options, out_crs, engine, tile);
        log_pyramid(format, info, options.path);
        return;
    }

    if (options.block_width > 0 || options.block_height > 0) {
        for_each_block<float>(raster, options.block_width, options.block_height,
                              [&](const GeoRaster<float>& block, int row, int col) {
                                  write_elevation_file(block_path(options.path, row, col), format,
                                                       block, out_crs, options);
                              });
        return;
    }
    write_elevation_file(options.path, format, raster, out_crs, options);
}

void export_orthomosaic(const GeoRaster<std::uint8_t>& orthomosaic, const CRS& crs,
                        const RasterExportOptions& options) {
    if (orthomosaic.empty() || orthomosaic.grid.width <= 0 || orthomosaic.grid.height <= 0) {
        throw ValueError("ExportRaster: the orthomosaic raster is empty");
    }
    if (orthomosaic.channels != 4) {
        throw ValueError("ExportRaster: the orthomosaic raster is not RGBA");
    }
    if (options.path.empty()) {
        throw ValueError("ExportRaster: path is required");
    }
    const std::string format = resolve_export_format(options.path, options.format);

    GeoRaster<std::uint8_t> raster = orthomosaic;
    CRS out_crs = crs;
    if (needs_transform(options)) {
        const elevation::TransformRequest request = transform_request(options, 0.0F, 0.0F);
        raster = elevation::transform_raster(orthomosaic, crs, request);
        out_crs = elevation::transform_output_crs(crs, request);
    }

    // A transform on an orthomosaic reads the RGBA raster as a 3-band source
    // (R, G, B; alpha is dropped) and rewrites it. `none` is a no-op, so an
    // empty or `none` transform leaves the historical output byte-identical.
    if (!options.transform.empty() && lower(options.transform) != "none") {
        const RasterTransformOptions transform = transform_options(options);
        if (transform.type != RasterTransformType::None) {
            BandImage source;
            source.bands = 3;
            source.bits = 8;
            const std::size_t cells = static_cast<std::size_t>(raster.grid.width) *
                                      static_cast<std::size_t>(raster.grid.height);
            for (int band = 0; band < 3; ++band) {
                GeoRaster<float> plane;
                plane.grid = raster.grid;
                plane.channels = 1;
                plane.data.resize(cells);
                for (std::size_t i = 0; i < cells; ++i) {
                    plane.data[i] = static_cast<float>(raster.data[i * 4U +
                                                                 static_cast<std::size_t>(band)]);
                }
                source.planes.push_back(std::move(plane));
            }
            raster = transform_to_rgba(source, transform);
        }
    }

    if (is_tile_format(format)) {
        const std::optional<crs::CoordinateSystem> engine = engine_crs(out_crs);
        const TileOptions tile = tile_options(options, format, /*elevation=*/false);
        const PyramidProducer produce = [&raster, &engine, &out_crs, tile](const TileSink& sink) {
            return write_tile_pyramid(raster, engine, out_crs.epsg, tile, sink);
        };
        const PyramidInfo info =
            write_container(format, options.path, produce, options, out_crs, engine, tile);
        log_pyramid(format, info, options.path);
        return;
    }

    if (options.block_width > 0 || options.block_height > 0) {
        for_each_block<std::uint8_t>(
            raster, options.block_width, options.block_height,
            [&](const GeoRaster<std::uint8_t>& block, int row, int col) {
                write_orthomosaic_file(block_path(options.path, row, col), format, block, out_crs,
                                       options);
            });
        return;
    }
    write_orthomosaic_file(options.path, format, raster, out_crs, options);
}

namespace {

/// The per-band file path: "<stem>_b<band><ext>".
std::string band_path(const std::string& path, int band) {
    const fs::path file(path);
    const std::string stem = file.stem().string() + "_b" + std::to_string(band);
    return (file.parent_path() / (stem + file.extension().string())).string();
}

/// A BandImage view of an orthomosaic's 16-bit bands, for the transform layer.
BandImage bands_as_image(const Orthomosaic& ortho) {
    BandImage image;
    image.bands = ortho.band_count();
    image.bits = 16;
    image.planes.reserve(ortho.bands.size());
    for (const GeoRaster<std::uint16_t>& band : ortho.bands) {
        GeoRaster<float> plane;
        plane.grid = band.grid;
        plane.channels = 1;
        plane.data.resize(band.data.size());
        for (std::size_t i = 0; i < band.data.size(); ++i) {
            plane.data[i] = static_cast<float>(band.data[i]);
        }
        image.planes.push_back(std::move(plane));
    }
    return image;
}

/// Writes the 16-bit bands as a stacked multi-band GeoTIFF (or one file per
/// band when `split_bands` is set). No 16->8 conversion happens here.
void write_bands_geotiff(const std::string& path, const std::string& format,
                         const Orthomosaic& ortho, const CRS& crs,
                         const RasterExportOptions& options) {
    if (format != "tif" && format != "cog") {
        throw ValueError("ExportRaster: bands=all writes a GeoTIFF; use format tif or cog "
                         "(got \"" +
                         format + "\")");
    }
    GeoTiffOptions gt = geotiff_options(crs, options);
    if (format == "cog") {
        gt.cog = true;
        gt.tiled = true;
    }
    const int bands = ortho.band_count();
    if (options.split_bands) {
        for (int b = 0; b < bands; ++b) {
            GeoRaster<std::uint16_t> plane = ortho.bands[static_cast<std::size_t>(b)];
            plane.channels = 1;
            write_geotiff(band_path(path, b + 1), plane, gt);
        }
        return;
    }
    // Stacked: one interleaved 16-bit raster, band b of a cell is channel b.
    GeoRaster<std::uint16_t> stacked;
    stacked.grid = ortho.raster.grid;
    stacked.channels = bands;
    const std::size_t cells = static_cast<std::size_t>(stacked.grid.width) *
                              static_cast<std::size_t>(stacked.grid.height);
    stacked.data.assign(cells * static_cast<std::size_t>(bands), 0);
    for (int b = 0; b < bands; ++b) {
        const std::vector<std::uint16_t>& src = ortho.bands[static_cast<std::size_t>(b)].data;
        for (std::size_t i = 0; i < cells; ++i) {
            stacked.data[i * static_cast<std::size_t>(bands) + static_cast<std::size_t>(b)] =
                src[i];
        }
    }
    write_geotiff(path, stacked, gt);
}

}  // namespace

void export_orthomosaic_asset(const Orthomosaic& ortho, const CRS& crs,
                              const RasterExportOptions& options) {
    const std::string bands_choice = lower(options.bands);
    if (bands_choice != "display" && bands_choice != "all") {
        throw ValueError("ExportRaster: bands must be \"display\" or \"all\" (got \"" +
                         options.bands + "\")");
    }
    const bool has_bands = ortho.band_count() > 0;
    const bool wants_transform = !options.transform.empty() &&
                                 lower(options.transform) != "none";

    // A transform reads the 16-bit bands when present; without bands it falls
    // back to the display raster (the historical behaviour).
    if (wants_transform && has_bands) {
        const std::string format = resolve_export_format(options.path, options.format);
        if (format != "tif" && format != "cog") {
            throw ValueError("ExportRaster: a band transform writes a GeoTIFF; use format tif "
                             "or cog (got \"" +
                             format + "\")");
        }
        const BandImage source = bands_as_image(ortho);
        const RasterTransformOptions transform = transform_options(options);
        GeoTiffOptions gt = geotiff_options(crs, options);
        if (format == "cog") {
            gt.cog = true;
            gt.tiled = true;
        }
        if (transform.type == RasterTransformType::Index) {
            // A single-band float index raster.
            const GeoRaster<float> index = transform_to_index(source, transform);
            write_geotiff(options.path, index, gt);
        } else {
            // pseudocolour / falsecolour: an 8-bit RGBA raster.
            const GeoRaster<std::uint8_t> rgba = transform_to_rgba(source, transform);
            write_geotiff(options.path, rgba, gt);
        }
        return;
    }

    if (bands_choice == "all" && has_bands) {
        const std::string format = resolve_export_format(options.path, options.format);
        write_bands_geotiff(options.path, format, ortho, crs, options);
        return;
    }

    // "display" (the default), or "all" on an orthomosaic with no bands: the
    // historical 8-bit RGBA export, byte-identical.
    export_orthomosaic(ortho.full_raster(), crs, options);
}

// ---------------------------------------------------------------------------
// Import
// ---------------------------------------------------------------------------

namespace {

/// Reads a GeoTIFF into the chunk as an elevation or orthomosaic asset.
std::int32_t import_geotiff(Chunk& chunk, const RasterImportOptions& options) {
    const GeoTiffInfo info = read_geotiff_info(options.path);
    const bool elevation = options.kind_explicit ? options.kind == RasterKind::Elevation
                                                 : info.is_float;
    if (elevation) {
        if (!info.is_float || info.channels != 1) {
            throw ValueError("ImportRaster: '" + options.path +
                             "' is not a single-band float GeoTIFF");
        }
        Elevation result;
        result.raster = read_geotiff_float(options.path);
#if defined(ALPHASHAPE_USE_PROJ)
        if (info.crs.has_value()) {
            result.crs = CRS(*info.crs);
        } else {
            result.set_epsg(info.epsg);
        }
#else
        result.set_epsg(info.epsg);
#endif
        result.nodata = info.nodata.has_value() ? static_cast<float>(*info.nodata) : -32767.0F;
        result.source = "imported";
        ElevationAsset& asset = chunk.add_elevation(options.label);
        *asset.data = std::move(result);
        return asset.id;
    }
    if (info.is_float || info.channels != 4) {
        throw ValueError("ImportRaster: '" + options.path +
                         "' is not an 8-bit RGBA GeoTIFF");
    }
    Orthomosaic result;
    result.raster = read_geotiff_u8(options.path);
#if defined(ALPHASHAPE_USE_PROJ)
    if (info.crs.has_value()) {
        result.crs = CRS(*info.crs);
    } else {
        result.set_epsg(info.epsg);
    }
#else
    result.set_epsg(info.epsg);
#endif
    result.surface = "imported";
    OrthomosaicAsset& asset = chunk.add_orthomosaic(options.label);
    *asset.data = std::move(result);
    return asset.id;
}

}  // namespace

std::int32_t import_raster(Chunk& chunk, const RasterImportOptions& options) {
    if (options.path.empty()) {
        throw ValueError("ImportRaster: path is required");
    }
    std::string format = lower(options.format);
    if (format.empty()) {
        format = extension_of(options.path);
    }
    if (format == "tiff") {
        format = "tif";
    }
    if (format == "tif" || format == "cog") {
        return import_geotiff(chunk, options);
    }
    throw ValueError("ImportRaster: format '" + format +
                     "' is not readable yet; GeoTIFF and COG are supported");
}

}  // namespace alphashape::raster
