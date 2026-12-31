#include "common/algorithm/elevation/export_formats.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/elevation/contours.hpp"
#include "model/crs/coordinate_system.hpp"
#include "model/raster/writers/geopackage.hpp"
#include "model/raster/writers/grid_text.hpp"
#include "model/raster/writers/kmz.hpp"
#include "model/raster/writers/mbtiles.hpp"
#include "model/raster/writers/tile_pyramid.hpp"
#include "model/raster/writers/xyz.hpp"

namespace alphashape::elevation {
namespace {

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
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

/// The tile options every tile format shares, read from the task parameters.
TileOptions tile_options(const Params& params, const std::string& format, bool elevation) {
    TileOptions options;
    const std::string profile = lower(params.get_string("global_profile"));
    if (profile.empty()) {
        // KML is longitude/latitude, so the plate-carree matrix is exact there.
        options.profile = format == "kmz" ? TileProfile::Geodetic : TileProfile::Mercator;
    } else {
        options.profile = parse_tile_profile(profile);
    }
    options.tile_size = static_cast<int>(params.get_int("tile_size"));
    options.levels = static_cast<int>(params.get_int("tile_levels"));
    options.max_zoom = static_cast<int>(params.get_int("max_zoom"));
    options.jpeg_quality = static_cast<int>(params.get_int("jpeg_quality"));
    options.format = elevation ? TileFormat::Png : parse_tile_format(params.get_string("tile_format"));
    return options;
}

PyramidProducer ortho_producer(const GeoRaster<std::uint8_t>& raster,
                               const std::optional<crs::CoordinateSystem>& engine, int epsg,
                               const TileOptions& options) {
    return [&raster, &engine, epsg, options](const TileSink& sink) {
        return write_tile_pyramid(raster, engine, epsg, options, sink);
    };
}

PyramidProducer ortho_stream_producer(const RasterGrid& grid, const U8WindowReader& read_source,
                                      const std::optional<crs::CoordinateSystem>& engine,
                                      int epsg, const TileOptions& options) {
    return [&grid, &read_source, &engine, epsg, options](const TileSink& sink) {
        return write_tile_pyramid_streaming(grid, read_source, engine, epsg, options, sink);
    };
}

PyramidProducer dem_producer(const GeoRaster<float>& raster, float nodata,
                             const std::optional<crs::CoordinateSystem>& engine, int epsg,
                             const TileOptions& options) {
    return [&raster, nodata, &engine, epsg, options](const TileSink& sink) {
        return write_tile_pyramid(raster, nodata, engine, epsg, options, sink);
    };
}

void log_pyramid(const char* task, const std::string& format, const PyramidInfo& info,
                 const std::string& path) {
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << task << ": " << format << " " << info.tiles_written
                            << " tiles, zoom " << info.min_zoom << ".." << info.max_zoom
                            << " -> " << path;
    }
}

void require_tile_dir_or_file(const std::string& path, const char* task) {
    if (path.empty()) {
        throw ValueError(std::string(task) + ": path is required");
    }
}

/// Runs the container writer selected by `format` over `produce`.
PyramidInfo write_container(const std::string& format, const std::string& path,
                            const PyramidProducer& produce, const Params& params,
                            const CRS& recorded,
                            const std::optional<crs::CoordinateSystem>& engine,
                            const TileOptions& options) {
    const std::string name = params.get_string("layer_name");
    if (format == "gpkg") {
        GeoPackageOptions gpkg;
        gpkg.table_name = name.empty() ? "tiles" : name;
        gpkg.srs_wkt = source_wkt(engine, recorded);
        return write_geopackage(path, produce, gpkg);
    }
    if (format == "mbtiles") {
        if (options.profile != TileProfile::Mercator) {
            throw ValueError("MBTiles holds Web Mercator tiles; use global_profile=mercator");
        }
        MbtilesOptions mb;
        mb.name = name.empty() ? "tiles" : name;
        return write_mbtiles(path, produce, mb);
    }
    if (format == "kmz") {
        if (options.profile == TileProfile::Source) {
            throw ValueError("KMZ needs global_profile mercator or geodetic");
        }
        KmzOptions kmz;
        kmz.name = name.empty() ? "tiles" : name;
        kmz.folder_depth = static_cast<int>(params.get_int("folder_depth"));
        return write_kmz(path, produce, kmz);
    }
    // "tiles"
    XyzOptions xyz;
    const std::string scheme = lower(params.get_string("tile_scheme"));
    if (scheme != "xyz" && scheme != "tms") {
        throw ValueError("tile_scheme must be xyz or tms");
    }
    xyz.tms_rows = scheme == "tms";
    xyz.write_metadata = params.get_bool("tile_metadata");
    xyz.title = name.empty() ? "tiles" : name;
    return write_xyz_tree(path, produce, xyz);
}

}  // namespace

void declare_format_params(Params& params, bool elevation) {
    ParamSpec format{"format", ParamType::String, std::string{"geotiff"},
                     elevation ? "Output format: geotiff (default), gpkg (GeoPackage tiles), "
                                 "mbtiles, tiles (XYZ/TMS directory of terrain-RGB PNGs), asc "
                                 "(ESRI ASCII grid), bil (+ .hdr), xyz (x y z text rows) or "
                                 "contours (GeoJSON). Everything but geotiff ignores the "
                                 "GeoTIFF layout parameters."
                               : "Output format: geotiff (default), gpkg (GeoPackage tiles), "
                                 "mbtiles, tiles (XYZ/TMS directory) or kmz (super-overlay). "
                                 "Everything but geotiff ignores the GeoTIFF layout "
                                 "parameters; `path` is a directory for tiles."};
    format.choices = elevation
                         ? std::vector<std::string>{"geotiff", "gpkg", "mbtiles", "tiles", "asc",
                                                    "bil", "xyz", "contours"}
                         : std::vector<std::string>{"geotiff", "gpkg", "mbtiles", "tiles", "kmz"};
    params.declare(format);
    params.declare({"global_profile", ParamType::String, std::string{},
                    "Tile matrix of the tile formats: mercator (EPSG:3857), geodetic (EPSG:4326) "
                    "or source (the raster's own CRS). Empty picks mercator, or geodetic for "
                    "kmz."});
    ParamSpec levels{"tile_levels", ParamType::Int, std::int64_t{6},
                     "Number of zoom levels written by a tile format, counted down from the "
                     "native resolution."};
    levels.minimum = std::int64_t{1};
    levels.maximum = std::int64_t{25};
    params.declare(levels);
    ParamSpec max_zoom{"max_zoom", ParamType::Int, std::int64_t{-1},
                       "Highest zoom of a tile format. -1 picks the first zoom no coarser than "
                       "the raster."};
    max_zoom.minimum = std::int64_t{-1};
    max_zoom.maximum = std::int64_t{24};
    params.declare(max_zoom);
    if (!elevation) {
        params.declare({"tile_format", ParamType::String, std::string{"png"},
                        "Tile image codec: png (keeps transparency) or jpeg (smaller, no alpha; "
                        "uses jpeg_quality)."});
    }
    params.declare({"tile_scheme", ParamType::String, std::string{"xyz"},
                    "Row numbering of the `tiles` directory: xyz (from the top) or tms (from the "
                    "bottom)."});
    params.declare({"tile_metadata", ParamType::Bool, true,
                    "Write scheme.json (and tilemapresource.xml for tms) next to the tiles."});
    params.declare({"layer_name", ParamType::String, std::string{"tiles"},
                    "Name of the GeoPackage tile table, the MBTiles name or the KMZ document."});
    ParamSpec depth{"folder_depth", ParamType::Int, std::int64_t{1},
                    "KMZ: zoom levels one KML document carries inline before NetworkLinks load "
                    "the next level."};
    depth.minimum = std::int64_t{1};
    depth.maximum = std::int64_t{16};
    params.declare(depth);
    if (elevation) {
        ParamSpec interval{"contour_interval", ParamType::Float, 10.0,
                           "Contour spacing in height units (format=contours)."};
        interval.minimum = 1e-9;
        params.declare(interval);
        params.declare({"contour_base", ParamType::Float, 0.0,
                        "Height of the contour grid origin: levels are base + k * interval."});
        ParamSpec tolerance{"contour_tolerance", ParamType::Float, 0.0,
                            "Douglas-Peucker simplification tolerance in raster units; 0 keeps "
                            "every vertex."};
        tolerance.minimum = 0.0;
        params.declare(tolerance);
        ParamSpec digits{"text_digits", ParamType::Int, std::int64_t{9},
                         "Significant digits of the asc and xyz text values."};
        digits.minimum = std::int64_t{1};
        digits.maximum = std::int64_t{17};
        params.declare(digits);
    }
}

std::string selected_format(const Params& params, bool elevation, const char* task) {
    std::string format = lower(params.get_string("format"));
    if (format.empty()) {
        format = "geotiff";
    }
    const std::vector<std::string> allowed =
        elevation ? std::vector<std::string>{"geotiff", "gpkg", "mbtiles", "tiles", "asc", "bil",
                                             "xyz", "contours"}
                  : std::vector<std::string>{"geotiff", "gpkg", "mbtiles", "tiles", "kmz"};
    if (std::find(allowed.begin(), allowed.end(), format) == allowed.end()) {
        std::string list;
        for (const std::string& name : allowed) {
            list += (list.empty() ? "" : ", ") + name;
        }
        throw ValueError(std::string(task) + ": unknown format '" + format + "'; use " + list);
    }
    return format;
}

void export_orthomosaic_format(const std::string& format, const std::string& path,
                               const GeoRaster<std::uint8_t>& raster, const CRS& crs,
                               const Params& params, const char* task) {
    require_tile_dir_or_file(path, task);
    const std::optional<crs::CoordinateSystem> engine = engine_crs(crs);
    const TileOptions options = tile_options(params, format, false);
    const PyramidProducer produce = ortho_producer(raster, engine, crs.epsg, options);
    const PyramidInfo info = write_container(format, path, produce, params, crs, engine, options);
    log_pyramid(task, format, info, path);
}

void export_orthomosaic_format_streaming(const std::string& format, const std::string& path,
                                         const RasterGrid& grid,
                                         const U8WindowReader& read_source, const CRS& crs,
                                         const Params& params, const char* task) {
    require_tile_dir_or_file(path, task);
    const std::optional<crs::CoordinateSystem> engine = engine_crs(crs);
    const TileOptions options = tile_options(params, format, false);
    const PyramidProducer produce = ortho_stream_producer(grid, read_source, engine, crs.epsg, options);
    const PyramidInfo info = write_container(format, path, produce, params, crs, engine, options);
    log_pyramid(task, format, info, path);
}

void export_elevation_format(const std::string& format, const std::string& path,
                             const GeoRaster<float>& raster, const CRS& crs, float nodata,
                             const Params& params, const char* task) {
    require_tile_dir_or_file(path, task);
    if (format == "asc") {
        write_asc_grid(path, raster, nodata, static_cast<int>(params.get_int("text_digits")));
        return;
    }
    if (format == "bil") {
        write_bil_grid(path, raster, nodata);
        return;
    }
    if (format == "xyz") {
        write_xyz_points(path, raster, nodata, static_cast<int>(params.get_int("text_digits")));
        return;
    }
    if (format == "contours") {
        ContourOptions co;
        co.interval = params.get_float("contour_interval");
        co.base = params.get_float("contour_base");
        co.simplify_tolerance = params.get_float("contour_tolerance");
        co.nodata = nodata;
        const ShapeLayer layer = build_contours(raster, co);
        write_contours_geojson(path, layer, crs.epsg);
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << task << ": " << layer.size() << " contour lines -> " << path;
        }
        return;
    }
    const std::optional<crs::CoordinateSystem> engine = engine_crs(crs);
    const TileOptions options = tile_options(params, format, true);
    const PyramidProducer produce =
        dem_producer(raster, nodata, engine, crs.epsg, options);
    const PyramidInfo info = write_container(format, path, produce, params, crs, engine, options);
    log_pyramid(task, format, info, path);
}

}  // namespace alphashape::elevation
