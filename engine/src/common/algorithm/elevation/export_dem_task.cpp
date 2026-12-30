#include "common/algorithm/elevation/export_dem_task.hpp"

#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/elevation/export_crs.hpp"
#include "common/algorithm/elevation/export_formats.hpp"
#include "common/algorithm/elevation/height_label.hpp"
#include "common/algorithm/elevation/palette.hpp"
#include "common/core/assets.hpp"
#include "common/core/document.hpp"
#include "model/raster/geotiff.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

/// The world-file path for a GeoTIFF at `path`: the same directory and stem with
/// a ".tfw" extension.
std::string world_file_path(const std::string& path) {
    const fs::path file(path);
    return (file.parent_path() / (file.stem().string() + ".tfw")).string();
}

}  // namespace

void ExportDemTask::declare_params(Params& params) const {
    params.declare({"path", ParamType::String, std::string{},
                    "Destination GeoTIFF path. Required."});
    params.declare({"nodata", ParamType::Float, -32767.0,
                    "Sentinel written for unmeasured cells (GDAL_NODATA)."});
    params.declare({"tiled", ParamType::Bool, true, "Write a tiled GeoTIFF."});
    params.declare({"tile_size", ParamType::Int, std::int64_t{256},
                    "Tile edge in pixels (a multiple of 16) when tiled."});
    params.declare({"compression", ParamType::String, std::string{},
                    "Pixel compression: none, deflate, lzw, packbits or jpeg (jpeg: 8-bit grey/RGB "
                    "only). Empty keeps the historical Deflate."});
    params.declare({"jpeg_quality", ParamType::Int, std::int64_t{90},
                    "JPEG quality 1..100 when compression is jpeg."});
    params.declare({"cog", ParamType::Bool, false,
                    "Write the Cloud-Optimized GeoTIFF layout (needs tiled)."});
    params.declare({"overview_levels", ParamType::Int, std::int64_t{0},
                    "Internal overview levels (each half the previous). 0 = none, "
                    "N = N levels, -1 = until the smallest fits one tile. Non-zero "
                    "implies the Cloud-Optimized layout."});
    params.declare({"strip_height", ParamType::Int, std::int64_t{0},
                    "Rows per strip. 0 keeps the layout chosen by `tiled`; N > 0 writes a "
                    "stripped GeoTIFF with N rows per strip. With overview_levels the "
                    "strips and the overviews are streamed, so memory stays bounded."});
    params.declare({"bigtiff", ParamType::Bool, false,
                    "Force a BigTIFF container (automatic above 4 GB)."});
    params.declare({"vertical_epsg", ParamType::Int, std::int64_t{0},
                    "EPSG code of the vertical CRS, written as VerticalCSTypeGeoKey. "
                    "0 writes none."});
    params.declare({"vertical_crs", ParamType::String, std::string{},
                    "Opt-in: write ORTHOMETRIC heights instead of the DEM's ellipsoidal ones. "
                    "An EPSG vertical CRS (\"EPSG:5773\", \"EGM96\", \"EGM2008\", ...) whose "
                    "geoid grid PROJ finds (PROJ_DATA / proj-data). Each height h becomes h - N, "
                    "N being the geoid undulation. A missing grid is an error, never N = 0. "
                    "Empty (default) keeps ellipsoidal heights."});
    params.declare({"geoid_grid", ParamType::String, std::string{},
                    "Opt-in alternative to vertical_crs: path of a geoid grid (single-band "
                    "float32 GeoTIFF of undulations in metres). With vertical_crs empty the "
                    "datum is named after the file."});
    params.declare({"world_file", ParamType::Bool, false,
                    "Also write an ESRI world file next to the GeoTIFF."});
    params.declare({"asset_id", ParamType::Int, std::int64_t{-1},
                    "Id of the elevation to write. -1 selects the active one."});
    params.declare({"projection", ParamType::Int, std::int64_t{0},
                    "Target EPSG code for the written file. 0 keeps the elevation's own "
                    "CRS. A different CRS reprojects the DEM on the fly; kept for "
                    "compatibility, `crs` is the general form and setting both to "
                    "disagreeing values is an error."});
    params.declare({"crs", ParamType::String, std::string{},
                    "Target coordinate system as \"EPSG:<code>\", a PROJ string or WKT. "
                    "Empty keeps the elevation's own CRS; when both `projection` and `crs` "
                    "are set they must agree."});
    ParamSpec resolution{"resolution", ParamType::Float, 0.0,
                         "Output cell size in TARGET CRS units (metres, or degrees for a "
                         "geographic CRS). 0 keeps the DEM's own ground sample distance."};
    resolution.minimum = 0.0;
    params.declare(resolution);
    params.declare({"palette", ParamType::String, std::string{},
                    "Write a coloured RGBA GeoTIFF instead of the float heights: a built-in "
                    "palette name (terrain, grey, viridis, spectral, elevation). Empty (default) "
                    "writes the float DEM. Needs an 8-bit-capable compression (not jpeg)."});
    params.declare({"palette_lut", ParamType::String, std::string{},
                    "Path of a user colour table (one \"r g b\" line per colour) used instead of "
                    "a named palette; implies a coloured export."});
    params.declare({"palette_min", ParamType::Float, 0.0,
                    "Height at the low end of the palette. With palette_max <= palette_min the "
                    "DEM's own range is used."});
    params.declare({"palette_max", ParamType::Float, 0.0, "Height at the high end of the palette."});
    params.declare({"palette_reverse", ParamType::Bool, false, "Flip the palette."});
    params.declare({"hillshade", ParamType::Bool, false,
                    "Modulate the palette colours by a hillshade (coloured export only)."});
    // Tile / grid / contour formats; the default "geotiff" changes nothing.
    elevation::declare_format_params(params, /*elevation=*/true);
}

std::vector<Stage> ExportDemTask::stages() const {
    return {Stage{"validate", 0}, Stage{"write", 0}};
}

void ExportDemTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("validate", 0.0);
    const std::string path = params.get_string("path");
    if (path.empty()) {
        throw ValueError("path is required");
    }

    const Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ExportDem needs an active chunk");
    }
    const std::int64_t asset_id = params.get_int("asset_id");
    if (asset_id > std::numeric_limits<std::int32_t>::max()) {
        throw ValueError("ExportDem: asset_id " + std::to_string(asset_id) +
                         " is out of range");
    }
    const std::int32_t wanted =
        asset_id < 0 ? chunk->active_elevation_id() : static_cast<std::int32_t>(asset_id);
    const ElevationAsset* asset = find_asset(chunk->elevations(), wanted);
    if (asset == nullptr && asset_id >= 0) {
        throw ValueError("ExportDem: no elevation asset with id " +
                         std::to_string(asset_id) + " in this chunk");
    }
    if (asset == nullptr || !asset->data) {
        throw Error("No elevation model");
    }
    const Elevation& elevation = *asset->data;
    if (elevation.empty()) {
        throw Error("No elevation model");
    }

    GeoTiffOptions options;
    options.epsg = elevation.epsg();
#if defined(ALPHASHAPE_USE_PROJ)
    // Carry the whole CRS, not just its code: a custom (uncoded) definition
    // then travels in the citation key as WKT2 instead of being lost. A
    // malformed stored definition is an error, not a silent local file.
    try {
        options.crs.emplace(static_cast<crs::CoordinateSystem>(elevation.crs));
    } catch (const ValueError& error) {
        throw ValueError("ExportDem: the stored CRS could not be read (" +
                         std::string(error.what()) + ")");
    }
#endif
    options.tiled = params.get_bool("tiled");
    options.tile_size = static_cast<int>(params.get_int("tile_size"));
    options.deflate = true;
    options.compression = parse_geotiff_compression(params.get_string("compression"));
    options.jpeg_quality = static_cast<int>(params.get_int("jpeg_quality"));
    options.cog = params.get_bool("cog");
    options.overview_levels = static_cast<int>(params.get_int("overview_levels"));
    options.strip_height = static_cast<int>(params.get_int("strip_height"));
    options.bigtiff = params.get_bool("bigtiff");
    options.vertical_epsg = static_cast<int>(params.get_int("vertical_epsg"));
    options.nodata = params.get_float("nodata");
    const bool world_file = params.get_bool("world_file");
    // The export CRS request: an unset request writes the raster as
    // stored; a target CRS reprojects it and the file declares the target.
    const elevation::ExportCrs target =
        elevation::parse_export_crs(params.get_int("projection"), params.get_string("crs"),
                                    params.get_float("resolution"), "ExportDem");
    const std::string format = elevation::selected_format(params, true, "ExportDem");
    // Opening the geoid is part of validation: a missing grid fails here, before
    // any raster work, and names what to install.
    const elevation::HeightConversionRequest conversion{params.get_string("vertical_crs"),
                                                        params.get_string("geoid_grid")};
    std::optional<elevation::HeightConverter> converter;
    if (conversion.requested()) {
        converter.emplace(elevation::HeightConverter::create(conversion, "ExportDem"));
    }
    progress.update("validate", 1.0);

    progress.update("write", 0.0);
    GeoRaster<float> raster = elevation::reproject_for_export(
        elevation.full_raster(), elevation.crs, elevation.nodata,
        static_cast<float>(params.get_float("nodata")), target, "ExportDem");
    options.epsg = elevation::export_epsg(elevation.crs, target);
#if defined(ALPHASHAPE_USE_PROJ)
    // A reprojected export declares the TARGET CRS, not the stored one.
    if (target.requested()) {
        options.crs.emplace(static_cast<crs::CoordinateSystem>(target.crs));
    }
    if (converter) {
        if (!options.crs.has_value() || !options.crs->is_set()) {
            throw ValueError("ExportDem: converting heights needs a georeferenced DEM");
        }
        elevation::convert_dem_heights(raster, *options.crs,
                                       static_cast<float>(params.get_float("nodata")),
                                       *converter, "ExportDem");
    }
#endif
    // The vertical reference the written heights are in. Metadata only: it adds
    // vertical GeoKeys and never touches the pixels or the horizontal keys. A
    // `vertical_epsg` the caller set explicitly keeps its code.
    const crs::VerticalCrs* converted = converter ? &converter->vertical() : nullptr;
    const crs::HeightLabel height_label =
        elevation::label_heights(target.requested() ? target.crs : elevation.crs, converted);
    if (format != "geotiff") {
        // A requested target CRS is what the reprojected raster is in.
        elevation::export_elevation_format(format, path, raster,
                                           target.requested() ? target.crs : elevation.crs,
                                           static_cast<float>(params.get_float("nodata")),
                                           params, "ExportDem");
        progress.update("write", 1.0);
        return;
    }
    const std::string palette = params.get_string("palette");
    const std::string palette_lut = params.get_string("palette_lut");
    if (!palette.empty() || !palette_lut.empty()) {
        Elevation shown;
        shown.raster = raster;
        shown.nodata = static_cast<float>(params.get_float("nodata"));
        elevation::PaletteOptions colours;
        if (!palette.empty()) {
            colours.name = palette;
        }
        if (!palette_lut.empty()) {
            colours.lut = elevation::read_lut_file(palette_lut);
        }
        colours.min_height = params.get_float("palette_min");
        colours.max_height = params.get_float("palette_max");
        colours.reverse = params.get_bool("palette_reverse");
        colours.hillshade = params.get_bool("hillshade");
        write_geotiff(path, elevation::render_dem_rgba(shown, colours), options);
    } else {
        if (options.vertical_epsg == 0) {
            options.vertical_epsg = height_label.vertical_cs_type;
            options.vertical_citation = height_label.citation;
        }
        options.vertical_units = height_label.units;
        write_geotiff(path, raster, options);
    }
    if (world_file) {
        write_world_file(world_file_path(path), raster.grid);
    }
    progress.update("write", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ExportDem: " << raster.grid.width << "x"
                            << raster.grid.height << " cells, epsg " << options.epsg
                            << (target.requested() ? " (reprojected)" : "") << ", "
                            << height_label.text
                            << " (asset " << asset->id << ") -> " << path
                            << (world_file ? " (+ .tfw)" : "");
    }
}

}  // namespace alphashape
