#include "common/algorithm/raster/export_raster_task.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/raster/export_raster.hpp"
#include "common/algorithm/raster/raster_transform.hpp"
#include "common/core/assets.hpp"
#include "common/core/document.hpp"

namespace alphashape {
namespace {

double parse_number(const std::string& text, const char* what) {
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0' || !std::isfinite(value)) {
        throw ValueError(std::string("ExportRaster: ") + what + " has a bad number '" + text +
                         "'");
    }
    return value;
}

std::vector<std::string> split(const std::string& text, char separator) {
    std::vector<std::string> parts;
    std::string current;
    std::istringstream stream(text);
    while (std::getline(stream, current, separator)) {
        const std::size_t a = current.find_first_not_of(" \t");
        const std::size_t b = current.find_last_not_of(" \t");
        parts.push_back(a == std::string::npos ? std::string{} : current.substr(a, b - a + 1));
    }
    return parts;
}

/// "1,2,3" -> {1, 2, 3}; empty text = an empty map (identity).
std::vector<int> parse_band_map(const std::string& text) {
    std::vector<int> bands;
    if (text.find_first_not_of(" \t") == std::string::npos) {
        return bands;
    }
    for (const std::string& part : split(text, ',')) {
        if (part.empty()) {
            continue;
        }
        const double value = parse_number(part, "transform_band_map");
        if (value < 1.0 || value > 8.0 || value != std::floor(value)) {
            throw ValueError("ExportRaster: transform_band_map entries must be integers in "
                             "1..8");
        }
        bands.push_back(static_cast<int>(value));
    }
    return bands;
}

/// Applies a chunk's stored default transform (the text form
/// Chunk.raster_transform writes) to the export options, when the caller left
/// `transform` empty. With nothing stored the options are untouched, so the
/// output stays byte-identical to the historical export.
void apply_stored_transform(const Chunk& chunk, raster::RasterExportOptions& options) {
    if (!options.transform.empty()) {
        return;
    }
    const std::string* stored = chunk.meta().find(kMetaRasterTransform);
    if (stored == nullptr || stored->empty()) {
        return;
    }
    const RasterTransformOptions transform = parse_raster_transform_text(*stored);
    options.transform = raster_transform_name(transform.type);
    options.transform_expression = transform.expression;
    options.transform_index = transform.index_name;
    options.transform_band_map = transform.band_map;
    options.transform_min = transform.min_value;
    options.transform_max = transform.max_value;
    options.transform_palette = transform.palette;
    options.transform_reverse_palette = transform.reverse_palette;
    options.transform_nir_band = transform.nir_band;
    options.transform_red_band = transform.red_band;
    options.transform_green_band = transform.green_band;
}

std::optional<std::array<double, 4>> parse_region(const std::string& text) {
    if (text.find_first_not_of(" \t") == std::string::npos) {
        return std::nullopt;
    }
    const std::vector<std::string> parts = split(text, ',');
    if (parts.size() != 4) {
        throw ValueError("ExportRaster: region must be 'min_x,min_y,max_x,max_y'");
    }
    std::array<double, 4> region{};
    for (std::size_t i = 0; i < 4; ++i) {
        region[i] = parse_number(parts[i], "region");
    }
    return region;
}

std::vector<elevation::CutRing> parse_boundary(const std::string& text) {
    std::vector<elevation::CutRing> rings;
    if (text.find_first_not_of(" \t") == std::string::npos) {
        return rings;
    }
    for (const std::string& ring_text : split(text, '|')) {
        elevation::CutRing ring;
        for (const std::string& vertex : split(ring_text, ';')) {
            if (vertex.empty()) {
                continue;
            }
            const std::vector<std::string> xy = split(vertex, ',');
            if (xy.size() != 2) {
                throw ValueError("ExportRaster: boundary vertices are 'x,y'");
            }
            ring.emplace_back(parse_number(xy[0], "boundary"), parse_number(xy[1], "boundary"));
        }
        rings.push_back(std::move(ring));
    }
    return rings;
}

/// Polygon shapes of `layer`, their (x, y) read as OUTPUT-CRS coordinates.
std::vector<elevation::CutRing> shape_rings(const Chunk& chunk, const std::string& layer,
                                            int output_epsg) {
    std::vector<elevation::CutRing> rings;
    for (const Shape& shape : chunk.shapes().features) {
        if (shape.layer != layer || shape.type != ShapeType::Polygon ||
            shape.vertices.size() < 3) {
            continue;
        }
        const auto epsg = shape.attributes.find("EPSG");
        if (epsg != shape.attributes.end()) {
            const int code = std::atoi(epsg->second.c_str());
            if (code != output_epsg) {
                throw ValueError("ExportRaster: shape '" + shape.label + "' is in EPSG:" +
                                 epsg->second + " but the output CRS is EPSG:" +
                                 std::to_string(output_epsg) +
                                 "; boundary polygons must be in the output CRS");
            }
        }
        elevation::CutRing ring;
        for (const Eigen::Vector3d& v : shape.vertices) {
            ring.emplace_back(v.x(), v.y());
        }
        rings.push_back(std::move(ring));
    }
    return rings;
}

}  // namespace

void ExportRasterTask::declare_params(Params& params) const {
    ParamSpec type{"raster_type", ParamType::String, std::string{"elevation"},
                   "Which product to export: elevation or orthomosaic."};
    type.choices = {"elevation", "orthomosaic"};
    params.declare(type);
    params.declare({"asset_id", ParamType::Int, std::int64_t{-1},
                    "Id of the asset to export. -1 selects the active one."});
    params.declare({"path", ParamType::String, std::string{},
                    "Destination file or directory. Required."});
    params.declare({"format", ParamType::String, std::string{},
                    "Output format: tif, cog, gpkg, mbtiles, kmz, xyz, tms, asc, bil, "
                    "contours, png, jpg or bmp. Empty infers it from the path extension."});
    params.declare({"epsg", ParamType::Int, std::int64_t{0},
                    "Target EPSG code. 0 keeps the raster's own CRS; a different code "
                    "reprojects the raster on the fly."});
    ParamSpec resolution{"resolution", ParamType::Float, 0.0,
                         "Output cell size in target CRS units. 0 keeps the source GSD."};
    resolution.minimum = 0.0;
    params.declare(resolution);
    params.declare({"region", ParamType::String, std::string{},
                    "Output window \"min_x,min_y,max_x,max_y\" in the target CRS. Empty = "
                    "the whole raster."});
    params.declare({"clip_to_boundary", ParamType::Bool, false,
                    "Mask every cell whose centre is outside the cut polygon(s): `boundary` "
                    "when given, else the polygon shapes of `boundary_layer`."});
    params.declare({"boundary", ParamType::String, std::string{},
                    "Cut polygon in the target CRS as \"x,y;x,y;x,y\" (rings separated by "
                    "'|')."});
    params.declare({"boundary_layer", ParamType::String, std::string{"Default"},
                    "Shape layer whose polygons cut the raster when clip_to_boundary is set "
                    "and `boundary` is empty."});
    params.declare({"tiled", ParamType::Bool, true, "Write a tiled GeoTIFF."});
    params.declare({"tile_size", ParamType::Int, std::int64_t{256},
                    "GeoTIFF tile edge in pixels (a multiple of 16) when tiled."});
    params.declare({"compression", ParamType::String, std::string{},
                    "GeoTIFF pixel compression: none, deflate, lzw, packbits or jpeg. Empty keeps "
                    "Deflate."});
    params.declare({"jpeg_quality", ParamType::Int, std::int64_t{90},
                    "JPEG quality 1..100 when compression is jpeg."});
    params.declare({"cog", ParamType::Bool, false,
                    "Write the Cloud-Optimized GeoTIFF layout (needs tiled)."});
    params.declare({"overview_levels", ParamType::Int, std::int64_t{0},
                    "Internal overview levels. 0 = none, N = N levels, -1 = until the "
                    "smallest fits one tile. Non-zero implies the COG layout."});
    params.declare({"strip_height", ParamType::Int, std::int64_t{0},
                    "Rows per strip. 0 keeps the layout chosen by `tiled`; N > 0 writes a "
                    "stripped GeoTIFF with N rows per strip. With overview_levels the "
                    "strips and the overviews are streamed, so memory stays bounded."});
    params.declare({"bigtiff", ParamType::Bool, false,
                    "Force a BigTIFF container (automatic above 4 GB)."});
    params.declare({"vertical_epsg", ParamType::Int, std::int64_t{0},
                    "EPSG code of the vertical CRS, written as VerticalCSTypeGeoKey. 0 "
                    "writes none."});
    params.declare({"world_file", ParamType::Bool, false,
                    "Also write an ESRI world file next to the GeoTIFF."});
    params.declare({"kml", ParamType::Bool, false,
                    "Also write a sibling .kml GroundOverlay next to the GeoTIFF."});
    params.declare({"alpha", ParamType::Bool, true,
                    "Orthomosaic GeoTIFF: write RGBA (alpha 0 = no data). False writes RGB "
                    "with nodata cells black."});
    params.declare({"white_background", ParamType::Bool, false,
                    "Image exports: paint transparent cells opaque white instead of black."});
    ParamSpec bands{"bands", ParamType::String, std::string{"display"},
                    "Orthomosaic with 16-bit spectral bands: \"display\" (the default, the "
                    "current 8-bit RGBA output) or \"all\" (a multi-band 16-bit GeoTIFF). "
                    "Ignored when the orthomosaic has no bands."};
    bands.choices = {"display", "all"};
    params.declare(bands);
    params.declare({"split_bands", ParamType::Bool, false,
                    "With bands=all, write one file per band (\"<stem>_b1.tif\"...) instead "
                    "of a stacked multi-band file."});
    ParamSpec transform{"transform", ParamType::String, std::string{},
                        "Raster transform over the 16-bit bands: none, index, pseudocolour or "
                        "falsecolour. Empty = none. Needs an orthomosaic with bands."};
    transform.choices = {"", "none", "index", "pseudocolour", "falsecolour"};
    params.declare(transform);
    params.declare({"transform_expression", ParamType::String, std::string{},
                    "Calculator expression for the index/pseudocolour transform (B1..B8)."});
    params.declare({"transform_index", ParamType::String, std::string{},
                    "Built-in index name (NDVI, GNDVI, NDRE, EVI, SAVI) when "
                    "transform_expression is empty."});
    params.declare({"transform_band_map", ParamType::String, std::string{},
                    "Comma-separated 1-based band indices the expression's B1..Bn map to. "
                    "Empty = identity."});
    params.declare({"transform_min", ParamType::Float, 0.0,
                    "Index value mapped to 0; 0 with transform_max 0 uses the valid range."});
    params.declare({"transform_max", ParamType::Float, 0.0,
                    "Index value mapped to 1; see transform_min."});
    params.declare({"transform_palette", ParamType::String, std::string{"viridis"},
                    "Palette for the pseudocolour transform."});
    params.declare({"transform_reverse_palette", ParamType::Bool, false,
                    "Reverse the pseudocolour palette."});
    params.declare({"transform_nir_band", ParamType::Int, std::int64_t{1},
                    "falsecolour: 1-based NIR band."});
    params.declare({"transform_red_band", ParamType::Int, std::int64_t{2},
                    "falsecolour: 1-based Red band."});
    params.declare({"transform_green_band", ParamType::Int, std::int64_t{3},
                    "falsecolour: 1-based Green band."});
    params.declare({"nodata", ParamType::Float, -32767.0,
                    "Sentinel written for unmeasured elevation cells (GDAL_NODATA)."});
    params.declare({"palette", ParamType::String, std::string{},
                    "Colour palette for an elevation image export: terrain, grey, viridis, "
                    "spectral or elevation. Empty = none."});
    ParamSpec block_width{"block_width", ParamType::Int, std::int64_t{0},
                          "Split the export into blocks this many cells wide. 0 = no split."};
    block_width.minimum = std::int64_t{0};
    params.declare(block_width);
    ParamSpec block_height{"block_height", ParamType::Int, std::int64_t{0},
                           "Split the export into blocks this many cells high. 0 = no split."};
    block_height.minimum = std::int64_t{0};
    params.declare(block_height);
    params.declare({"global_profile", ParamType::String, std::string{},
                    "Tile matrix of the tile formats: mercator, geodetic or source. Empty "
                    "picks mercator, or geodetic for kmz."});
    ParamSpec levels{"tile_levels", ParamType::Int, std::int64_t{6},
                     "Number of zoom levels written by a tile format."};
    levels.minimum = std::int64_t{1};
    levels.maximum = std::int64_t{25};
    params.declare(levels);
    ParamSpec max_zoom{"max_zoom", ParamType::Int, std::int64_t{-1},
                       "Highest zoom of a tile format. -1 picks the first zoom no coarser "
                       "than the raster."};
    max_zoom.minimum = std::int64_t{-1};
    max_zoom.maximum = std::int64_t{24};
    params.declare(max_zoom);
    params.declare({"tile_format", ParamType::String, std::string{"png"},
                    "Tile image codec: png (keeps transparency) or jpeg."});
    params.declare({"tile_scheme", ParamType::String, std::string{"xyz"},
                    "Row numbering of the `xyz`/`tms` directory: xyz or tms."});
    params.declare({"save_scheme", ParamType::Bool, true,
                    "Write scheme.json (and tilemapresource.xml for tms) next to the tiles."});
    params.declare({"layer_name", ParamType::String, std::string{"tiles"},
                    "Name of the GeoPackage tile table, the MBTiles name or the KMZ "
                    "document."});
    ParamSpec depth{"folder_depth", ParamType::Int, std::int64_t{1},
                    "KMZ: zoom levels one KML document carries inline before NetworkLinks "
                    "load the next level."};
    depth.minimum = std::int64_t{1};
    depth.maximum = std::int64_t{16};
    params.declare(depth);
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

std::vector<Stage> ExportRasterTask::stages() const {
    return {Stage{"validate", 0}, Stage{"write", 0}};
}

void ExportRasterTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("validate", 0.0);
    const std::string path = params.get_string("path");
    if (path.empty()) {
        throw ValueError("path is required");
    }
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ExportRaster needs an active chunk");
    }
    const std::string raster_type = params.get_string("raster_type");
    if (raster_type != "elevation" && raster_type != "orthomosaic") {
        throw ValueError("ExportRaster: raster_type must be elevation or orthomosaic");
    }
    const bool is_elevation = raster_type == "elevation";
    const std::int64_t asset_id = params.get_int("asset_id");
    if (asset_id > std::numeric_limits<std::int32_t>::max()) {
        throw ValueError("ExportRaster: asset_id " + std::to_string(asset_id) +
                         " is out of range");
    }

    raster::RasterExportOptions options;
    options.path = path;
    options.format = params.get_string("format");
    options.epsg = static_cast<int>(params.get_int("epsg"));
    options.resolution = params.get_float("resolution");
    options.region = parse_region(params.get_string("region"));
    options.tiled = params.get_bool("tiled");
    options.tile_size = static_cast<int>(params.get_int("tile_size"));
    options.compression = params.get_string("compression");
    options.jpeg_quality = static_cast<int>(params.get_int("jpeg_quality"));
    options.cog = params.get_bool("cog");
    options.overview_levels = static_cast<int>(params.get_int("overview_levels"));
    options.strip_height = static_cast<int>(params.get_int("strip_height"));
    options.bigtiff = params.get_bool("bigtiff");
    options.vertical_epsg = static_cast<int>(params.get_int("vertical_epsg"));
    options.world_file = params.get_bool("world_file");
    options.kml = params.get_bool("kml");
    options.alpha = params.get_bool("alpha");
    options.white_background = params.get_bool("white_background");
    options.bands = params.get_string("bands");
    options.split_bands = params.get_bool("split_bands");
    options.transform = params.get_string("transform");
    options.transform_expression = params.get_string("transform_expression");
    options.transform_index = params.get_string("transform_index");
    options.transform_band_map = parse_band_map(params.get_string("transform_band_map"));
    options.transform_min = params.get_float("transform_min");
    options.transform_max = params.get_float("transform_max");
    options.transform_palette = params.get_string("transform_palette");
    options.transform_reverse_palette = params.get_bool("transform_reverse_palette");
    options.transform_nir_band = static_cast<int>(params.get_int("transform_nir_band"));
    options.transform_red_band = static_cast<int>(params.get_int("transform_red_band"));
    options.transform_green_band = static_cast<int>(params.get_int("transform_green_band"));
    options.nodata = static_cast<float>(params.get_float("nodata"));
    options.palette = params.get_string("palette");
    options.block_width = static_cast<int>(params.get_int("block_width"));
    options.block_height = static_cast<int>(params.get_int("block_height"));
    options.global_profile = params.get_string("global_profile");
    options.tile_levels = static_cast<int>(params.get_int("tile_levels"));
    options.max_zoom = static_cast<int>(params.get_int("max_zoom"));
    options.tile_format = params.get_string("tile_format");
    options.tile_scheme = params.get_string("tile_scheme");
    options.save_scheme = params.get_bool("save_scheme");
    options.layer_name = params.get_string("layer_name");
    options.folder_depth = static_cast<int>(params.get_int("folder_depth"));
    options.contour_interval = params.get_float("contour_interval");
    options.contour_base = params.get_float("contour_base");
    options.contour_tolerance = params.get_float("contour_tolerance");
    options.text_digits = static_cast<int>(params.get_int("text_digits"));

    // The boundary clip: an explicit polygon, else the shapes of a layer.
    if (params.get_bool("clip_to_boundary")) {
        std::vector<elevation::CutRing> rings = parse_boundary(params.get_string("boundary"));
        if (rings.empty()) {
            rings = shape_rings(*chunk, params.get_string("boundary_layer"), options.epsg);
        }
        if (rings.empty()) {
            throw ValueError("ExportRaster: clip_to_boundary is set but there is no boundary "
                             "polygon (pass `boundary` or add a polygon shape)");
        }
        options.boundary = std::move(rings);
    }
    progress.update("validate", 1.0);

    progress.update("write", 0.0);
    if (is_elevation) {
        const std::int32_t wanted =
            asset_id < 0 ? chunk->active_elevation_id() : static_cast<std::int32_t>(asset_id);
        const ElevationAsset* asset = find_asset(chunk->elevations(), wanted);
        if (asset == nullptr && asset_id >= 0) {
            throw ValueError("ExportRaster: no elevation asset with id " +
                             std::to_string(asset_id) + " in this chunk");
        }
        if (asset == nullptr || !asset->data || asset->data->empty()) {
            throw Error("No elevation model");
        }
        options.source_nodata = asset->data->nodata;
        // An empty `transform` falls back to the chunk's stored default, so a
        // caller that set Chunk.raster_transform once gets it on every export.
        apply_stored_transform(*chunk, options);
        raster::export_elevation(asset->data->raster, asset->data->crs, options);
    } else {
        const std::int32_t wanted = asset_id < 0 ? chunk->active_orthomosaic_id()
                                                 : static_cast<std::int32_t>(asset_id);
        const OrthomosaicAsset* asset = find_asset(chunk->orthomosaics(), wanted);
        if (asset == nullptr && asset_id >= 0) {
            throw ValueError("ExportRaster: no orthomosaic asset with id " +
                             std::to_string(asset_id) + " in this chunk");
        }
        if (asset == nullptr || !asset->data || asset->data->empty()) {
            throw Error("No orthomosaic");
        }
        apply_stored_transform(*chunk, options);
        raster::export_orthomosaic_asset(*asset->data, asset->data->crs, options);
    }
    progress.update("write", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ExportRaster: " << raster_type << " -> " << path;
    }
}

void ImportRasterTask::declare_params(Params& params) const {
    params.declare({"path", ParamType::String, std::string{},
                    "Source GeoTIFF or COG path. Required."});
    params.declare({"format", ParamType::String, std::string{},
                    "Source format: tif or cog. Empty infers it from the path extension."});
    ParamSpec kind{"raster_type", ParamType::String, std::string{},
                   "Which asset to create: elevation or orthomosaic. Empty auto-detects "
                   "from the file (float = elevation, 8-bit = orthomosaic)."};
    kind.choices = {"", "elevation", "orthomosaic"};
    params.declare(kind);
    params.declare({"label", ParamType::String, std::string{},
                    "Label of the new asset. Empty derives it from the file."});
}

std::vector<Stage> ImportRasterTask::stages() const {
    return {Stage{"read", 0}};
}

void ImportRasterTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("read", 0.0);
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ImportRaster needs an active chunk");
    }
    raster::RasterImportOptions options;
    options.path = params.get_string("path");
    options.format = params.get_string("format");
    const std::string kind = params.get_string("raster_type");
    if (!kind.empty()) {
        if (kind != "elevation" && kind != "orthomosaic") {
            throw ValueError("ImportRaster: raster_type must be elevation or orthomosaic");
        }
        options.kind = kind == "elevation" ? raster::RasterKind::Elevation
                                           : raster::RasterKind::Orthomosaic;
        options.kind_explicit = true;
    }
    options.label = params.get_string("label");
    const std::int32_t id = raster::import_raster(*chunk, options);
    progress.update("read", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ImportRaster: " << options.path << " -> asset " << id;
    }
}

}  // namespace alphashape
