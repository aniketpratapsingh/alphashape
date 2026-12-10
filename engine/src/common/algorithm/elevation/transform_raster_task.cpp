#include "common/algorithm/elevation/transform_raster_task.hpp"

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
#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/algorithm/elevation/transform_raster.hpp"
#include "common/algorithm/raster/raster_transform.hpp"
#include "common/core/assets.hpp"
#include "common/core/document.hpp"
#include "model/raster/geotiff.hpp"

namespace alphashape {
namespace {

double parse_number(const std::string& text, const char* what) {
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0' || !std::isfinite(value)) {
        throw ValueError(std::string("TransformRaster: ") + what + " has a bad number '" +
                         text + "'");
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
            throw ValueError("TransformRaster: transform_band_map entries must be integers in "
                             "1..8");
        }
        bands.push_back(static_cast<int>(value));
    }
    return bands;
}

/// "min_x,min_y,max_x,max_y" -> the window; empty text = no window.
std::optional<std::array<double, 4>> parse_region(const std::string& text) {
    if (text.find_first_not_of(" \t") == std::string::npos) {
        return std::nullopt;
    }
    const std::vector<std::string> parts = split(text, ',');
    if (parts.size() != 4) {
        throw ValueError("TransformRaster: region must be 'min_x,min_y,max_x,max_y'");
    }
    std::array<double, 4> region{};
    for (std::size_t i = 0; i < 4; ++i) {
        region[i] = parse_number(parts[i], "region");
    }
    return region;
}

/// "x,y;x,y;x,y" -> one ring. Rings are separated by '|'.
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
                throw ValueError("TransformRaster: boundary vertices are 'x,y'");
            }
            ring.emplace_back(parse_number(xy[0], "boundary"), parse_number(xy[1], "boundary"));
        }
        rings.push_back(std::move(ring));
    }
    return rings;
}

/// Polygon shapes of `layer`, their (x, y) read as OUTPUT-CRS coordinates. A
/// shape that declares an EPSG attribute must match the output CRS.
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
                throw ValueError("TransformRaster: shape '" + shape.label + "' is in EPSG:" +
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

Resampling parse_method(const std::string& name) {
    if (name == "nearest") {
        return Resampling::Nearest;
    }
    if (name == "bilinear") {
        return Resampling::Bilinear;
    }
    if (name == "cubic") {
        return Resampling::Cubic;
    }
    throw ValueError("TransformRaster: method must be nearest, bilinear or cubic, not '" +
                     name + "'");
}

GeoTiffOptions file_options(const CRS& recorded) {
    GeoTiffOptions options;
    options.epsg = recorded.epsg;
#if defined(ALPHASHAPE_USE_PROJ)
    if (recorded.is_set()) {
        options.crs.emplace(static_cast<crs::CoordinateSystem>(recorded));
    }
#endif
    return options;
}

}  // namespace

void TransformRasterTask::declare_params(Params& params) const {
    ParamSpec type{"raster_type", ParamType::String, std::string{"elevation"},
                   "Which product to transform: elevation or orthomosaic."};
    type.choices = {"elevation", "orthomosaic"};
    params.declare(type);
    params.declare({"asset_id", ParamType::Int, std::int64_t{-1},
                    "Id of the asset to transform. -1 selects the active one."});
    params.declare({"projection", ParamType::String, std::string{},
                    "Target CRS: \"EPSG:<code>\", a bare code, a PROJ string or WKT. Empty "
                    "keeps the raster's own CRS (a resample and/or cut only)."});
    ParamSpec rx{"resolution_x", ParamType::Float, 0.0,
                 "Output cell width in target CRS units. 0 = automatic (the source cell). "
                 "If only one of the two is set it is used for both axes."};
    rx.minimum = 0.0;
    params.declare(rx);
    ParamSpec ry{"resolution_y", ParamType::Float, 0.0, "Output cell height; see resolution_x."};
    ry.minimum = 0.0;
    params.declare(ry);
    params.declare({"region", ParamType::String, std::string{},
                    "Output window \"min_x,min_y,max_x,max_y\" in the target CRS, aligned to "
                    "the output cell lattice. Empty = the whole raster."});
    ParamSpec method{"method", ParamType::String, std::string{"bilinear"},
                     "Resampling kernel: nearest, bilinear or cubic."};
    method.choices = {"nearest", "bilinear", "cubic"};
    params.declare(method);
    params.declare({"nodata", ParamType::Float, -32767.0,
                    "Sentinel written for cells with no value (elevation)."});
    params.declare({"clip_to_boundary", ParamType::Bool, false,
                    "Mask every cell whose centre is outside the cut polygon(s): `boundary` "
                    "when given, else the polygon shapes of `boundary_layer`."});
    params.declare({"boundary", ParamType::String, std::string{},
                    "Cut polygon in the target CRS as \"x,y;x,y;x,y\" (rings separated by "
                    "'|')."});
    params.declare({"boundary_layer", ParamType::String, std::string{"Default"},
                    "Shape layer whose polygons cut the raster when clip_to_boundary is set "
                    "and `boundary` is empty. Polygon X/Y are read in the target CRS."});
    params.declare({"label", ParamType::String, std::string{},
                    "Label of the new asset. Empty derives it from the source."});
    params.declare({"path", ParamType::String, std::string{},
                    "Also write the result to this GeoTIFF path. Empty writes none."});
    ParamSpec transform{"transform", ParamType::String, std::string{},
                        "Raster transform applied to the result before it is stored: none, "
                        "index, pseudocolour or falsecolour. Empty uses the chunk's stored "
                        "transform, or none when the chunk has none. An index/pseudocolour "
                        "transform turns an elevation result into an 8-bit image written to "
                        "`path`; the stored asset keeps the float grid."};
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
}

std::vector<Stage> TransformRasterTask::stages() const {
    return {Stage{"validate", 0}, Stage{"transform", 0}, Stage{"finalize", 0}};
}

void TransformRasterTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("validate", 0.0);
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("TransformRaster needs an active chunk");
    }
    const std::string raster_type = params.get_string("raster_type");
    if (raster_type != "elevation" && raster_type != "orthomosaic") {
        throw ValueError("TransformRaster: raster_type must be elevation or orthomosaic");
    }
    const bool is_elevation = raster_type == "elevation";
    const std::int64_t asset_id = params.get_int("asset_id");
    if (asset_id > std::numeric_limits<std::int32_t>::max()) {
        throw ValueError("TransformRaster: asset_id " + std::to_string(asset_id) +
                         " is out of range");
    }

    elevation::TransformRequest request;
    const std::string projection = params.get_string("projection");
    if (!projection.empty()) {
        request.target = elevation::parse_crs_param(projection);
    }
    request.resolution_x = params.get_float("resolution_x");
    request.resolution_y = params.get_float("resolution_y");
    request.region = parse_region(params.get_string("region"));
    request.method = parse_method(params.get_string("method"));
    request.nodata_out = static_cast<float>(params.get_float("nodata"));
    const bool clip = params.get_bool("clip_to_boundary");
    const std::string boundary_text = params.get_string("boundary");
    const std::string path = params.get_string("path");
    const std::string label_param = params.get_string("label");
    // The transform: the task's own fields, or the chunk's stored default when
    // the caller left `transform` empty. With nothing stored it is `none`, so
    // the written file is the historical float GeoTIFF.
    RasterTransformOptions transform;
    const std::string transform_type = params.get_string("transform");
    if (!transform_type.empty()) {
        transform.type = parse_raster_transform(transform_type);
        transform.expression = params.get_string("transform_expression");
        transform.index_name = params.get_string("transform_index");
        transform.band_map = parse_band_map(params.get_string("transform_band_map"));
        transform.min_value = params.get_float("transform_min");
        transform.max_value = params.get_float("transform_max");
        transform.palette = params.get_string("transform_palette");
        transform.reverse_palette = params.get_bool("transform_reverse_palette");
        transform.nir_band = static_cast<int>(params.get_int("transform_nir_band"));
        transform.red_band = static_cast<int>(params.get_int("transform_red_band"));
        transform.green_band = static_cast<int>(params.get_int("transform_green_band"));
    } else {
        const std::string* stored = chunk->meta().find(kMetaRasterTransform);
        if (stored != nullptr && !stored->empty()) {
            transform = parse_raster_transform_text(*stored);
        }
    }
    progress.update("validate", 1.0);

    progress.update("transform", 0.0);
    // The output CRS decides how a shape layer is read, so resolve it per source.
    const auto resolve_boundary = [&](const CRS& source_crs) {
        if (!clip) {
            return;
        }
        std::vector<elevation::CutRing> rings = parse_boundary(boundary_text);
        if (rings.empty()) {
            const CRS out = elevation::transform_output_crs(source_crs, request);
            rings = shape_rings(*chunk, params.get_string("boundary_layer"), out.epsg);
        }
        if (rings.empty()) {
            throw ValueError("TransformRaster: clip_to_boundary is set but there is no "
                             "boundary polygon (pass `boundary` or add a polygon shape)");
        }
        request.boundary = std::move(rings);
    };

    CRS result_crs;
    std::string source_label;
    GeoRaster<float> dem;
    GeoRaster<std::uint8_t> ortho;
    const ElevationAsset* source_dem = nullptr;
    const OrthomosaicAsset* source_ortho = nullptr;
    if (is_elevation) {
        const std::int32_t wanted =
            asset_id < 0 ? chunk->active_elevation_id() : static_cast<std::int32_t>(asset_id);
        source_dem = find_asset(chunk->elevations(), wanted);
        if (source_dem == nullptr && asset_id >= 0) {
            throw ValueError("TransformRaster: no elevation asset with id " +
                             std::to_string(asset_id) + " in this chunk");
        }
        if (source_dem == nullptr || !source_dem->data || source_dem->data->empty()) {
            throw Error("No elevation model");
        }
        const Elevation& src = *source_dem->data;
        request.nodata_in = src.nodata;
        resolve_boundary(src.crs);
        dem = elevation::transform_raster(src.raster, src.crs, request);
        result_crs = elevation::transform_output_crs(src.crs, request);
        source_label = source_dem->label;
    } else {
        const std::int32_t wanted =
            asset_id < 0 ? chunk->active_orthomosaic_id() : static_cast<std::int32_t>(asset_id);
        source_ortho = find_asset(chunk->orthomosaics(), wanted);
        if (source_ortho == nullptr && asset_id >= 0) {
            throw ValueError("TransformRaster: no orthomosaic asset with id " +
                             std::to_string(asset_id) + " in this chunk");
        }
        if (source_ortho == nullptr || !source_ortho->data || source_ortho->data->empty()) {
            throw Error("No orthomosaic");
        }
        const Orthomosaic& src = *source_ortho->data;
        resolve_boundary(src.crs);
        ortho = elevation::transform_raster(src.raster, src.crs, request);
        result_crs = elevation::transform_output_crs(src.crs, request);
        source_label = source_ortho->label;
    }
    progress.update("transform", 1.0);

    progress.update("finalize", 0.0);
    const std::string label =
        label_param.empty() ? (source_label.empty() ? std::string("Transformed")
                                                    : source_label + " (transformed)")
                            : label_param;
    if (!path.empty()) {
        GeoTiffOptions options = file_options(result_crs);
        if (is_elevation) {
            options.nodata = static_cast<double>(request.nodata_out);
            // An index/pseudocolour transform writes an 8-bit image instead of
            // the float grid. `none` (or nothing stored) keeps the float file.
            if (transform.type != RasterTransformType::None) {
                if (transform.type == RasterTransformType::FalseColour) {
                    throw ValueError("TransformRaster: falsecolour needs a multiband source; "
                                     "an elevation raster is single-band");
                }
                BandImage source;
                source.bands = 1;
                source.bits = 32;
                source.planes.push_back(dem);
                const GeoRaster<std::uint8_t> rgba = transform_to_rgba(source, transform);
                write_geotiff(path, rgba, options);
            } else {
                write_geotiff(path, dem, options);
            }
        } else {
            write_geotiff(path, ortho, options);
        }
    }
    std::int32_t new_id = -1;
    int width = 0;
    int height = 0;
    if (is_elevation) {
        Elevation result;
        result.source = source_dem->data->source;
        result.interpolation = source_dem->data->interpolation;
        result.nodata = request.nodata_out;
        result.crs = result_crs;
        width = dem.grid.width;
        height = dem.grid.height;
        result.raster = std::move(dem);
        ElevationAsset& asset = chunk->add_elevation(label);
        *asset.data = std::move(result);
        new_id = asset.id;
    } else {
        Orthomosaic result;
        result.surface = source_ortho->data->surface;
        result.crs = result_crs;
        width = ortho.grid.width;
        height = ortho.grid.height;
        result.raster = std::move(ortho);
        OrthomosaicAsset& asset = chunk->add_orthomosaic(label);
        *asset.data = std::move(result);
        new_id = asset.id;
    }
    progress.update("finalize", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "TransformRaster: " << raster_type << " -> " << width << "x"
                            << height << " cells, epsg " << result_crs.epsg << " -> asset "
                            << new_id << " '" << label << "'";
    }
}

}  // namespace alphashape
