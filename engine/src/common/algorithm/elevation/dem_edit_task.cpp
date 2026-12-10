#include "common/algorithm/elevation/dem_edit_task.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/elevation/dem_builder.hpp"
#include "common/algorithm/elevation/dem_edit.hpp"
#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/assets.hpp"
#include "common/core/document.hpp"

namespace alphashape {
namespace {

using elevation::Ring;

double parse_number(const std::string& text, const std::string& context) {
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (text.empty() || end != text.c_str() + text.size() || !std::isfinite(value)) {
        throw ValueError("DEM edit: \"" + text + "\" is not a number (" + context + ")");
    }
    return value;
}

std::string trimmed(const std::string& text) {
    const std::size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const std::size_t last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

std::vector<std::string> split(const std::string& text, char separator) {
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (true) {
        const std::size_t at = text.find(separator, start);
        parts.push_back(text.substr(start, at == std::string::npos ? std::string::npos : at - start));
        if (at == std::string::npos) {
            break;
        }
        start = at + 1;
    }
    return parts;
}

/// The asset id a task parameter selects: negative = the active elevation.
std::int32_t resolve_asset_id(const Chunk& chunk, std::int64_t requested, const char* task) {
    if (requested > std::numeric_limits<std::int32_t>::max()) {
        throw ValueError(std::string(task) + ": asset_id " + std::to_string(requested) +
                         " is out of range");
    }
    const std::int32_t wanted =
        requested < 0 ? chunk.active_elevation_id() : static_cast<std::int32_t>(requested);
    const ElevationAsset* asset = find_asset(chunk.elevations(), wanted);
    if (asset == nullptr && requested >= 0) {
        throw ValueError(std::string(task) + ": no elevation asset with id " +
                         std::to_string(requested) + " in this chunk");
    }
    if (asset == nullptr || !asset->data || asset->data->empty()) {
        throw Error("No elevation model");
    }
    return wanted;
}

Chunk& require_chunk(Document& document, const char* task) {
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error(std::string(task) + " needs an active chunk");
    }
    return *chunk;
}

/// Polygons of the `polygon` text plus those of the shape layer, in the plane
/// frame of `dem`.
std::vector<Ring> gather_rings(const Chunk& chunk, const Elevation& dem, const Params& params) {
    std::vector<Ring> rings = parse_polygons(params.get_string("polygon"));
    const std::string layer = params.get_string("shape_layer");
    if (!layer.empty()) {
        const elevation::SurfaceFrame frame = elevation::for_options(chunk, dem.crs);
        std::size_t found = 0;
        for (const Shape& shape : chunk.shapes().features) {
            const bool ring = shape.type == ShapeType::Polygon ||
                              (shape.type == ShapeType::Polyline && shape.closed);
            if (shape.layer != layer || !ring || shape.vertices.size() < 3) {
                continue;
            }
            Ring plane_ring;
            plane_ring.reserve(shape.vertices.size());
            for (const Eigen::Vector3d& v : shape.vertices) {
                const Eigen::Vector3d p = frame.to_plane(v);
                plane_ring.emplace_back(p.x(), p.y());
            }
            rings.push_back(std::move(plane_ring));
            ++found;
        }
        if (found == 0) {
            throw ValueError("DEM edit: shape layer \"" + layer + "\" holds no polygon");
        }
    }
    return rings;
}

void declare_selection(Params& params) {
    params.declare({"asset_id", ParamType::Int, std::int64_t{-1},
                    "Elevation asset to edit. -1 (default) selects the active elevation."});
}

void declare_polygon_params(Params& params) {
    params.declare({"polygon", ParamType::String, std::string{},
                    "Polygons in the DEM's plane coordinates: \"x,y;x,y;x,y\" for one polygon, "
                    "several separated by \"|\". Empty (default) = none."});
    params.declare({"shape_layer", ParamType::String, std::string{},
                    "Shape layer whose polygons (chunk coordinates) are used in addition to "
                    "`polygon`. Empty (default) = none."});
}

void log_nothing(const char* task) {
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << task << ": no polygon given, nothing to do";
    }
}

}  // namespace

std::vector<Ring> parse_polygons(const std::string& text) {
    std::vector<Ring> rings;
    if (trimmed(text).empty()) {
        return rings;
    }
    for (const std::string& polygon : split(text, '|')) {
        std::string body = polygon;
        std::replace(body.begin(), body.end(), '\n', ';');
        Ring ring;
        for (const std::string& vertex : split(body, ';')) {
            const std::string item = trimmed(vertex);
            if (item.empty()) {
                continue;
            }
            const std::vector<std::string> coords = split(item, ',');
            if (coords.size() != 2) {
                throw ValueError("DEM edit: polygon vertex \"" + item + "\" must be \"x,y\"");
            }
            ring.emplace_back(parse_number(trimmed(coords[0]), "x of \"" + item + "\""),
                              parse_number(trimmed(coords[1]), "y of \"" + item + "\""));
        }
        if (ring.size() < 3) {
            throw ValueError("DEM edit: a polygon needs at least three vertices");
        }
        rings.push_back(std::move(ring));
    }
    return rings;
}

// --- DemFill ----------------------------------------------------------------

void DemFillTask::declare_params(Params& params) const {
    declare_selection(params);
    declare_polygon_params(params);
    ParamSpec fill{"fill", ParamType::String, std::string("constant"),
                   "How the patch gets its heights: \"constant\" (`value`), \"plane\" (a plane "
                   "fitted to the ring of valid cells around the patch, or the explicit "
                   "plane_a/plane_b/plane_c when fit_plane is false) or \"interpolate\" "
                   "(natural-neighbour interpolation from the cells around the patch)."};
    fill.choices = {"constant", "plane", "interpolate"};
    params.declare(fill);
    params.declare({"value", ParamType::Float, 0.0, "constant: the height written."});
    params.declare({"fit_plane", ParamType::Bool, true,
                    "plane: fit the plane to the boundary ring (default). False uses plane_a, "
                    "plane_b and plane_c."});
    params.declare({"plane_a", ParamType::Float, 0.0,
                    "plane (fit_plane false): z = a*x + b*y + c in the DEM's plane coordinates."});
    params.declare({"plane_b", ParamType::Float, 0.0, "plane (fit_plane false): the y slope."});
    params.declare({"plane_c", ParamType::Float, 0.0, "plane (fit_plane false): the offset."});
}

std::vector<Stage> DemFillTask::stages() const {
    return {Stage{"fill", 0}};
}

void DemFillTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("fill", 0.0);
    Chunk& chunk = require_chunk(document, "DemFill");
    const elevation::PatchFill fill = elevation::parse_patch_fill(params.get_string("fill"));
    const std::int32_t asset_id = resolve_asset_id(chunk, params.get_int("asset_id"), "DemFill");
    const Elevation& dem = *find_asset(chunk.elevations(), asset_id)->data;
    const std::vector<Ring> rings = gather_rings(chunk, dem, params);
    if (rings.empty()) {
        log_nothing("DemFill");
        progress.update("fill", 1.0);
        return;
    }
    std::vector<elevation::Patch> patches;
    for (const Ring& ring : rings) {
        elevation::Patch patch;
        patch.polygon = ring;
        patch.fill = fill;
        patch.value = params.get_float("value");
        patch.fit_plane = params.get_bool("fit_plane");
        patch.plane_a = params.get_float("plane_a");
        patch.plane_b = params.get_float("plane_b");
        patch.plane_c = params.get_float("plane_c");
        patches.push_back(std::move(patch));
    }
    elevation::make_dem_fill_command(chunk.id(), asset_id, std::move(patches))->apply(document);
    progress.update("fill", 1.0);
}

// --- DemErase ---------------------------------------------------------------

void DemEraseTask::declare_params(Params& params) const {
    declare_selection(params);
    declare_polygon_params(params);
}

std::vector<Stage> DemEraseTask::stages() const {
    return {Stage{"erase", 0}};
}

void DemEraseTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("erase", 0.0);
    Chunk& chunk = require_chunk(document, "DemErase");
    const std::int32_t asset_id = resolve_asset_id(chunk, params.get_int("asset_id"), "DemErase");
    const Elevation& dem = *find_asset(chunk.elevations(), asset_id)->data;
    std::vector<Ring> rings = gather_rings(chunk, dem, params);
    if (rings.empty()) {
        log_nothing("DemErase");
        progress.update("erase", 1.0);
        return;
    }
    elevation::make_dem_erase_command(chunk.id(), asset_id, std::move(rings))->apply(document);
    progress.update("erase", 1.0);
}

// --- DemClipToPolygon -------------------------------------------------------

void DemClipToPolygonTask::declare_params(Params& params) const {
    declare_selection(params);
    declare_polygon_params(params);
}

std::vector<Stage> DemClipToPolygonTask::stages() const {
    return {Stage{"clip", 0}};
}

void DemClipToPolygonTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("clip", 0.0);
    Chunk& chunk = require_chunk(document, "DemClipToPolygon");
    const std::int32_t asset_id =
        resolve_asset_id(chunk, params.get_int("asset_id"), "DemClipToPolygon");
    const Elevation& dem = *find_asset(chunk.elevations(), asset_id)->data;
    std::vector<Ring> rings = gather_rings(chunk, dem, params);
    if (rings.empty()) {
        log_nothing("DemClipToPolygon");
        progress.update("clip", 1.0);
        return;
    }
    elevation::make_dem_clip_command(chunk.id(), asset_id, std::move(rings))->apply(document);
    progress.update("clip", 1.0);
}

// --- DemUpdate --------------------------------------------------------------

void DemUpdateTask::declare_params(Params& params) const {
    declare_selection(params);
    ParamSpec source{"source_data", ParamType::String, std::string{},
                     "Source to re-rasterise: \"depth_maps\", \"point_cloud\" or \"model\". "
                     "Empty (default) uses the source the DEM was built from."};
    source.choices = {"", "depth_maps", "point_cloud", "model"};
    params.declare(source);
    ParamSpec interpolation{"interpolation", ParamType::String, std::string("disabled"),
                            "Hole filling of the re-built surface: \"disabled\" (default; only "
                            "measured cells replace existing ones), \"enabled\" or "
                            "\"extrapolated\"."};
    interpolation.choices = {"disabled", "enabled", "extrapolated"};
    params.declare(interpolation);
    ParamSpec smoothing{"smoothing", ParamType::String, std::string("tgv"),
                        "Surface smoothing of the re-built surface: \"tgv\" or \"none\"."};
    smoothing.choices = {"tgv", "none"};
    params.declare(smoothing);
    params.declare({"overwrite_patches", ParamType::Bool, false,
                    "Let the update replace cells edited by fill, erase or clip (their edited "
                    "flag is cleared). Default false keeps every edited cell as it is."});
}

std::vector<Stage> DemUpdateTask::stages() const {
    return {Stage{"rebuild", 0}, Stage{"update", 0}};
}

void DemUpdateTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("rebuild", 0.0);
    Chunk& chunk = require_chunk(document, "DemUpdate");
    const std::int32_t asset_id = resolve_asset_id(chunk, params.get_int("asset_id"), "DemUpdate");
    const Elevation& dem = *find_asset(chunk.elevations(), asset_id)->data;
    const RasterGrid grid = dem.raster.grid;

    elevation::DemOptions options;
    options.source = params.get_string("source_data");
    if (options.source.empty()) {
        options.source = dem.source.empty() ? "depth_maps" : dem.source;
    }
    options.interpolation = params.get_string("interpolation");
    const std::string smoothing = params.get_string("smoothing");
    if (smoothing != "tgv" && smoothing != "none") {
        throw ValueError("DemUpdate: smoothing must be \"tgv\" or \"none\" (got \"" + smoothing +
                         "\")");
    }
    options.tgv = smoothing == "tgv";
    options.resolution = grid.pixel_size_x;
    options.crs = dem.crs;
    // Rebuild over the DEM's own extent only.
    elevation::PlaneRect extent;
    extent.min = Eigen::Vector2d(grid.origin_x, grid.origin_y - grid.height * grid.pixel_size_y);
    extent.max = Eigen::Vector2d(grid.origin_x + grid.width * grid.pixel_size_x, grid.origin_y);
    options.region = extent;

    const Elevation fresh = elevation::build_dem(
        chunk, options, [&](double fraction) { progress.update("rebuild", fraction); });
    progress.update("rebuild", 1.0);

    progress.update("update", 0.0);
    elevation::make_dem_update_command(chunk.id(), asset_id, fresh,
                                       params.get_bool("overwrite_patches"))
        ->apply(document);
    progress.update("update", 1.0);
}

// --- DemMerge ---------------------------------------------------------------

void DemMergeTask::declare_params(Params& params) const {
    params.declare({"asset_id", ParamType::Int, std::int64_t{-1},
                    "The elevation asset to merge in (the \"new\" one). -1 (default) = none: "
                    "the task does nothing."});
    params.declare({"base_asset_id", ParamType::Int, std::int64_t{-1},
                    "The elevation asset merged into. -1 (default) selects the active "
                    "elevation."});
    ParamSpec method{"method", ParamType::String, std::string("highest"),
                     "How overlapping cells combine: \"highest\", \"lowest\", \"average\" or "
                     "\"prefer_new\" (the asset_id DEM wins). A cell with data in one DEM only "
                     "keeps that value."};
    method.choices = {"highest", "lowest", "average", "prefer_new"};
    params.declare(method);
    params.declare({"label", ParamType::String, std::string{},
                    "Label for the merged elevation asset. Empty selects \"Elevation <n>\"."});
}

std::vector<Stage> DemMergeTask::stages() const {
    return {Stage{"merge", 0}};
}

void DemMergeTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("merge", 0.0);
    Chunk& chunk = require_chunk(document, "DemMerge");
    const elevation::MergeMethod method = elevation::parse_merge_method(params.get_string("method"));
    if (params.get_int("asset_id") < 0) {
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "DemMerge: no asset_id given, nothing to merge";
        }
        progress.update("merge", 1.0);
        return;
    }
    const std::int32_t other_id = resolve_asset_id(chunk, params.get_int("asset_id"), "DemMerge");
    const std::int32_t base_id =
        resolve_asset_id(chunk, params.get_int("base_asset_id"), "DemMerge");
    Elevation merged = elevation::merge_dems(*find_asset(chunk.elevations(), base_id)->data,
                                             *find_asset(chunk.elevations(), other_id)->data,
                                             method);
    make_add_asset_command(chunk.id(), std::move(merged), params.get_string("label"))
        ->apply(document);
    progress.update("merge", 1.0);
}

}  // namespace alphashape
