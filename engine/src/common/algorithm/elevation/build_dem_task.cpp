#include "common/algorithm/elevation/build_dem_task.hpp"

#include <cmath>
#include <optional>
#include <string>
#include <utility>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/elevation/dem_builder.hpp"
#include "common/algorithm/elevation/dem_sources.hpp"
#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/core/assets.hpp"
#include "common/core/document.hpp"
#include "model/crs/height_reference.hpp"
#include "common/tasks/checkpoint.hpp"

namespace alphashape {
namespace {

using elevation::DemOptions;
using elevation::HoleFill;

/// The validated choice of `fill_method`.
HoleFill parse_fill_method(const std::string& value) {
    if (value == "natural_neighbour") {
        return HoleFill::NaturalNeighbour;
    }
    if (value == "idw") {
        return HoleFill::Idw;
    }
    if (value == "nearest") {
        return HoleFill::Nearest;
    }
    throw ValueError("BuildDem: fill_method must be one of \"natural_neighbour\", \"idw\", "
                     "\"nearest\" (got \"" +
                     value + "\")");
}

DemOptions resolve_options(const Params& params) {
    DemOptions options;
    options.source = params.get_string("source_data");
    options.interpolation = params.get_string("interpolation");
    if (options.source != "depth_maps" && options.source != "point_cloud" &&
        options.source != "model") {
        throw ValueError("BuildDem: source_data must be one of \"depth_maps\", \"point_cloud\", "
                         "\"model\" (got \"" +
                         options.source + "\")");
    }
    if (options.interpolation != "disabled" && options.interpolation != "enabled" &&
        options.interpolation != "extrapolated") {
        throw ValueError("BuildDem: interpolation must be one of \"disabled\", \"enabled\", "
                         "\"extrapolated\" (got \"" +
                         options.interpolation + "\")");
    }
    options.resolution = params.get_float("resolution");
    if (options.resolution < 0.0) {
        throw ValueError("BuildDem: resolution must be >= 0 (0 selects an automatic value)");
    }
    // `projection` (Int EPSG, retained) and `crs` (String "EPSG:n" or WKT, new)
    // are two spellings of the same request; when both are set they must agree.
    const int projection = static_cast<int>(params.get_int("projection"));
    if (projection < 0) {
        throw ValueError("BuildDem: projection must be an EPSG code >= 0");
    }
    const std::string crs_text = params.get_string("crs");
    if (!crs_text.empty()) {
        options.crs = elevation::parse_crs_param(crs_text);
        if (projection != 0 && options.crs.is_set() && options.crs.epsg != projection) {
            throw ValueError(
                "BuildDem: projection (" + std::to_string(projection) +
                ") and crs (\"" + crs_text + "\") name different coordinate systems; "
                "pass only one");
        }
    } else if (projection != 0) {
        options.crs = elevation::parse_crs_param("EPSG:" + std::to_string(projection));
    }
    options.fill = parse_fill_method(params.get_string("fill_method"));
    options.sibson_exact_max_sites = static_cast<int>(params.get_int("sibson_exact_max_sites"));
    options.max_fill_distance = params.get_float("max_fill_distance");
    if (!(options.max_fill_distance >= 0.0) || !std::isfinite(options.max_fill_distance)) {
        throw ValueError("BuildDem: max_fill_distance must be a finite value >= 0 (metres)");
    }
    options.fusion = params.get_string("fusion");
    if (options.fusion != "median" && options.fusion != "robust") {
        throw ValueError("BuildDem: fusion must be \"median\" or \"robust\" (got \"" +
                         options.fusion + "\")");
    }
    const std::string smoothing = params.get_string("smoothing");
    if (smoothing == "tgv") {
        options.tgv = true;
    } else if (smoothing == "none") {
        options.tgv = false;
    } else {
        throw ValueError("BuildDem: smoothing must be \"tgv\" or \"none\" (got \"" + smoothing +
                         "\")");
    }
    options.tgv_tiled = params.get_bool("tgv_tiled");
    const std::int64_t tgv_tile = params.get_int("tgv_tile");
    const std::int64_t tgv_overlap = params.get_int("tgv_overlap");
    if (options.tgv_tiled) {
        if (tgv_tile < 16 || tgv_tile > 65536) {
            throw ValueError("BuildDem: tgv_tile must be within [16, 65536] cells");
        }
        if (tgv_overlap < 0 || tgv_overlap > tgv_tile / 2) {
            throw ValueError("BuildDem: tgv_overlap must be within [0, tgv_tile / 2] cells");
        }
        options.tgv_tile = static_cast<int>(tgv_tile);
        options.tgv_overlap = static_cast<int>(tgv_overlap);
    }
    options.tgv_gpu = params.get_bool("tgv_gpu");
    options.refine_edges = params.get_bool("refine_edges");
    options.step_min_height = params.get_float("step_min_height");
    if (!(options.step_min_height > 0.0) || !std::isfinite(options.step_min_height)) {
        throw ValueError("BuildDem: step_min_height must be a finite value > 0 (metres)");
    }
    options.step_min_length = params.get_float("step_min_length");
    if (!(options.step_min_length > 0.0) || !std::isfinite(options.step_min_length)) {
        throw ValueError("BuildDem: step_min_length must be a finite value > 0 (metres)");
    }
    options.classes = elevation::parse_class_names(params.get_string_list("classes"));
    if (!options.classes.empty() && options.source != "point_cloud") {
        throw ValueError("BuildDem: classes needs source_data \"point_cloud\" (got \"" +
                         options.source + "\")");
    }
    options.region = elevation::parse_region(params.get_string("region"));
    options.clip_to_boundary = params.get_bool("clip_to_boundary");
    options.boundary_layer = params.get_string("boundary_layer");
    if (options.clip_to_boundary && options.boundary_layer.empty()) {
        throw ValueError("BuildDem: clip_to_boundary needs a non-empty boundary_layer");
    }
    options.out_of_core = params.get_string("out_of_core");
    if (options.out_of_core != "auto" && options.out_of_core != "off" &&
        options.out_of_core != "on") {
        throw ValueError("BuildDem: out_of_core must be one of \"auto\", \"off\", \"on\" (got \"" +
                         options.out_of_core + "\")");
    }
    const std::int64_t out_of_core_tile = params.get_int("out_of_core_tile");
    if (out_of_core_tile < 16 || out_of_core_tile > 4096 || out_of_core_tile % 16 != 0) {
        throw ValueError("BuildDem: out_of_core_tile must be a multiple of 16 within [16, 4096]");
    }
    options.out_of_core_tile = static_cast<int>(out_of_core_tile);
    options.resume = params.get_bool("resume");
    options.params_hash = params_fingerprint(params);
    return options;
}

}  // namespace

void BuildDemTask::declare_params(Params& params) const {
    // Names follow Metashape's public Python API (buildDem); the value
    // sets are ours.
    ParamSpec source_data{"source_data", ParamType::String, std::string("depth_maps"),
                          "Elevation source: \"depth_maps\", \"point_cloud\" or \"model\"."};
    source_data.choices = {"depth_maps", "point_cloud", "model"};
    params.declare(source_data);

    ParamSpec interpolation{"interpolation", ParamType::String, std::string("enabled"),
                            "How holes are filled: \"disabled\" (nodata), \"enabled\" (holes inside "
                            "the cameras' ground footprints) or \"extrapolated\" (every hole)."};
    interpolation.choices = {"disabled", "enabled", "extrapolated"};
    params.declare(interpolation);

    ParamSpec resolution{"resolution", ParamType::Float, 0.0,
                         "Cell size in projection units. 0 selects the automatic value from "
                         "the source's sample spacing: the median depth-map ground sample "
                         "distance in metres (converted to degrees for a geographic CRS), the "
                         "median mesh edge for the model source, or the point spacing for a "
                         "point cloud."};
    resolution.minimum = 0.0;
    params.declare(resolution);

    params.declare({"projection", ParamType::Int, std::int64_t{0},
                    "Output EPSG code. 0 selects UTM for a georeferenced chunk, or a "
                    "chunk-local frame when unreferenced. Kept for compatibility; `crs` "
                    "is the general form, and setting both to disagreeing values is an "
                    "error."});

    params.declare({"crs", ParamType::String, std::string{},
                    "Output coordinate system as \"EPSG:<code>\", a PROJ string or WKT. "
                    "Empty uses `projection`; when both are set they must agree."});

    ParamSpec fill_method{"fill_method", ParamType::String, std::string("natural_neighbour"),
                          "Hole-filling interpolation: \"natural_neighbour\", \"idw\" or "
                          "\"nearest\"."};
    fill_method.choices = {"natural_neighbour", "idw", "nearest"};
    params.declare(fill_method);

    ParamSpec exact_sites{"sibson_exact_max_sites", ParamType::Int, std::int64_t{0},
                          "natural_neighbour: holes bordered by at most this many data cells "
                          "use exact Sibson interpolation; larger ones the discrete "
                          "approximation. 0 (default) = discrete everywhere; 20000 is a "
                          "sensible value to enable it."};
    exact_sites.minimum = std::int64_t{0};
    exact_sites.maximum = std::int64_t{1000000};
    params.declare(exact_sites);

    ParamSpec max_fill_distance{"max_fill_distance", ParamType::Float, 0.0,
                                "Maximum distance in metres from an interpolated cell to the "
                                "nearest measured cell. Holes farther than this stay nodata. "
                                "0 (default) = unlimited. Applies to every fill_method and to "
                                "both the \"enabled\" and \"extrapolated\" interpolation modes. "
                                "Filled cells sag with distance, so 10 m is a sensible cap for "
                                "a measurement-grade DEM; the orthomosaic benefits from the "
                                "uncapped default."};
    max_fill_distance.minimum = 0.0;
    params.declare(max_fill_distance);

    ParamSpec fusion{"fusion", ParamType::String, std::string("median"),
                     "Per-cell height fusion: \"median\" (default, the plain median of the "
                     "cell's measured heights) or \"robust\" (a confidence-weighted Tukey "
                     "biweight M-estimate over the symmetrically trimmed observations, with "
                     "the cell's data weight reduced when the kept samples disagree)."};
    fusion.choices = {"median", "robust"};
    params.declare(fusion);

    params.declare({"refine_edges", ParamType::Bool, false,
                    "Rebuild sharp height steps across long, straight discontinuities such as "
                    "building and roof outlines after smoothing. Applies to the depth_maps and "
                    "point_cloud sources only; the model source is never refined. Off by "
                    "default until the quality benchmark decides."});
    ParamSpec step_min_height{"step_min_height", ParamType::Float, 1.5,
                              "refine_edges: smallest height step in metres that a "
                              "discontinuity must show to be refined."};
    step_min_height.minimum = 0.0;
    params.declare(step_min_height);
    ParamSpec step_min_length{"step_min_length", ParamType::Float, 3.0,
                              "refine_edges: shortest straight segment, in metres, that is "
                              "refined."};
    step_min_length.minimum = 0.0;
    params.declare(step_min_length);

    ParamSpec smoothing{"smoothing", ParamType::String, std::string("tgv"),
                        "Surface smoothing: \"tgv\" (TGV^2) or \"none\". The model source is "
                        "never smoothed."};
    smoothing.choices = {"tgv", "none"};
    params.declare(smoothing);
    params.declare({"tgv_tiled", ParamType::Bool, false,
                    "Solve the TGV smoothing in overlapping tiles (with a coarse warm start) "
                    "so memory stays bounded on very large DEMs. A grid that fits one tile "
                    "gives the same bytes as the untiled solve; a larger grid a close "
                    "approximation. Off by default."});
    params.declare({"tgv_tile", ParamType::Int, std::int64_t{512},
                    "tgv_tiled: tile core edge in cells (16 to 65536)."});
    params.declare({"tgv_overlap", ParamType::Int, std::int64_t{64},
                    "tgv_tiled: overlap in cells on each interior tile side (0 to tgv_tile/2); "
                    "the blend ramp spans twice this. The default (64) spreads the seam over "
                    "the whole 128-cell core, so the blend leaves no visible step."});

    params.declare({"tgv_gpu", ParamType::Bool, false,
                    "Run the TGV smoothing on the GPU when one is usable (float32, so the "
                    "heights differ from the CPU's by float rounding noise; falls back to the "
                    "CPU on any device failure or an oversize grid). Off by default."});
    params.declare({"classes", ParamType::StringList, std::vector<std::string>{},
                    "point_cloud source: build the surface from points of these classes only "
                    "(names such as \"Ground\", or class indices). Empty (default) uses every "
                    "point. A cloud without class data counts every point as \"Created\". An "
                    "unknown name is an error that lists the 18 valid ones."});
    params.declare({"region", ParamType::String, std::string{},
                    "Restrict the DEM to a rectangle \"cx,cy,sx,sy\" (centre and full size, in "
                    "projection units). The grid shrinks to the rectangle and cells outside it "
                    "are nodata. Empty (default) = no restriction."});
    params.declare({"clip_to_boundary", ParamType::Bool, false,
                    "Mask cells whose centre lies outside the polygons of `boundary_layer` "
                    "(even-odd rule); the grid shrinks to the polygons' bounding box."});
    params.declare({"boundary_layer", ParamType::String, std::string("boundary"),
                    "Shape layer holding the boundary polygons used by clip_to_boundary."});

    ParamSpec out_of_core{"out_of_core", ParamType::String, std::string("auto"),
                          "Build the DEM out of core when it would not fit the memory budget: "
                          "aggregation, smoothing and hole filling run tile by tile from a "
                          "scratch store instead of whole-grid buffers. \"auto\" (default) "
                          "selects it only when the estimated working set exceeds 25% of the "
                          "budget; \"off\" forces the in-memory path (byte-identical to before); "
                          "\"on\" forces the store-backed path (a close approximation, not "
                          "byte-identical)."};
    out_of_core.choices = {"auto", "off", "on"};
    params.declare(out_of_core);
    params.declare({"out_of_core_tile", ParamType::Int, std::int64_t{512},
                    "out_of_core: tile edge in cells (a multiple of 16 in [16, 4096])."});

    params.declare({"resume", ParamType::Bool, false,
                    "Make an interrupted out-of-core build resumable. The tile stores live in a "
                    "scratch folder named after the project, the task and these settings, with "
                    "a progress file recording the aggregated tiles and the hole-filled tiles; "
                    "a cancelled or killed run leaves the folder, and a later run with resume "
                    "on continues from the finished tiles. Cancel is taken between tiles of "
                    "those two passes; the wide-hole fill and the smoothing run to the end "
                    "once begun (a kill inside them restarts the build). The in-memory path "
                    "does not resume. A successful run leaves no progress file. Off by "
                    "default."});

    params.declare({"label", ParamType::String, std::string{},
                    "Label for the new elevation asset. Empty selects \"Elevation <n>\", "
                    "with the smallest unused n. Each run creates a new asset."});
}

std::vector<Stage> BuildDemTask::stages() const {
    return {Stage{"initialize", 0}, Stage{"build_dem", 0}, Stage{"finalize", 0}};
}

void BuildDemTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("initialize", 0.0);
    const DemOptions options = resolve_options(params);
    const std::string label = params.get_string("label");

    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("BuildDem needs an active chunk");
    }
    progress.update("initialize", 1.0);

    progress.update("build_dem", 0.0);
    DemOptions resolved = options;
    resolved.project_path = document.path();
    if (resolved.resume) {
        // Only a resumable build polls for a cancel, so a default run behaves as before.
        resolved.cancelled = [&progress]() { return progress.is_cancelled(); };
    }
    Elevation elevation = elevation::build_dem(
        *chunk, resolved, [&](double fraction) { progress.update("build_dem", fraction); });
    progress.update("build_dem", 1.0);

    progress.update("finalize", 0.0);
    const std::size_t samples = static_cast<std::size_t>(elevation.raster.grid.width) *
                                static_cast<std::size_t>(elevation.raster.grid.height);
    const int width = elevation.raster.grid.width;
    const int height = elevation.raster.grid.height;
    const int epsg = elevation.epsg();
    // Each run APPENDS a new elevation asset and makes it active; the previous
    // elevation (if any) is kept, so a second BuildDem never overwrites a DEM a
    // earlier run produced.
    ElevationAsset& asset = chunk->add_elevation(label);
    *asset.data = std::move(elevation);
    progress.update("finalize", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "BuildDem: " << width << "x" << height << " cells (" << samples
                            << ") from " << options.source << ", interpolation "
                            << options.interpolation << ", epsg " << epsg << " -> asset "
                            << asset.id << " '" << asset.label << "'";
        const bool referenced = epsg != 0 || !asset.data->crs.wkt.empty();
        log(LogLevel::Info) << "BuildDem: " << crs::chunk_heights_text(referenced, std::nullopt)
                            << (referenced ? "; ExportDem vertical_crs= converts them to "
                                             "orthometric heights"
                                           : "");
    }
}

}  // namespace alphashape
