#include "common/algorithm/ortho/build_seamlines_task.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/algorithm/ortho/seam_layer.hpp"
#include "common/algorithm/ortho/seam_shapes.hpp"
#include "common/core/assets.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"

namespace alphashape {
namespace {

constexpr int kBandRows = 128;  // rows rasterised at a time by the satisfaction check

/// True when every cell the constraints force already carries the forced camera
/// in `mosaic`. The check runs in row bands so it never holds a grid-sized mask.
bool constraints_hold(const Orthomosaic& mosaic,
                      const std::vector<ortho::SeamConstraint>& constraints) {
    const int width = mosaic.raster.grid.width;
    const int height = mosaic.raster.grid.height;
    std::vector<std::int32_t> forced;
    std::vector<std::uint8_t> pinned;
    std::vector<std::int32_t> row_labels(static_cast<std::size_t>(width));
    for (int row0 = 0; row0 < height; row0 += kBandRows) {
        const int rows = std::min(kBandRows, height - row0);
        const std::size_t cells = static_cast<std::size_t>(width) * static_cast<std::size_t>(rows);
        forced.assign(cells, -1);
        pinned.assign(cells, 0);
        ortho::rasterize_seam_constraints(constraints, width, rows, 0, row0, forced, pinned);
        for (int r = 0; r < rows; ++r) {
            mosaic.labels.read_row(row0 + r, 0, width, row_labels.data());
            for (int c = 0; c < width; ++c) {
                const std::size_t i =
                    static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
                    static_cast<std::size_t>(c);
                if (pinned[i] != 0 && row_labels[static_cast<std::size_t>(c)] != forced[i]) {
                    return false;
                }
            }
        }
    }
    return true;
}

/// The label field's chains, optionally on a 2^level coarser grid. The labels are
/// read from the run-length container cell by cell only on the coarse grid, so a
/// rough seamline over a huge mosaic never densifies it.
std::vector<ortho::SeamChain> chains_of(const Orthomosaic& mosaic, int level) {
    const int width = mosaic.raster.grid.width;
    const int height = mosaic.raster.grid.height;
    if (level <= 0) {
        return ortho::extract_seam_chains(width, height, mosaic.labels.to_dense(), 0.5, 0);
    }
    const int factor = 1 << level;
    const int coarse_width = (width + factor - 1) / factor;
    const int coarse_height = (height + factor - 1) / factor;
    std::vector<std::int32_t> coarse(static_cast<std::size_t>(coarse_width) *
                                     static_cast<std::size_t>(coarse_height));
    for (int cr = 0; cr < coarse_height; ++cr) {
        const int row = std::min(height - 1, cr * factor + factor / 2);
        for (int cc = 0; cc < coarse_width; ++cc) {
            const int col = std::min(width - 1, cc * factor + factor / 2);
            coarse[static_cast<std::size_t>(cr) * static_cast<std::size_t>(coarse_width) +
                   static_cast<std::size_t>(cc)] = mosaic.labels.at(col, row);
        }
    }
    std::vector<ortho::SeamChain> chains =
        ortho::extract_seam_chains(coarse_width, coarse_height, coarse, 0.5, 0);
    for (ortho::SeamChain& chain : chains) {
        for (ortho::SeamPoint& point : chain.points) {
            point.x = std::min(static_cast<double>(width), point.x * static_cast<double>(factor));
            point.y = std::min(static_cast<double>(height), point.y * static_cast<double>(factor));
        }
    }
    return chains;
}

}  // namespace

void BuildSeamlinesTask::declare_params(Params& params) const {
    ParamSpec surface_data{"surface_data", ParamType::String, std::string("elevation"),
                           "Surface a rebuilt orthomosaic is projected on: \"elevation\" or "
                           "\"model\". Only used when the task rebuilds the orthomosaic "
                           "(refinement, or a seam edit that needs one); an edit of an "
                           "existing orthomosaic keeps the surface it was built on."};
    surface_data.choices = {"elevation", "model"};
    params.declare(surface_data);

    ParamSpec resolution{"resolution", ParamType::Float, 0.0,
                         "Cell size of a rebuilt orthomosaic, in the output CRS's units. 0 "
                         "keeps the cell size of the active orthomosaic (or, with none, the "
                         "BuildOrthomosaic automatic value). Ignored when nothing is rebuilt."};
    resolution.minimum = 0.0;
    params.declare(resolution);

    ParamSpec refine{"refine_seamlines", ParamType::String, std::string("disabled"),
                     "\"disabled\" (default) exports the seams of the active orthomosaic and "
                     "applies hand-drawn constraints. \"content\" rebuilds the orthomosaic "
                     "with the colour-agreement seam objective at full resolution. "
                     "\"roof_edges\" does that and also pulls seams onto DEM discontinuities "
                     "(building walls and roof borders). A refinement appends a new "
                     "orthomosaic asset. \"true\" and \"false\" from older scripts mean "
                     "\"content\" and \"disabled\"."};
    refine.choices = {"disabled", "content", "roof_edges"};
    params.declare(refine);

    ParamSpec downscale{"seamlines_downscale_level", ParamType::Int, std::int64_t{0},
                        "Extract the polylines from a label grid 2^level times coarser than "
                        "the orthomosaic (a rough, much cheaper seamline over a huge mosaic). "
                        "0 = full resolution."};
    downscale.minimum = std::int64_t{0};
    downscale.maximum = std::int64_t{8};
    params.declare(downscale);

    ParamSpec roof{"roof_gradient_threshold", ParamType::Float, 0.5,
                   "Rise per horizontal metre above which a DEM cell counts as a roof edge "
                   "when refine_seamlines is \"roof_edges\". A 4 degree roof is 0.07; a wall "
                   "is far above 0.5."};
    roof.minimum = 0.0;
    params.declare(roof);

    params.declare({"asset_id", ParamType::Int, std::int64_t{-1},
                    "Id of the orthomosaic whose seams are exported and edited. -1 selects "
                    "the active one."});
    ParamSpec blending{"blending_mode", ParamType::String, std::string("mosaic"),
                       "Blending of a rebuilt orthomosaic; match the original run so the "
                       "re-blended blocks agree with the copied ones."};
    blending.choices = {"mosaic", "average", "disabled"};
    params.declare(blending);
    ParamSpec colour{"color_correction", ParamType::String, std::string("affine"),
                     "Colour compensation of a rebuilt orthomosaic; match the original run."};
    colour.choices = {"none", "gain", "affine"};
    params.declare(colour);
    params.declare({"fill_holes", ParamType::Bool, true,
                    "Hole filling of a rebuilt orthomosaic; match the original run."});
}

std::vector<Stage> BuildSeamlinesTask::stages() const {
    return {Stage{"validate", 0}, Stage{"rebuild", 0}, Stage{"extract", 0}, Stage{"write", 0}};
}

void BuildSeamlinesTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("validate", 0.0);
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("BuildSeamlines needs an active chunk");
    }

    std::string mode = params.get_string("refine_seamlines");
    if (mode == "true") {
        mode = "content";
    } else if (mode == "false" || mode.empty()) {
        mode = "disabled";
    }
    if (mode != "disabled" && mode != "content" && mode != "roof_edges") {
        throw ValueError("BuildSeamlines: refine_seamlines must be \"disabled\", \"content\" "
                         "or \"roof_edges\" (got \"" +
                         mode + "\")");
    }
    const std::string surface_data = params.get_string("surface_data");
    if (surface_data != "elevation" && surface_data != "model") {
        throw ValueError("BuildSeamlines: surface_data must be \"elevation\" or \"model\" "
                         "(got \"" +
                         surface_data + "\")");
    }
    const double resolution = params.get_float("resolution");
    if (!(resolution >= 0.0) || !std::isfinite(resolution)) {
        throw ValueError("BuildSeamlines: resolution must be a finite value >= 0");
    }
    const std::int64_t level = params.get_int("seamlines_downscale_level");
    if (level < 0 || level > 8) {
        throw ValueError("BuildSeamlines: seamlines_downscale_level must be 0..8");
    }
    const double roof_threshold = params.get_float("roof_gradient_threshold");
    if (!(roof_threshold >= 0.0) || !std::isfinite(roof_threshold)) {
        throw ValueError("BuildSeamlines: roof_gradient_threshold must be a finite value >= 0");
    }
    const std::int64_t asset_id = params.get_int("asset_id");
    if (asset_id > std::numeric_limits<std::int32_t>::max()) {
        throw ValueError("BuildSeamlines: asset_id " + std::to_string(asset_id) +
                         " is out of range");
    }
    const std::int32_t wanted =
        asset_id < 0 ? chunk->active_orthomosaic_id() : static_cast<std::int32_t>(asset_id);
    const OrthomosaicAsset* base_asset = find_asset(chunk->orthomosaics(), wanted);
    if (base_asset == nullptr && asset_id >= 0) {
        throw ValueError("BuildSeamlines: no orthomosaic asset with id " +
                         std::to_string(asset_id) + " in this chunk");
    }
    const bool have_base = base_asset != nullptr && base_asset->data && !base_asset->data->empty();
    const bool constrained = ortho::has_seam_constraints(*chunk, ortho::kSeamlinesLayer);
    if (!have_base && mode == "disabled") {
        throw ValueError("BuildSeamlines: the chunk has no orthomosaic; run BuildOrthomosaic "
                         "first (or set refine_seamlines to build one)");
    }
    progress.update("validate", 1.0);

    // -- decide whether the orthomosaic has to be rebuilt ----------------------
    bool rebuild = mode != "disabled";
    bool incremental = false;
    if (!rebuild && constrained) {
        const Orthomosaic& base = *base_asset->data;
        const elevation::SurfaceFrame frame = elevation::for_options(*chunk, base.crs);
        const std::vector<ortho::SeamConstraint> constraints = ortho::collect_seam_constraints(
            *chunk, frame, base.raster.grid, ortho::kSeamlinesLayer);
        if (!constraints_hold(base, constraints)) {
            rebuild = true;
            incremental = true;
        }
    }

    progress.update("rebuild", 0.0);
    if (rebuild) {
        Params build = make_params(builtin_registry().require("BuildOrthomosaic"));
        build.set("blending_mode", ParamValue{params.get_string("blending_mode")});
        build.set("color_correction", ParamValue{params.get_string("color_correction")});
        build.set("fill_holes", ParamValue{params.get_bool("fill_holes")});
        build.set("label", ParamValue{std::string("Seamlines")});
        if (constrained) {
            build.set("seamlines_layer", ParamValue{std::string(ortho::kSeamlinesLayer)});
        }
        if (have_base) {
            const Orthomosaic& base = *base_asset->data;
            build.set("resolution", ParamValue{resolution > 0.0 ? resolution
                                                               : base.raster.grid.pixel_size_x});
            if (base.epsg() != 0) {
                build.set("projection", ParamValue{static_cast<std::int64_t>(base.epsg())});
            }
        } else {
            build.set("resolution", ParamValue{resolution});
        }
        if (incremental) {
            build.set("surface_data", ParamValue{base_asset->data->surface.empty()
                                                     ? surface_data
                                                     : base_asset->data->surface});
            build.set("seamlines_base", ParamValue{static_cast<std::int64_t>(base_asset->id)});
        } else {
            build.set("surface_data", ParamValue{surface_data});
            build.set("refine_seamlines", ParamValue{true});
            build.set("seam_roof_edges", ParamValue{mode == "roof_edges"});
            build.set("roof_gradient_threshold", ParamValue{roof_threshold});
        }
        const Progress inner{[&progress](const std::string&, double fraction) {
                                 progress.update("rebuild", fraction);
                             },
                             progress.cancelled};
        run_task(builtin_registry(), document, "BuildOrthomosaic", build, inner);
    }
    progress.update("rebuild", 1.0);

    // -- the seams of the (possibly new) active orthomosaic ---------------------
    progress.update("extract", 0.0);
    const OrthomosaicAsset* source = rebuild
                                         ? find_asset(chunk->orthomosaics(),
                                                      chunk->active_orthomosaic_id())
                                         : base_asset;
    if (source == nullptr || !source->data || source->data->empty()) {
        throw Error("BuildSeamlines: no orthomosaic to read the seams from");
    }
    const Orthomosaic& ortho_data = *source->data;
    const std::size_t expected_cells =
        static_cast<std::size_t>(ortho_data.raster.grid.width) *
        static_cast<std::size_t>(ortho_data.raster.grid.height);
    if (ortho_data.labels.size() != expected_cells) {
        throw Error("BuildSeamlines: the orthomosaic has no seam label field");
    }
    const std::vector<ortho::SeamChain> chains = chains_of(ortho_data, static_cast<int>(level));
    progress.update("extract", 1.0);

    progress.update("write", 0.0);
    const elevation::SurfaceFrame frame = elevation::for_options(*chunk, ortho_data.crs);
    const std::size_t written = ortho::write_seam_chains(*chunk, frame, ortho_data.raster.grid,
                                                         chains, ortho::kSeamlinesLayer);
    progress.update("write", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "BuildSeamlines: " << written << " seam polyline(s) from orthomosaic "
                            << source->id << (rebuild ? (incremental ? " (re-blended around edits)"
                                                                     : " (refined)")
                                                      : "");
    }
}

}  // namespace alphashape
