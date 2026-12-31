// ExportModel / ExportPointCloud: write the chunk's derived geometry to disk.
//
// The file-output adapters on top of model/mesh/ply.hpp (PLY) and
// model/mesh/obj.hpp (OBJ). Both tasks share one parameter set and one resolve
// step; they differ only in which container they read and in the message they
// raise when it is empty.
//
// OBJ is a mesh-only format, so ExportModel additionally supports it: when the
// model carries a texture page and `save_texture` is set, the page is written
// next to the OBJ as a companion PNG and referenced from the material library.
//
// Read-only w.r.t. the chunk. `save_colors` / `save_confidence` are honoured on
// a COPY of the geometry: clearing the chunk's own attribute vectors here would
// make an export silently destructive to the reconstruction in memory.

#include "common/algorithm/mesh/export_tasks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/texture/page_layout.hpp"
#include "common/core/assets.hpp"
#include "common/core/document.hpp"
#include "image/io/image_io.hpp"
#include "model/cloud/point_cloud_store.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/obj.hpp"
#include "model/mesh/ply.hpp"
#include "model/mesh/point_cloud.hpp"

#if defined(ALPHASHAPE_USE_PROJ)
#include "common/algorithm/elevation/height_label.hpp"
#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/algorithm/io/las_crs.hpp"
#include "common/algorithm/io/las_writer.hpp"
#include "model/crs/coordinate_system.hpp"
#endif

namespace alphashape {
namespace {

using texturing::udim_name;
namespace fs = std::filesystem;

/// The resolved, validated parameters of one export invocation.
struct ExportOptions {
    std::string path;
    std::string format;
    bool save_colors = true;
    bool save_confidence = true;
    bool world_coordinates = false;
    /// ExportModel only: write the model's texture page as a companion PNG next
    /// to the OBJ and reference it from the .mtl. Ignored by ExportPointCloud
    /// and by the PLY writer.
    bool save_texture = true;
    /// Asset to export, or -1 for the active one.
    std::int64_t asset_id = -1;
    /// ExportPointCloud + LAS/LAZ only: "" (pick from the cloud), "1.2", "1.3" or "1.4".
    std::string las_version;
    /// Write LAZ even when the format is "las".
    bool compression = false;
    bool save_classes = true;
    /// CRS text for the LAS records; empty = the chunk's CRS with world_coordinates.
    std::string crs_text;
    /// ExportPointCloud + LAS/LAZ only: opt-in conversion of the heights to a vertical datum.
    std::string vertical_crs;
    std::string geoid_grid;
};

/// Resolve `asset_id` against one of the chunk's asset vectors: -1 means the
/// active asset (nullptr when there is none, so the caller raises its own
/// "No model" / "No point cloud" error), anything else must name an existing
/// slot. Throws ValueError naming the id when an explicit id does not resolve.
template <class Slot, class Find>
const Slot* resolve_asset(const Find& find_slot, std::int32_t active_id,
                          std::int64_t asset_id, const char* task, const char* kind) {
    if (asset_id > std::numeric_limits<std::int32_t>::max()) {
        throw ValueError(std::string(task) + ": asset_id " + std::to_string(asset_id) +
                         " is out of range");
    }
    const std::int32_t wanted =
        asset_id < 0 ? active_id : static_cast<std::int32_t>(asset_id);
    const Slot* slot = find_slot(wanted);
    if (slot == nullptr && asset_id >= 0) {
        throw ValueError(std::string(task) + ": no " + kind + " asset with id " +
                         std::to_string(asset_id) + " in this chunk");
    }
    return slot;
}

/// Resolve and validate the shared export parameter set. Throws ValueError when
/// `path` is empty or `format` names a writer that does not exist. Only the mesh
/// writer can emit OBJ, so `allow_obj` gates that value per task.
ExportOptions resolve_export_options(const Params& params, bool allow_obj, bool allow_las) {
    ExportOptions options;

    options.path = params.get_string("path");
    if (options.path.empty()) {
        throw ValueError("path is required");
    }

    options.format = params.get_string("format");
    const bool known = options.format == "ply" || (allow_obj && options.format == "obj") ||
                       (allow_las && (options.format == "las" || options.format == "laz"));
    if (!known) {
        throw ValueError("Unsupported format '" + options.format + "'; valid formats: " +
                         (allow_obj ? "ply, obj" : (allow_las ? "ply, las, laz" : "ply")));
    }

    options.save_colors = params.get_bool("save_colors");
    options.save_confidence = params.get_bool("save_confidence");
    options.world_coordinates = params.get_bool("world_coordinates");
    options.save_texture = params.get_bool("save_texture");
    options.asset_id = params.get_int("asset_id");
    if (allow_las) {
        options.las_version = params.get_string("las_version");
        options.compression = params.get_bool("compression");
        options.save_classes = params.get_bool("save_classes");
        options.crs_text = params.get_string("crs");
        options.vertical_crs = params.get_string("vertical_crs");
        options.geoid_grid = params.get_string("geoid_grid");
        if (!options.las_version.empty() && options.las_version != "1.2" &&
            options.las_version != "1.3" && options.las_version != "1.4") {
            throw ValueError("las_version must be \"1.2\", \"1.3\" or \"1.4\", got '" +
                             options.las_version + "'");
        }
    }
    return options;
}

/// The chunk's transform when world coordinates were requested, else nullptr —
/// what the PLY writers take to lift chunk-local geometry into world space.
const Eigen::Matrix4d* export_transform(const Chunk& chunk, const ExportOptions& options) {
    return options.world_coordinates ? &chunk.transform() : nullptr;
}

/// Declare the parameter set both export tasks share.
void declare_export_params(Params& params) {
    // The output file path. Required: an empty value is rejected at apply time.
    params.declare({"path", ParamType::String, std::string{},
                    "Destination file path for the exported geometry."});
    params.declare({"format", ParamType::String, std::string("ply"),
                    "Output file format: 'ply', (ExportModel only) 'obj', or (ExportPointCloud only) 'las' / 'laz'."});
    params.declare({"save_colors", ParamType::Bool, true,
                    "Write per-vertex / per-point RGB colours when present."});
    params.declare({"save_confidence", ParamType::Bool, true,
                    "Write the per-vertex / per-point confidence when present."});
    params.declare({"world_coordinates", ParamType::Bool, false,
                    "Apply the chunk transform so positions are in world coordinates."});
    params.declare({"save_texture", ParamType::Bool, true,
                    "ExportModel + OBJ: write the model's texture page as a companion "
                    "PNG and reference it from the .mtl."});
    params.declare({"asset_id", ParamType::Int, std::int64_t{-1},
                    "Id of the asset to export. -1 selects the active one."});
}

/// Drop the attribute vectors the caller asked not to export, on the COPY being
/// written (never on the chunk).
void strip_attributes(Mesh& mesh, const ExportOptions& options) {
    if (!options.save_colors) {
        mesh.colours.clear();
    }
    if (!options.save_confidence) {
        mesh.confidence.clear();
    }
}

/// The companion PNG path for an OBJ at `obj_path`: same directory and stem with
/// a ".png" extension, matching the `<stem>.mtl` write_obj will write beside it.
std::string texture_path_for(const std::string& obj_path) {
    const fs::path obj(obj_path);
    return (obj.parent_path() / (obj.stem().string() + ".png")).string();
}

/// Export the mesh as OBJ. When the model carries a texture page and
/// `save_texture` is set, the page is written as a companion PNG and the OBJ is
/// handed that PNG's file NAME: write_obj writes the .mtl next to the .obj, so a
/// bare name resolves relative to the material library and the .obj/.mtl/.png
/// trio can be moved together. Without a page, or with save_texture cleared, the
/// OBJ is written with no material library and no texture coordinates.
void write_model_obj(const std::string& obj_path, const Mesh& mesh, const ModelAsset& asset,
                     const Chunk& chunk, const ExportOptions& options) {
    // A disk-backed page is composed here (an OBJ export writes whole PNGs).
    std::vector<Image> composed_pages;
    if (asset.has_store_pages()) {
        composed_pages = asset.texture_pages();
    }
    const std::vector<Image>& pages = asset.has_store_pages() ? composed_pages : asset.textures;
    const bool has_page = !pages.empty() && !pages[0].empty();
    if (options.save_texture && pages.size() > 1 && mesh.uv_page.size() == mesh.faces.size()) {
        // Several pages: one PNG per page named with its UDIM tile, one material per page.
        std::vector<std::string> names;
        for (std::size_t p = 0; p < pages.size(); ++p) {
            const fs::path obj(obj_path);
            const std::string png = udim_name((obj.parent_path() / obj.stem()).string(),
                                              static_cast<int>(p), "png");
            if (pages[p].empty()) {
                throw Error("ExportModel: texture page " + std::to_string(p) + " is empty");
            }
            write_png(png, pages[p]);
            names.push_back(fs::path(png).filename().string());
        }
        write_obj_pages(obj_path, mesh, names, export_transform(chunk, options));
        return;
    }
    std::string texture_name;
    if (options.save_texture && has_page) {
        const std::string png_path = texture_path_for(obj_path);
        write_png(png_path, pages[0]);
        texture_name = fs::path(png_path).filename().string();
    }
    write_obj(obj_path, mesh, texture_name, export_transform(chunk, options));
}

void strip_attributes(PointCloud& cloud, const ExportOptions& options) {
    if (!options.save_colors) {
        cloud.colours.clear();
    }
    if (!options.save_confidence) {
        cloud.confidence.clear();
    }
}

#if defined(ALPHASHAPE_USE_PROJ)
/// Where a LAS export puts the chunk's points and what it declares about them. The numbers
/// and the declared CRS always describe the same frame:
///   * local export (world_coordinates off): points untouched, the `crs` override (if any)
///     labels them as given;
///   * world export of a chunk with a transform and a CRS (a georeferenced chunk, whose
///     transform carries chunk space to Earth-centred metres): points are converted through
///     the chunk's placement into the requested CRS (`crs`, else the chunk's CRS) and that
///     CRS is declared;
///   * world export with a transform but no chunk CRS, or a CRS but no transform: the
///     transform is applied as is and the override (or chunk CRS) labels the result.
class LasPlacement {
public:
    LasPlacement(const Chunk& chunk, const ExportOptions& options)
        : label_(parse_crs_text(options.crs_text, "ExportPointCloud")) {
        place(chunk, options);
        // The vertical reference of the written heights: ellipsoidal unless the
        // export asked for a conversion (the chunk CRS's own vertical datum, if
        // any, applies to reference data and does not change these heights).
        const elevation::HeightConversionRequest request{options.vertical_crs, options.geoid_grid};
        if (request.requested()) {
            heights_.emplace(label_, elevation::HeightConverter::create(request, "ExportPointCloud"),
                             "ExportPointCloud");
            const crs::VerticalCrs datum = heights_->converter().vertical();
            height_label_ = elevation::label_heights(label_, &datum);
        } else {
            height_label_ = elevation::label_heights(label_);
        }
    }

    const crs::HeightLabel& height_label() const { return height_label_; }

private:
    void place(const Chunk& chunk, const ExportOptions& options) {
        if (!options.world_coordinates) {
            return;
        }
        transform_ = chunk.transform();
        const bool has_transform = transform_ != Eigen::Matrix4d::Identity();
        const crs::CoordinateSystem chunk_crs = static_cast<crs::CoordinateSystem>(chunk.world_crs());
        const bool has_crs = chunk_crs.is_set() && !chunk_crs.is_local();
        if (has_transform && has_crs) {
            // The chunk transform lands in geocentric metres whatever the chunk CRS says; the
            // requested CRS decides what the exported numbers are.
            const crs::CoordinateSystem target = label_.is_set() ? label_ : chunk_crs;
            frame_ = elevation::SurfaceFrame::for_chunk(chunk, target);
            label_ = target;
            use_frame_ = true;
        } else {
            apply_transform_ = true;
            if (!label_.is_set() && has_crs) {
                label_ = chunk_crs;
            }
        }
    }

public:
    const crs::CoordinateSystem& label() const { return label_; }

    Eigen::Vector3d operator()(const Eigen::Vector3d& p) const {
        const Eigen::Vector3d placed = place_point(p);
        return heights_ ? (*heights_)(placed) : placed;
    }

private:
    Eigen::Vector3d place_point(const Eigen::Vector3d& p) const {
        if (use_frame_) {
            return frame_.to_plane(p);
        }
        if (apply_transform_) {
            return transform_.topLeftCorner<3, 3>() * p + transform_.topRightCorner<3, 1>();
        }
        return p;
    }

    crs::CoordinateSystem label_;
    crs::HeightLabel height_label_;
    std::optional<elevation::PointHeightConverter> heights_;
    elevation::SurfaceFrame frame_;
    Eigen::Matrix4d transform_ = Eigen::Matrix4d::Identity();
    bool use_frame_ = false;
    bool apply_transform_ = false;
};
#endif

/// LAS / LAZ output of a copy of the chunk's cloud. With world_coordinates the points
/// are lifted through the chunk transform first, like the PLY writer does.
void write_cloud_las(const std::string& path, PointCloud& cloud, const Chunk& chunk,
                     const ExportOptions& options) {
#if defined(ALPHASHAPE_USE_PROJ)
    const LasPlacement placement(chunk, options);
    for (Eigen::Vector3d& p : cloud.points) {
        p = placement(p);
    }
    LasWriteOptions las;
    las.version_minor = options.las_version.empty()
                            ? 0
                            : (options.las_version == "1.2" ? 2
                                                            : (options.las_version == "1.3" ? 3 : 4));
    las.compress = options.format == "laz" || options.compression;
    las.save_classes = options.save_classes;
    las.save_colours = options.save_colors;
    las.crs = placement.label();
    las.heights = placement.height_label();
    if (!las.heights.text.empty() && Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ExportPointCloud: " << las.heights.text;
    }
    write_las(path, cloud, las);
#else
    (void)path;
    (void)cloud;
    (void)chunk;
    (void)options;
    throw Error("LAS/LAZ export needs a build with PROJ (ALPHASHAPE_USE_PROJ=ON)");
#endif
}


/// LAS / LAZ output of a store-backed cloud, streamed in chunks. A first pass
/// collects the bounding box (the scale and offset resolve from it), a second
/// pass writes the points; the options resolve against a two-point stand-in that
/// carries the same bounds and attribute presence as the cloud, so the file's
/// version, point format, scale and offset equal what the in-memory export picks.
void write_store_cloud_las(const std::string& path, const PointCloud& cloud, const Chunk& chunk,
                           const ExportOptions& options) {
#if defined(ALPHASHAPE_USE_PROJ)
    const PointCloudStore& store = *cloud.store;
    const LasPlacement placement(chunk, options);
    const auto lift = [&](const Eigen::Vector3d& p) { return placement(p); };
    Eigen::Vector3d lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
    Eigen::Vector3d hi = Eigen::Vector3d::Constant(-std::numeric_limits<double>::infinity());
    store.foreach_chunk(1U << 16U, [&](const PointCloud& part, std::uint64_t) {
        for (const Eigen::Vector3d& raw : part.points) {
            const Eigen::Vector3d p = lift(raw);
            for (int a = 0; a < 3; ++a) {
                if (!std::isfinite(p[a])) {
                    throw ValueError("LAS: the cloud has a non-finite coordinate");
                }
                lo[a] = std::min(lo[a], p[a]);
                hi[a] = std::max(hi[a], p[a]);
            }
        }
    });
    PointCloud stand_in;
    stand_in.points = {lo, hi};
    if (options.save_colors && cloud.has_colours()) {
        stand_in.colours.assign(6U, 0U);
    }
    if (cloud.has_classes()) {
        stand_in.classes.assign(2U, 0U);
    }
    LasWriteOptions las;
    las.version_minor = options.las_version.empty()
                            ? 0
                            : (options.las_version == "1.2" ? 2
                                                            : (options.las_version == "1.3" ? 3 : 4));
    las.compress = options.format == "laz" || options.compression;
    las.save_classes = options.save_classes;
    las.save_colours = options.save_colors;
    las.crs = placement.label();
    las.heights = placement.height_label();
    if (!las.heights.text.empty() && Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ExportPointCloud: " << las.heights.text;
    }
    const LasWriteOptions resolved = resolve_las_options(stand_in, las);
    LasWriter writer(path, resolved);
    store.foreach_chunk(1U << 18U, [&](const PointCloud& source, std::uint64_t) {
        PointCloud part = source;
        if (!options.save_colors) {
            part.colours.clear();
        }
        for (Eigen::Vector3d& p : part.points) {
            p = lift(p);
        }
        writer.write_block(part, 0, part.points.size());
    });
    writer.finish();
#else
    (void)path;
    (void)cloud;
    (void)chunk;
    (void)options;
    throw Error("LAS/LAZ export needs a build with PROJ (ALPHASHAPE_USE_PROJ=ON)");
#endif
}

/// Export a store-backed cloud without materialising it.
void export_store_cloud(const PointCloud& cloud, const Chunk& chunk, const ExportOptions& options) {
    if (options.format == "las" || options.format == "laz") {
        write_store_cloud_las(options.path, cloud, chunk, options);
        return;
    }
    PlyCloudStreamWriter writer(options.path, cloud.size(), cloud.has_normals(),
                                options.save_colors && cloud.has_colours(),
                                options.save_confidence && cloud.has_confidence(),
                                export_transform(chunk, options));
    cloud.store->foreach_chunk(1U << 16U, [&writer](const PointCloud& part, std::uint64_t) {
        writer.append(part);
    });
    writer.finish();
}

}  // namespace

// ---------------------------------------------------------------------------
// ExportModel
// ---------------------------------------------------------------------------

void ExportModelTask::declare_params(Params& params) const { declare_export_params(params); }

std::vector<Stage> ExportModelTask::stages() const {
    return {Stage{"validate", 0}, Stage{"write", 0}};
}

void ExportModelTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("validate", 0.0);
    const ExportOptions options = resolve_export_options(params, /*allow_obj=*/true, /*allow_las=*/false);

    const Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ExportModel needs an active chunk");
    }
    const ModelAsset* asset =
        resolve_asset<ModelAsset>([&](std::int32_t id) { return chunk->model_slot(id); },
                                  chunk->active_model_id(), options.asset_id, "ExportModel",
                                  "model");
    if (asset == nullptr || !asset->data) {
        throw Error("No model");
    }
    if (asset->data->empty()) {
        throw Error("No model");
    }

    // Copy BEFORE stripping: the chunk's mesh keeps its colours/confidence.
    Mesh mesh = *asset->data;
    strip_attributes(mesh, options);
    progress.update("validate", 1.0);

    progress.update("write", 0.0);
    if (options.format == "obj") {
        write_model_obj(options.path, mesh, *asset, *chunk, options);
    } else {
        write_ply(options.path, mesh, export_transform(*chunk, options));
    }
    progress.update("write", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ExportModel: " << mesh.faces.size() << " faces, "
                            << mesh.vertices.size() << " vertices (asset " << asset->id
                            << ") -> " << options.path << " (" << options.format << ", "
                            << (options.world_coordinates ? "world)" : "local)");
    }
}

// ---------------------------------------------------------------------------
// ExportPointCloud
// ---------------------------------------------------------------------------

void ExportPointCloudTask::declare_params(Params& params) const {
    declare_export_params(params);
    // LAS / LAZ only; ignored by the PLY writer.
    params.declare({"las_version", ParamType::String, std::string{},
                    "LAS version: \"1.2\", \"1.3\" or \"1.4\". Empty picks 1.4 for a cloud with "
                    "classes and no colours (so Car and Manmade survive), else 1.2."});
    params.declare({"compression", ParamType::Bool, false,
                    "Write LAZ even when format is 'las' (format 'laz' always compresses)."});
    params.declare({"save_classes", ParamType::Bool, true,
                    "Write the per-point classes into the LAS classification field."});
    params.declare({"crs", ParamType::String, std::string{},
                    "Coordinate system of the LAS file (EPSG code, WKT or name). With "
                    "world_coordinates on a georeferenced chunk the points are converted into it "
                    "(empty = the chunk's CRS); otherwise it only labels the written numbers."});
    params.declare({"vertical_crs", ParamType::String, std::string{},
                    "LAS/LAZ, opt-in: write ORTHOMETRIC heights instead of ellipsoidal ones. An "
                    "EPSG vertical CRS (\"EPSG:5773\", \"EGM96\", \"EGM2008\", ...) whose geoid grid "
                    "PROJ finds (PROJ_DATA / proj-data). Each height h becomes h - N. A missing "
                    "grid is an error, never N = 0. Empty (default) keeps ellipsoidal heights."});
    params.declare({"geoid_grid", ParamType::String, std::string{},
                    "LAS/LAZ, opt-in alternative to vertical_crs: path of a geoid grid "
                    "(single-band float32 GeoTIFF of undulations in metres)."});
}

std::vector<Stage> ExportPointCloudTask::stages() const {
    return {Stage{"validate", 0}, Stage{"write", 0}};
}

void ExportPointCloudTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("validate", 0.0);
    const ExportOptions options = resolve_export_options(params, /*allow_obj=*/false, /*allow_las=*/true);

    const Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ExportPointCloud needs an active chunk");
    }
    const PointCloudAsset* asset =
        resolve_asset<PointCloudAsset>(
            [&](std::int32_t id) { return chunk->point_cloud_slot(id); },
            chunk->active_point_cloud_id(), options.asset_id, "ExportPointCloud",
            "point cloud");
    if (asset == nullptr || !asset->data || asset->data->empty()) {
        throw Error("No point cloud");
    }

    if (asset->data->store_backed()) {
        progress.update("validate", 1.0);
        progress.update("write", 0.0);
        export_store_cloud(*asset->data, *chunk, options);
        progress.update("write", 1.0);
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "ExportPointCloud: " << asset->data->size()
                                << " points streamed from the store (asset " << asset->id
                                << ") -> " << options.path
                                << (options.world_coordinates ? " (world)" : "");
        }
        return;
    }

    PointCloud cloud = *asset->data;
    strip_attributes(cloud, options);
    progress.update("validate", 1.0);

    progress.update("write", 0.0);
    if (options.format == "las" || options.format == "laz") {
        write_cloud_las(options.path, cloud, *chunk, options);
    } else {
        write_ply(options.path, cloud, export_transform(*chunk, options));
    }
    progress.update("write", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ExportPointCloud: " << cloud.points.size() << " points (asset "
                            << asset->id << ") -> " << options.path
                            << (options.world_coordinates ? " (world)" : "");
    }
}

}  // namespace alphashape
