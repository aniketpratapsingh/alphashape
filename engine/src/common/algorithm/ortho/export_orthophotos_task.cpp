#include "common/algorithm/ortho/export_orthophotos_task.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <set>
#include <system_error>
#include <string>
#include <unordered_map>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/elevation/dem_builder.hpp"
#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/algorithm/ortho/build_orthomosaic_task.hpp"
#include "common/algorithm/ortho/orthorectify.hpp"
#include "common/algorithm/ortho/render_model.hpp"
#include "common/core/assets.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/camera_image.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "model/camera/film_geometry.hpp"
#include "model/raster/geotiff.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

/// The occlusion tolerance in cells of the surface, as BuildOrthomosaic uses.
constexpr double kOcclusionToleranceCells = 0.25;
/// Long side of the per-camera mesh depth buffer.
constexpr int kMeshDepthMaxSide = 1536;

/// A file-name-safe form of a camera label: anything outside [A-Za-z0-9._-]
/// becomes an underscore.
std::string safe_name(const std::string& label) {
    std::string out;
    out.reserve(label.size());
    for (const char ch : label) {
        const unsigned char c = static_cast<unsigned char>(ch);
        out.push_back((std::isalnum(c) != 0 || ch == '.' || ch == '-' || ch == '_') ? ch : '_');
    }
    return out;
}

/// The grid with its cell size replaced by `cell`, over the same extent.
RasterGrid regrid(const RasterGrid& grid, double cell) {
    RasterGrid out = grid;
    const double extent_x = static_cast<double>(grid.width) * grid.pixel_size_x;
    const double extent_y = static_cast<double>(grid.height) * grid.pixel_size_y;
    out.pixel_size_x = cell;
    out.pixel_size_y = cell;
    out.width = std::max(1, static_cast<int>(std::ceil(extent_x / cell - 1e-9)));
    out.height = std::max(1, static_cast<int>(std::ceil(extent_y / cell - 1e-9)));
    return out;
}

double median_valid(const GeoRaster<float>& raster, float nodata) {
    std::vector<float> values;
    for (const float h : raster.data) {
        if (h != nodata && !std::isnan(h)) {
            values.push_back(h);
        }
    }
    if (values.empty()) {
        return 0.0;
    }
    const std::size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid),
                     values.end());
    return static_cast<double>(values[mid]);
}

}  // namespace

void ExportOrthophotosTask::declare_params(Params& params) const {
    params.declare({"path", ParamType::String, std::string{},
                    "Destination directory (created when missing). Required."});
    params.declare({"stem", ParamType::String, std::string("orthophoto"),
                    "File-name stem: each camera is written as <stem>_<camera label>.<ext>."});
    ParamSpec format{"image_format", ParamType::String, std::string("tif"),
                     "Output format: \"tif\" (GeoTIFF, RGBA) or \"png\" (RGBA, georeferenced "
                     "by its world file)."};
    format.choices = {"tif", "png"};
    params.declare(format);
    ParamSpec surface{"surface_data", ParamType::String, std::string("elevation"),
                      "Surface the rays meet: \"elevation\" (the chunk's DEM), \"model\" (a DSM "
                      "rasterised from the mesh) or \"point_cloud\" (a DSM from the dense "
                      "cloud)."};
    surface.choices = {"elevation", "model", "point_cloud"};
    params.declare(surface);
    ParamSpec visibility{"visibility", ParamType::String, std::string("surface"),
                         "\"surface\" hides a point behind the surface raster only; \"mesh\" "
                         "also hides it behind any triangle of the chunk's mesh (walls and "
                         "overhangs a height field lacks)."};
    visibility.choices = {"surface", "mesh"};
    params.declare(visibility);
    ParamSpec resolution{"resolution", ParamType::Float, 0.0,
                         "Cell size in plane units. 0 uses the active orthomosaic's cell, or "
                         "the surface's own cell when there is none."};
    resolution.minimum = 0.0;
    params.declare(resolution);
    params.declare({"world_file", ParamType::Bool, true,
                    "Also write an ESRI world file (.tfw / .pgw) next to each image."});
    params.declare({"alpha", ParamType::Bool, true,
                    "Write RGBA (alpha 0 = not seen by this camera). False writes RGB with "
                    "unseen cells black."});
}

std::vector<Stage> ExportOrthophotosTask::stages() const {
    return {Stage{"initialize", 0}, Stage{"rectify", 0}};
}

void ExportOrthophotosTask::apply(Document& document, Params& params,
                                  const Progress& progress) {
    progress.update("initialize", 0.0);
    const std::string directory = params.get_string("path");
    if (directory.empty()) {
        throw ValueError("ExportOrthophotos: path is required");
    }
    const std::string stem = params.get_string("stem");
    if (stem.empty()) {
        throw ValueError("ExportOrthophotos: stem must not be empty");
    }
    const std::string format = params.get_string("image_format");
    if (format != "tif" && format != "png") {
        throw ValueError("ExportOrthophotos: image_format must be \"tif\" or \"png\" (got \"" +
                         format + "\")");
    }
    const std::string surface_data = params.get_string("surface_data");
    if (surface_data != "elevation" && surface_data != "model" &&
        surface_data != "point_cloud") {
        throw ValueError("ExportOrthophotos: surface_data must be \"elevation\", \"model\" or "
                         "\"point_cloud\" (got \"" +
                         surface_data + "\")");
    }
    const std::string visibility = params.get_string("visibility");
    if (visibility != "surface" && visibility != "mesh") {
        throw ValueError("ExportOrthophotos: visibility must be \"surface\" or \"mesh\" (got \"" +
                         visibility + "\")");
    }
    const double resolution = params.get_float("resolution");
    if (!std::isfinite(resolution) || resolution < 0.0) {
        throw ValueError("ExportOrthophotos: resolution must be >= 0");
    }
    const bool world_file = params.get_bool("world_file");
    const bool alpha = params.get_bool("alpha");

    const Chunk* chunk_ptr = document.active_chunk();
    if (chunk_ptr == nullptr) {
        throw Error("ExportOrthophotos needs an active chunk");
    }
    const Chunk& chunk = *chunk_ptr;
    if (visibility == "mesh" && chunk.model().empty()) {
        throw ValueError("ExportOrthophotos: visibility=\"mesh\" needs a mesh; run BuildModel "
                         "first");
    }

    // -- the surface and the output grid ---------------------------------------
    const Elevation& dem = chunk.elevation();
    const OrthomosaicAsset* ortho_asset =
        find_asset(chunk.orthomosaics(), chunk.active_orthomosaic_id());
    const Orthomosaic* base_ortho =
        ortho_asset != nullptr && ortho_asset->data && !ortho_asset->data->empty()
            ? ortho_asset->data.get()
            : nullptr;
    if (surface_data == "elevation" && dem.empty()) {
        throw ValueError("ExportOrthophotos: the chunk has no elevation model; run BuildDem "
                         "first or use surface_data=\"model\" or \"point_cloud\"");
    }
    if (surface_data == "model" && chunk.model().empty()) {
        throw ValueError("ExportOrthophotos: surface_data=\"model\" needs a mesh; run "
                         "BuildModel first");
    }
    if (surface_data == "point_cloud" && chunk.point_cloud().points.empty()) {
        throw ValueError("ExportOrthophotos: surface_data=\"point_cloud\" needs a dense cloud; "
                         "run BuildPointCloud first");
    }

    // The plane the products live in: the orthomosaic's, else the DEM's.
    CRS plane_crs;
    if (base_ortho != nullptr) {
        plane_crs = base_ortho->crs;
    } else if (!dem.empty()) {
        plane_crs = dem.crs;
    }
    const elevation::SurfaceFrame frame = elevation::for_options(chunk, plane_crs);

    GeoRaster<float> surface;
    float surface_nodata = -32767.0F;
    if (surface_data == "elevation") {
        surface = dem.raster;
        surface_nodata = dem.nodata;
    } else {
        elevation::DemOptions dsm_options;
        dsm_options.source = surface_data;
        dsm_options.interpolation = "enabled";
        dsm_options.resolution = resolution > 0.0
                                     ? resolution
                                     : (base_ortho != nullptr ? base_ortho->raster.grid.pixel_size_x : 0.0);
        dsm_options.crs = plane_crs;
        dsm_options.tgv = false;
        Elevation dsm = elevation::build_dem(chunk, dsm_options, [&](double fraction) {
            progress.update("initialize", 0.5 * fraction);
        });
        surface = dsm.raster;
        surface_nodata = dsm.nodata;
    }
    if (surface.empty()) {
        throw ValueError("ExportOrthophotos: the surface is empty");
    }

    RasterGrid grid = base_ortho != nullptr ? base_ortho->raster.grid : surface.grid;
    if (resolution > 0.0 && std::abs(resolution - grid.pixel_size_x) > 1e-12) {
        grid = regrid(grid, resolution);
    }

    double lowest = std::numeric_limits<double>::infinity();
    double highest = -std::numeric_limits<double>::infinity();
    for (const float h : surface.data) {
        if (h == surface_nodata || std::isnan(h)) {
            continue;
        }
        lowest = std::min(lowest, static_cast<double>(h));
        highest = std::max(highest, static_cast<double>(h));
    }
    if (!std::isfinite(lowest) || !std::isfinite(highest)) {
        throw ValueError("ExportOrthophotos: the surface holds no valid height");
    }
    ortho::OrthoSurfaceRange surface_range;
    surface_range.lowest = lowest;
    surface_range.highest = highest;
    const ortho::OcclusionMaxPyramid pyramid =
        ortho::build_occlusion_max_pyramid(surface, surface_nodata);

    const Eigen::Vector2d metres_per_unit =
        frame.metres_per_plane_unit(grid.pixel_center(0, grid.height / 2).y());
    const double occlusion_tolerance =
        kOcclusionToleranceCells * surface.grid.pixel_size_x *
        std::max(metres_per_unit.x(), metres_per_unit.y());
    const auto to_local =
        make_plane_to_local(frame, grid, surface, surface_nodata, median_valid(surface, surface_nodata));

    // -- the cameras -------------------------------------------------------------
    std::unordered_map<std::int32_t, const Frame*> frame_of;
    for (const auto& photo : chunk.frames()) {
        if (photo->camera_id() >= 0) {
            frame_of.emplace(photo->camera_id(), photo.get());
        }
    }
    std::error_code ec;
    fs::create_directories(directory, ec);
    if (ec) {
        throw ValueError("ExportOrthophotos: cannot create \"" + directory + "\": " +
                         ec.message());
    }
    progress.update("initialize", 1.0);

    GeoTiffOptions tiff;
    tiff.epsg = base_ortho != nullptr ? base_ortho->epsg() : dem.epsg();
#if defined(ALPHASHAPE_USE_PROJ)
    if (plane_crs.is_set()) {
        tiff.crs.emplace(static_cast<crs::CoordinateSystem>(plane_crs));
    }
#endif
    tiff.tiled = true;
    tiff.deflate = true;

    std::set<std::string> used_names;
    std::size_t written = 0;
    std::size_t camera_number = 0;
    const std::size_t total = chunk.cameras().size();
    for (const Camera& camera_info : chunk.cameras()) {
        progress.update("rectify", total > 0 ? static_cast<double>(camera_number) /
                                                   static_cast<double>(total)
                                             : 1.0);
        ++camera_number;
        if (progress.is_cancelled()) {
            throw Error("ExportOrthophotos cancelled");
        }
        if (!camera_info.enabled) {
            continue;
        }
        const auto frame_it = frame_of.find(camera_info.id);
        if (frame_it == frame_of.end()) {
            continue;
        }
        if (camera_info.sensor_id < 0 ||
            camera_info.sensor_id >= static_cast<std::int32_t>(chunk.sensors().size())) {
            throw ValueError("ExportOrthophotos: camera " + std::to_string(camera_info.id) +
                             " has no sensor");
        }
        const Sensor& sensor = effective_sensor(chunk, camera_info);
        if (sensor.film.enabled && (!camera_info.film_transform.has_value() ||
                                    !film_geometry_complete(sensor.film))) {
            throw Error("ExportOrthophotos: camera " + std::to_string(camera_info.id) +
                        " is a film camera without complete film geometry; run "
                        "DetectFiducials and CalibrateFiducials first");
        }
        const std::string image_path =
            resolve_frame_path(document, frame_it->second->path()).string();
        Image image = read_image(image_path);
        if (image.empty()) {
            throw ValueError("ExportOrthophotos: camera " + std::to_string(camera_info.id) +
                             " has an unreadable image");
        }
        if (sensor.film.enabled) {
            image = resample_film_image(image, *camera_info.film_transform, sensor.film);
        }

        ortho::OrthoCamera camera;
        camera.calibration = sensor_pipeline_calibration(sensor);
        camera.R = camera_info.pose.block<3, 3>(0, 0);
        camera.t = camera_info.pose.block<3, 1>(0, 3);
        camera.image = &image;
        camera.plane_metres_per_unit = metres_per_unit;
        if (to_local) {
            camera.plane_to_local = to_local;
            camera.local_to_plane = [&frame](const Eigen::Vector3d& p) {
                return frame.to_plane(p);
            };
            camera.plane_centre = frame.to_plane(camera.centre());
        }
        if (visibility == "mesh") {
            camera.mesh_depth = std::make_shared<const ortho::MeshDepthMap>(
                ortho::render_mesh_depth(chunk.model(), camera, kMeshDepthMaxSide));
            camera.mesh_depth_tolerance = occlusion_tolerance;
        }

        const ortho::OrthoTile tile = ortho::orthorectify(
            surface, surface_nodata, grid, camera, static_cast<int>(camera_info.id),
            occlusion_tolerance, true, &surface_range, nullptr, nullptr, &pyramid);
        if (tile.empty()) {
            continue;
        }
        bool any_valid = false;
        for (const std::uint8_t v : tile.valid) {
            if (v != 0) {
                any_valid = true;
                break;
            }
        }
        if (!any_valid) {
            continue;  // the camera sees nothing of the surface
        }

        // The file name: <stem>_<label>, with the id appended when two cameras
        // share a label (or one has none).
        std::string name = safe_name(camera_info.label);
        if (name.empty()) {
            name = "camera" + std::to_string(camera_info.id);
        }
        if (!used_names.insert(name).second) {
            name += "_" + std::to_string(camera_info.id);
            used_names.insert(name);
        }
        const fs::path file = fs::path(directory) / (stem + "_" + name + "." + format);

        const int channels = alpha ? 4 : 3;
        GeoRaster<std::uint8_t> raster;
        raster.grid.width = tile.width;
        raster.grid.height = tile.height;
        raster.grid.pixel_size_x = grid.pixel_size_x;
        raster.grid.pixel_size_y = grid.pixel_size_y;
        raster.grid.origin_x = grid.origin_x + static_cast<double>(tile.x0) * grid.pixel_size_x;
        raster.grid.origin_y = grid.origin_y - static_cast<double>(tile.y0) * grid.pixel_size_y;
        raster.channels = channels;
        const std::size_t cells =
            static_cast<std::size_t>(tile.width) * static_cast<std::size_t>(tile.height);
        raster.data.assign(cells * static_cast<std::size_t>(channels), 0);
        for (std::size_t i = 0; i < cells; ++i) {
            std::uint8_t* out = &raster.data[i * static_cast<std::size_t>(channels)];
            out[0] = tile.rgb[i * 3 + 0];
            out[1] = tile.rgb[i * 3 + 1];
            out[2] = tile.rgb[i * 3 + 2];
            if (alpha) {
                out[3] = tile.valid[i] != 0 ? std::uint8_t{255} : std::uint8_t{0};
            }
        }

        if (format == "tif") {
            write_geotiff(file.string(), raster, tiff);
        } else {
            Image png(tile.width, tile.height, channels);
            std::copy(raster.data.begin(), raster.data.end(), png.data());
            write_png(file.string(), png);
        }
        if (world_file) {
            const fs::path world =
                file.parent_path() / (file.stem().string() + (format == "tif" ? ".tfw" : ".pgw"));
            write_world_file(world.string(), raster.grid);
        }
        ++written;
    }
    progress.update("rectify", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ExportOrthophotos: wrote " << written << " orthophoto(s) to "
                            << directory << " (" << format << ", surface " << surface_data
                            << ", visibility " << visibility << ")";
    }
    if (written == 0) {
        throw Error("ExportOrthophotos: no camera sees the surface; nothing was written");
    }
}

}  // namespace alphashape
