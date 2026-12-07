#include "common/algorithm/io/import_point_cloud_task.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/algorithm/io/las_crs.hpp"
#include "common/algorithm/io/las_reader.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"

namespace alphashape {
namespace {

bool is_identity(const Transform& t) { return t == Transform::Identity(); }

/// How the imported file coordinates reached the chunk's internal frame.
enum class Placement { AsIs, InverseTransform, ThroughCrs };

/// Convert `points` (file coordinates in `source`, which may be unset) into the chunk's
/// internal frame, in double precision, and say how it was done.
///   * georeferenced chunk (CRS + transform): file CRS -> chunk frame through the chunk's
///     geocentric placement; an unknown file CRS is taken to be the chunk CRS (warning);
///   * transform but no CRS: file coordinates are chunk world coordinates, so only the
///     inverse chunk transform applies;
///   * no transform: stored as-is.
Placement place_points(const Chunk& chunk, const crs::CoordinateSystem& source,
                       std::vector<Eigen::Vector3d>& points) {
    const crs::CoordinateSystem chunk_crs = chunk.coordinate_system();
    const bool has_transform = !is_identity(chunk.transform());
    const bool has_crs = chunk_crs.is_set() && !chunk_crs.is_local();
    if (!has_transform) {
        return Placement::AsIs;
    }
    if (!has_crs) {
        const Eigen::Matrix4d inverse = chunk.transform().inverse();
        for (Eigen::Vector3d& p : points) {
            const Eigen::Vector4d h(p.x(), p.y(), p.z(), 1.0);
            p = (inverse * h).head<3>();
        }
        return Placement::InverseTransform;
    }
    crs::CoordinateSystem from = source;
    if (!from.is_set() || from.is_local()) {
        from = chunk_crs;
        log(LogLevel::Warn) << "ImportPointCloud: the file has no coordinate system; assuming "
                               "it is in the chunk CRS ("
                            << chunk_crs.name() << ")";
    }
    const elevation::SurfaceFrame frame = elevation::SurfaceFrame::for_chunk(chunk, from);
    for (Eigen::Vector3d& p : points) {
        const Eigen::Vector3d local = frame.to_local(p);
        if (!local.allFinite()) {
            throw ValueError("ImportPointCloud: a point cannot be converted from " + from.name() +
                             " into the chunk frame");
        }
        p = local;
    }
    return Placement::ThroughCrs;
}

}  // namespace

void ImportPointCloudTask::declare_params(Params& params) const {
    params.declare({"path", ParamType::String, std::string{},
                    "Input LAS 1.0-1.4 or LAZ file. Required."});
    params.declare({"use_as_laser_scans", ParamType::Bool, false,
                    "Reserved for laser-scan import; true is not supported yet and raises an "
                    "error."});
    params.declare({"crs", ParamType::String, std::string{},
                    "Coordinate system of the file (EPSG code, WKT or name); empty reads it "
                    "from the file. Points are converted into the chunk's frame."});
}

std::vector<Stage> ImportPointCloudTask::stages() const {
    return {Stage{"read", 0}, Stage{"add", 0}};
}

void ImportPointCloudTask::apply(Document& document, Params& params, const Progress& progress) {
    progress.update("read", 0.0);
    const std::string path = params.get_string("path");
    if (path.empty()) {
        throw ValueError("ImportPointCloud: path is required");
    }
    if (params.get_bool("use_as_laser_scans")) {
        throw ValueError("ImportPointCloud: use_as_laser_scans is not supported yet");
    }
    // Validated before any I/O so a bad value fails fast.
    const crs::CoordinateSystem override_crs =
        parse_crs_text(params.get_string("crs"), "ImportPointCloud");
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ImportPointCloud needs an active chunk");
    }

    LasMetadata meta;
    PointCloud cloud = read_las(path, &meta);
    if (cloud.points.empty()) {
        throw ValueError("ImportPointCloud: '" + path + "' contains no points");
    }
    progress.update("read", 1.0);

    // Source CRS: the crs parameter, else the file's records, else none.
    const crs::CoordinateSystem source = override_crs.is_set() ? override_crs : meta.crs;
    const Placement placement = place_points(*chunk, source, cloud.points);

    progress.update("add", 0.0);
    const std::string label = std::filesystem::path(path).stem().string();
    const std::size_t count = cloud.points.size();
    std::unique_ptr<AbstractCommand> command =
        make_add_asset_command(chunk->id(), std::move(cloud), label);
    command->apply(document);
    progress.update("add", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        const char* how = placement == Placement::ThroughCrs
                              ? "converted into the chunk frame"
                              : (placement == Placement::InverseTransform
                                     ? "mapped through the inverse chunk transform"
                                     : "stored as-is, the chunk has no georeference");
        log(LogLevel::Info) << "ImportPointCloud: " << count << " points, LAS 1."
                            << meta.version_minor << " format " << static_cast<int>(meta.point_format)
                            << (meta.compressed ? " (LAZ)" : "") << ", crs "
                            << (source.is_set() ? source.name() : std::string("none")) << ", "
                            << how << " <- " << path;
    }
}

}  // namespace alphashape
