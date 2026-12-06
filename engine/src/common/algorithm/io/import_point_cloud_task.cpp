#include "common/algorithm/io/import_point_cloud_task.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <utility>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/io/las_crs.hpp"
#include "common/algorithm/io/las_reader.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"

namespace alphashape {

void ImportPointCloudTask::declare_params(Params& params) const {
    params.declare({"path", ParamType::String, std::string{},
                    "Input LAS 1.0-1.4 or LAZ file. Required."});
    params.declare({"use_as_laser_scans", ParamType::Bool, false,
                    "Mark the cloud as terrestrial/airborne laser scans (recorded for the "
                    "laser-scan tools; the cloud itself is imported the same way)."});
    params.declare({"crs", ParamType::String, std::string{},
                    "Coordinate system of the file (EPSG code, WKT or name); empty reads it "
                    "from the file."});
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

    progress.update("add", 0.0);
    std::string label = std::filesystem::path(path).stem().string();
    const std::size_t count = cloud.points.size();
    std::unique_ptr<AbstractCommand> command =
        make_add_asset_command(chunk->id(), std::move(cloud), label);
    command->apply(document);
    progress.update("add", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        const crs::CoordinateSystem& used = override_crs.is_set() ? override_crs : meta.crs;
        log(LogLevel::Info) << "ImportPointCloud: " << count << " points, LAS 1."
                            << meta.version_minor << " format " << static_cast<int>(meta.point_format)
                            << (meta.compressed ? " (LAZ)" : "") << ", crs "
                            << (used.is_set() ? used.name() : std::string("none")) << " <- "
                            << path;
    }
}

}  // namespace alphashape
