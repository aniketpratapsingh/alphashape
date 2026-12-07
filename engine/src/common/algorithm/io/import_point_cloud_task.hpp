#pragma once

/// @file import_point_cloud_task.hpp
/// @brief ImportPointCloud: load a LAS 1.0-1.4 / LAZ file as a new point-cloud asset.
///
/// Source CRS: the `crs` parameter, else the file's own records, else none. Points are
/// converted in double precision into the chunk's internal frame:
///   - georeferenced chunk (CRS and transform): file CRS -> chunk frame through the chunk's
///     geocentric placement (an unknown file CRS is taken to be the chunk CRS, with a
///     warning);
///   - chunk with a transform but no CRS: file coordinates are chunk world coordinates and
///     the inverse chunk transform is applied;
///   - chunk with no transform: stored as-is (logged).
/// Colours, classes and the LAS-only attributes (PointCloud::las_attributes) come along. The
/// new asset is added by one undoable command and becomes the chunk's active point cloud.
///
/// Params: `path` (required), `use_as_laser_scans` (false; true is rejected until laser-scan
/// import exists), `crs` (EPSG code, "EPSG:n", WKT or a built-in name; empty uses the file).

#include <string>

#include "common/tasks/task.hpp"

namespace alphashape {

class ImportPointCloudTask : public AbstractTask {
public:
    std::string name() const override { return "ImportPointCloud"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
