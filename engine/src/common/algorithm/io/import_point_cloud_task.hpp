#pragma once

/// @file import_point_cloud_task.hpp
/// @brief ImportPointCloud: load a LAS 1.0-1.4 / LAZ file as a new point-cloud asset.
///
/// Positions are stored exactly as the file holds them (the file's own coordinate
/// system, no reprojection into the chunk frame); colours, classes and the LAS-only
/// attributes (PointCloud::las_attributes) come along. The new asset is added by one
/// undoable command and becomes the chunk's active point cloud.
///
/// Params: `path` (required), `use_as_laser_scans` (accepted and recorded; the
/// laser-scan semantics are a later milestone's), `crs` (EPSG code, "EPSG:n", WKT or a
/// built-in name; empty uses the file's own records).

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
