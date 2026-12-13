#pragma once

// Depth-map fusion: back-project every valid depth into chunk-local space and
// merge the points (optionally onto a voxel grid, keeping one representative
// per cell) into a single dense point cloud, with per-point normals, RGB and
// confidence carried through where available.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <vector>

#include <Eigen/Core>

#include "common/algorithm/stereo/depth_map_reader.hpp"
#include "common/core/chunk.hpp"
#include "image/image.hpp"
#include "model/camera/calibration.hpp"
#include "model/cloud/point_cloud_store.hpp"

namespace alphashape::stereo {

struct FusionInput {
    /// The map to fuse, borrowed. Null when `reader` supplies it instead.
    const DepthMap* map = nullptr;
    /// Alternative to `map`: the set the map is read from, one map at a time
    /// (a store-backed set is never materialised whole). `camera_id` names the
    /// map. The reader is borrowed and must outlive the fuse.
    const DepthMapReader* reader = nullptr;
    std::int32_t camera_id = -1;
    Calibration calibration;      // scaled to the map's resolution
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    const Image* image = nullptr; // FULL-resolution image for colour, or nullptr
    // Alternative to `image`, used when `image` is nullptr: decodes the
    // full-resolution photo on demand. Called exactly once, from inside the
    // input's own iteration of the (possibly parallel) back-projection loop, and
    // the result is released right after, so at most one photo per worker thread
    // is resident. It may be called concurrently for different inputs and must
    // be thread-safe. Exceptions it throws propagate out of fuse_depth_maps.
    std::function<Image()> image_loader;
};

struct FusionOptions {
    double voxel_size = 0.0;      // 0 = automatic
    bool colours = true;
    float min_confidence = 0.0F;
    // Inputs back-projected per batch (0 = two per worker thread). A memory
    // knob and test hook: the result never depends on it.
    std::size_t max_batch_inputs = 0;
};

PointCloud fuse_depth_maps(const std::vector<FusionInput>& inputs, const FusionOptions& options);

struct StoreFusionOptions {
    FusionOptions fusion;
    /// Directory the finished store is written under (created if missing). The
    /// sort's spill files live in a `spool` subdirectory and are removed.
    std::filesystem::path store_root;
    /// Memory the fusion may use for samples and sort runs (0 = 256 MiB).
    std::uint64_t budget_bytes = 0;
    /// Keep the per-point confidence in the store.
    bool keep_confidence = true;
    /// Called with the fraction of inputs back-projected so far, in [0, 1].
    std::function<void(double)> on_progress;
};

struct StoreFusionResult {
    /// The finalised store, in voxel-key order; empty when nothing was fused.
    std::shared_ptr<PointCloudStore> store;
    double voxel_size = 0.0;
    /// Back-projected samples before voxel merging.
    std::uint64_t samples = 0;
    /// Sort runs spilled to disk while merging.
    std::size_t spilled_runs = 0;
};

/// The same fusion as fuse_depth_maps(), but the merged points go to an on-disk
/// store instead of a vector, so neither the samples nor the result has to fit
/// in memory. Samples are written to an external sort keyed by voxel cell, in
/// the exact order the in-memory fusion accumulates them, and each cell is then
/// reduced with the same arithmetic: the store holds the identical points,
/// attributes and order that fuse_depth_maps() returns.
StoreFusionResult fuse_depth_maps_to_store(const std::vector<FusionInput>& inputs,
                                           const StoreFusionOptions& options);

}  // namespace alphashape::stereo
