#pragma once

// Depth-map fusion: back-project every valid depth into chunk-local space and
// merge the points (optionally onto a voxel grid, keeping one representative
// per cell) into a single dense point cloud, with per-point normals, RGB and
// confidence carried through where available.

#include <cstddef>
#include <functional>
#include <vector>

#include <Eigen/Core>

#include "common/core/chunk.hpp"
#include "image/image.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::stereo {

struct FusionInput {
    const DepthMap* map = nullptr;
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

}  // namespace alphashape::stereo
