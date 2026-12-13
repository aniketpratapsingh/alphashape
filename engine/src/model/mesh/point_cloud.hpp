#pragma once

// Dense point cloud — the fused output of the depth maps (milestone 6).
//
// Library layering: like Mesh, this lives in `alphashape_model` so the PLY
// export writer (and any other geometry tool in model/) can consume a cloud
// without reaching up into common/. common/core/chunk.hpp includes this header.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <Eigen/Core>

namespace alphashape {

class PointCloudStore;  // model/cloud/point_cloud_store.hpp
class ScratchDir;       // base/io/scratch_dir.hpp

/// Per-point attributes that only a LAS/LAZ file carries (laser-scan returns, GPS time,
/// scan geometry). Every vector is empty or one entry per point; a cloud that was not
/// read from LAS keeps all of them empty.
struct LasAttributes {
    /// Return intensity.
    std::vector<std::uint16_t> intensity;
    /// GPS time (seconds, adjusted or week time as the file declares).
    std::vector<double> gps_time;
    /// Return number of the pulse (1-based) and the number of returns of that pulse.
    std::vector<std::uint8_t> return_number;
    std::vector<std::uint8_t> number_of_returns;
    /// Bit 0 synthetic, 1 key point, 2 withheld, 3 overlap, 4 scan direction, 5 edge of
    /// flight line (one layout for every point format).
    std::vector<std::uint8_t> flags;
    /// Scanner channel (0..3, LAS 1.4 formats 6..10).
    std::vector<std::uint8_t> scanner_channel;
    /// Scan angle in degrees.
    std::vector<float> scan_angle;
    std::vector<std::uint8_t> user_data;
    std::vector<std::uint16_t> point_source_id;
    /// Near-infrared channel (formats 8 and 10).
    std::vector<std::uint16_t> nir;

    bool empty() const {
        return intensity.empty() && gps_time.empty() && return_number.empty() &&
               number_of_returns.empty() && flags.empty() && scanner_channel.empty() &&
               scan_angle.empty() && user_data.empty() && point_source_id.empty() &&
               nir.empty();
    }

    bool operator==(const LasAttributes& other) const {
        return intensity == other.intensity && gps_time == other.gps_time &&
               return_number == other.return_number &&
               number_of_returns == other.number_of_returns && flags == other.flags &&
               scanner_channel == other.scanner_channel && scan_angle == other.scan_angle &&
               user_data == other.user_data && point_source_id == other.point_source_id &&
               nir == other.nir;
    }
};

/// A set of points in chunk-local coordinates with optional per-point
/// attributes. Every attribute vector is either empty or one entry per point
/// (three bytes per point for colours).
struct PointCloud {
    /// Positions in chunk-local coordinates.
    std::vector<Eigen::Vector3d> points;
    /// Empty, or one unit normal per point, in the chunk-local frame.
    std::vector<Eigen::Vector3f> normals;
    /// Empty, or 3 bytes (RGB) per point.
    std::vector<std::uint8_t> colours;
    /// Empty, or one confidence value per point.
    std::vector<float> confidence;
    /// Empty, or one class value per point (PointClass indices, see
    /// model/cloud/point_attributes.hpp).
    std::vector<std::uint8_t> classes;
    /// Empty, or one selection flag per point (0 = not selected, nonzero = selected).
    std::vector<std::uint8_t> selected;
    /// Empty, or one camera id per point (the camera that contributed it; -1 = none).
    std::vector<std::int32_t> source_camera;
    /// LAS-only attributes (see LasAttributes); empty unless the cloud was read from LAS.
    LasAttributes las_attributes;

    /// When set, the points live in this on-disk store and the vectors above
    /// are empty. Consumers that can stream use PointCloudStore::foreach_chunk();
    /// the rest call full() / materialise() / ensure_in_memory(). A cloud that
    /// fits in memory leaves this null.
    std::shared_ptr<PointCloudStore> store;
    /// The scratch tree the store's files live under. Owned here so the files
    /// outlive every copy of the cloud and vanish with the last one.
    std::shared_ptr<ScratchDir> store_scratch;
    /// Cache for full() on a store-backed cloud.
    mutable std::shared_ptr<PointCloud> materialised_cache;

    /// True when the points live in the out-of-core store.
    bool store_backed() const { return store != nullptr; }
    /// Number of points, in memory or in the store.
    std::size_t size() const;
    bool empty() const { return size() == 0; }
    /// Attribute presence, in memory or in the store.
    bool has_normals() const;
    bool has_colours() const;
    bool has_confidence() const;
    bool has_classes() const;
    bool has_selected() const;
    bool has_source_camera() const;
    /// An in-memory copy of the whole cloud (the cloud itself when it is in
    /// memory). For a store-backed cloud this reads every point and logs a
    /// warning with the size.
    PointCloud materialise() const;
    /// A reference to the whole cloud in memory: the cloud itself when it is in
    /// memory, otherwise a cached materialisation.
    const PointCloud& full() const;
    /// Convert a store-backed cloud to an in-memory one in place and drop the
    /// store. A no-op for an in-memory cloud. An edit path calls this first.
    void ensure_in_memory();

    bool operator==(const PointCloud& other) const;
};

}  // namespace alphashape
