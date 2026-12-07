#pragma once

// Dense point cloud — the fused output of the depth maps (milestone 6).
//
// Library layering: like Mesh, this lives in `alphashape_model` so the PLY
// export writer (and any other geometry tool in model/) can consume a cloud
// without reaching up into common/. common/core/chunk.hpp includes this header.

#include <cstdint>
#include <vector>

#include <Eigen/Core>

namespace alphashape {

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

    bool operator==(const PointCloud& other) const {
        return points == other.points && normals == other.normals &&
               colours == other.colours && confidence == other.confidence &&
               classes == other.classes && selected == other.selected &&
               source_camera == other.source_camera &&
               las_attributes == other.las_attributes;
    }
};

}  // namespace alphashape
