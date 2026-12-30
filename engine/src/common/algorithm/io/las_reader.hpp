#pragma once

// LAS 1.0 to 1.4 / LAZ reader. Point data record formats 0 to 10 are decoded into a
// PointCloud (positions, colours, classes) plus PointCloud::las_attributes (intensity,
// GPS time, returns, scan geometry, ...). The file is streamed in fixed-size blocks, so
// reading never holds more than one block of raw records next to the growing cloud.
//
// Compressed (.laz) input needs the laz-perf library; a build without it throws an
// Error naming the missing library.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "model/crs/coordinate_system.hpp"
#include "model/crs/height_reference.hpp"
#include "model/mesh/point_cloud.hpp"

namespace alphashape {

/// The coordinate-system type carried in file metadata (an alias, so a member named
/// `crs` does not clash with the `crs` namespace).
using LasCrs = crs::CoordinateSystem;

/// Header-level description of a LAS/LAZ file.
struct LasMetadata {
    /// Minor version (0..4) of the 1.x file.
    int version_minor = 2;
    /// Point data record format (0..10).
    std::uint8_t point_format = 0;
    /// Coordinate system from the file's WKT / GeoTIFF VLRs; unset when the file has none.
    LasCrs crs;
    /// Vertical reference the file states for its heights (vertical GeoKeys, a WKT
    /// REMARK, or the vertical part of a compound CRS); empty when it says nothing.
    crs::HeightLabel heights;
    double scale[3] = {0.001, 0.001, 0.001};
    double offset[3] = {0.0, 0.0, 0.0};
    /// Number of point records in the file.
    std::uint64_t point_count = 0;
    /// True for a LAZ file.
    bool compressed = false;
    /// Bounding box recorded in the header (min then max, x y z).
    double min[3] = {0.0, 0.0, 0.0};
    double max[3] = {0.0, 0.0, 0.0};
};

/// Points per block when streaming.
constexpr std::size_t kLasBlockPoints = 1000000;

/// Sequential reader. Construction parses and validates the header and VLRs and throws
/// ValueError for a corrupt file (bad signature, impossible sizes, unknown format) and
/// Error when the file cannot be opened.
class LasReader {
public:
    explicit LasReader(const std::string& path);
    ~LasReader();
    LasReader(const LasReader&) = delete;
    LasReader& operator=(const LasReader&) = delete;

    const LasMetadata& metadata() const;
    /// Points not yet read.
    std::uint64_t remaining() const;

    /// Append up to `max_points` points (and their attributes) to `cloud`, which must be
    /// empty or have been filled by earlier calls on this reader. Returns the number
    /// appended; 0 once the file is exhausted.
    std::size_t read_block(PointCloud& cloud, std::size_t max_points);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Read a whole file. `metadata` receives the header description when not null.
PointCloud read_las(const std::string& path, LasMetadata* metadata = nullptr);

}  // namespace alphashape
