#pragma once

// LAS 1.2 / 1.3 / 1.4 and LAZ writer. A cloud is quantised onto an integer lattice
// (scale and offset per axis), written in fixed-size blocks, and the header (point count,
// bounds, counts per return) is patched when the writer is finished, so a very large
// cloud never needs a second in-memory copy.
//
// Defaults: LAS 1.2 with point format 3 (GPS time + RGB) -- format 1 when the cloud has no
// colours; LAS 1.4 with format 6 (7 with colours) when the cloud carries classes but no
// colours, because only 1.4 can hold the user-definable classes Car and Manmade.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "common/algorithm/io/las_reader.hpp"
#include "model/mesh/point_cloud.hpp"

namespace alphashape {

struct LasWriteOptions {
    /// 2, 3 or 4 for LAS 1.2 / 1.3 / 1.4; 0 picks automatically (see above).
    int version_minor = 0;
    /// Point data record format 0..10; -1 picks one from the version and the attributes.
    int point_format = -1;
    /// Write LAZ (needs laz-perf in this build).
    bool compress = false;
    /// Write the per-point classes; false writes class 0.
    bool save_classes = true;
    /// Write the per-point colours (formats with RGB write zeros when the cloud has none).
    bool save_colours = true;
    /// Lattice step per axis; 0 picks 0.001 (1e-7 for x/y of a geographic CRS), enlarged
    /// by powers of ten until the extent fits 32-bit integers.
    double scale[3] = {0.0, 0.0, 0.0};
    /// Lattice origin per axis; used only when `offset_given`, else floor(minimum).
    double offset[3] = {0.0, 0.0, 0.0};
    bool offset_given = false;
    /// Written as WKT / GeoTIFF records; nothing for an unset CRS.
    LasCrs crs;
    /// Vertical reference of the point heights, written with the CRS records (vertical
    /// GeoKeys, or a compound / remarked WKT). Empty adds nothing.
    crs::HeightLabel heights;
};

/// Fill in every automatic choice (version, format, scale, offset) for `cloud` and check
/// the combination. Throws ValueError for an unsupported version or format, a format the
/// version cannot hold, non-finite coordinates, or attribute vectors of the wrong size.
LasWriteOptions resolve_las_options(const PointCloud& cloud, const LasWriteOptions& options);

/// Streaming writer. `options` must already be resolved (see resolve_las_options).
class LasWriter {
public:
    LasWriter(const std::string& path, const LasWriteOptions& options);
    ~LasWriter();
    LasWriter(const LasWriter&) = delete;
    LasWriter& operator=(const LasWriter&) = delete;

    /// Append points [begin, end) of `cloud`.
    void write_block(const PointCloud& cloud, std::size_t begin, std::size_t end);
    /// Patch the header and close the file. Must be called; the destructor only closes
    /// the stream on an error path.
    void finish();
    /// What the file describes (version, format, scale, offset, count so far).
    const LasMetadata& metadata() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Write `cloud` to `path` (LAS, or LAZ when `options.compress`) in 1M-point blocks.
void write_las(const std::string& path, const PointCloud& cloud,
               const LasWriteOptions& options = LasWriteOptions());

}  // namespace alphashape
