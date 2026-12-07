#pragma once

// LAZ (compressed LAS) codec glue. The compression itself is the laz-perf library
// (Apache-2.0), linked when the build found or fetched it (ALPHASHAPE_HAVE_LAZ=1). A
// build without it still compiles every type below; constructing a decoder or encoder
// then throws an Error naming the missing library, so ".laz" fails with a clear message
// instead of a missing symbol.
//
// The LAS container (header, VLRs, coordinate system) is handled by las_reader /
// las_writer; this layer only turns point records into compressed chunks and back.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace alphashape {

/// True when this build can read and write LAZ.
bool laz_available();

/// Throws Error("LAZ support is not available ...") when laz_available() is false.
void require_laz(const std::string& what);

/// Decompresses the point records of a LAZ file, one record at a time.
class LazDecoder {
public:
    explicit LazDecoder(const std::string& path);
    ~LazDecoder();
    LazDecoder(const LazDecoder&) = delete;
    LazDecoder& operator=(const LazDecoder&) = delete;

    std::uint64_t point_count() const;
    /// Writes the next record (header record length bytes) to `out`.
    void read_point(unsigned char* out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Compresses point records into a LAZ file at `path`. The file it writes carries the
/// LAS header and the LAZ VLR only; add_vlrs() then splices further VLRs in.
class LazEncoder {
public:
    LazEncoder(const std::string& path, int version_minor, int point_format,
               const double scale[3], const double offset[3]);
    ~LazEncoder();
    LazEncoder(const LazEncoder&) = delete;
    LazEncoder& operator=(const LazEncoder&) = delete;

    /// `record` holds one uncompressed record of the point format (no extra bytes).
    void write_point(const unsigned char* record);
    void close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Rewrite the finished LAZ file `path` with `vlr_bytes` (already serialised VLRs,
/// `vlr_count` of them) inserted after the VLRs it has. Fixes the point-data offset, the
/// VLR count and the chunk-table offset. `scratch` is a temporary file next to `path`.
void laz_add_vlrs(const std::string& path, const std::string& scratch,
                  const std::vector<unsigned char>& vlr_bytes, std::uint32_t vlr_count);

}  // namespace alphashape
