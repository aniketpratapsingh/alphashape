#pragma once

// The sizing rules behind each task's choice between its in-memory path and its
// out-of-core path.
//
// BuildDem, BuildPointCloud, BuildDepthMaps, BuildOrthomosaic and BuildTexture each estimate the
// working set of the in-memory path and step aside to a disk-backed one when it
// would take more than a quarter of the memory limit. The constants and the
// comparison live here so the tasks and any front end that wants to predict the
// choice (the job queue's estimate) read the same numbers.

#include <cstddef>
#include <cstdint>

namespace alphashape::core {

/// Worst-case bytes the in-memory point-cloud fusion holds per depth pixel: the
/// voxel grid entry (key, accumulator and hash node, about 190 bytes) plus the
/// result point with its attributes (about 45 bytes).
constexpr std::uint64_t kBytesPerFusionPixel = 240;

/// Bytes one finished depth map occupies in memory per pixel: depth (4), normals
/// (12), confidence (4) and the provenance byte.
constexpr std::uint64_t kBytesPerDepthMapPixel = 21;

/// DEM working set of the in-memory build: 9 float fields plus the TGV solver's
/// 12 double fields per cell.
constexpr std::uint64_t dem_working_set_bytes(std::size_t cells) {
    return static_cast<std::uint64_t>(cells) *
           (9 * sizeof(float) + 12 * sizeof(double));
}

/// Bytes the single-pass texture baker holds per texel of one page: the texel
/// map (16), the colours with their staging copy (24), two coverage flags (2),
/// the page image (3) and the sharpening planes when that is on, rounded up. A
/// page of S x S texels costs S*S*kBytesPerBakeTexel on top of the photographs.
constexpr std::uint64_t kBytesPerBakeTexel = 64;

/// Working set of baking one S x S page in memory.
constexpr std::uint64_t texture_bake_working_set_bytes(std::uint64_t texture_size) {
    return texture_size * texture_size * kBytesPerBakeTexel;
}

/// True when an estimated working set of `bytes` exceeds a quarter of `limit`.
/// A limit of 0 means "unknown, do not enforce" and never exceeds.
constexpr bool exceeds_quarter_budget(std::uint64_t bytes, std::uint64_t limit) {
    return limit != 0 && bytes > limit / 4;
}

/// The same rule for an estimate held as a floating-point byte count.
constexpr bool exceeds_quarter_budget(double bytes, std::uint64_t limit) {
    return limit != 0 && bytes > 0.25 * static_cast<double>(limit);
}

}  // namespace alphashape::core
