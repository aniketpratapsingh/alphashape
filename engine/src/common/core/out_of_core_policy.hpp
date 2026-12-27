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

/// Number of samples in a PatchMatch window for the given radius and step: the
/// offsets the search builds, i.e. multiples of `window_step` in
/// [-window_radius, window_radius], always including both endpoints and 0.
constexpr int depth_search_window_samples(int window_radius, int window_step) {
    const int radius = window_radius > 0 ? window_radius : 0;
    const int step = window_step > 0 ? window_step : 1;
    int axis = 0;
    bool has_radius = false;
    bool has_zero = false;
    for (int v = -radius; v <= radius; v += step) {
        ++axis;
        if (v == radius) {
            has_radius = true;
        }
        if (v == 0) {
            has_zero = true;
        }
    }
    if (!has_radius) {
        ++axis;
    }
    if (!has_zero) {
        ++axis;
    }
    return axis * axis;
}

/// Working set of one whole-map PatchMatch search at the reference resolution,
/// in bytes. Counts the reference and neighbour luminance images (4 bytes per
/// pixel each, plus one mask byte each), the per-pixel search arrays (bearings
/// 24 bytes, the sampled reference window 4 * n_samples, the result 20 bytes,
/// the active mask 1), the warm-start hypotheses (16 bytes per pixel when the
/// search runs more than one pyramid level), the pyramid's reduced reference
/// levels (4 bytes) and, for the census cost, a descriptor copy of every view
/// (8 bytes per view pixel).
constexpr std::uint64_t depth_search_working_set_bytes(int width, int height, int neighbours,
                                                       int window_radius, int window_step,
                                                       int pyramid_levels, bool census) {
    if (width <= 0 || height <= 0) {
        return 0;
    }
    const std::uint64_t pixels =
        static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height);
    const std::uint64_t views =
        1U + static_cast<std::uint64_t>(neighbours > 0 ? neighbours : 0);
    const std::uint64_t samples = static_cast<std::uint64_t>(
        depth_search_window_samples(window_radius, window_step));
    std::uint64_t per_pixel = 24U + 4U * samples + 20U + 1U;  // search arrays
    per_pixel += 4U * views + views;                          // images + masks
    per_pixel += 4U;                                          // reduced reference pyramid
    if (pyramid_levels > 1) {
        per_pixel += 16U;  // inherited warm-start hypotheses
    }
    if (census) {
        per_pixel += 8U * views;  // census descriptor copies
    }
    return pixels * per_pixel;
}

/// True when an estimated working set of `bytes` fits one worker's share of
/// `limit`, with `concurrent` workers each holding a share. A limit of 0 means
/// "unknown, do not enforce" and always fits.
constexpr bool fits_budget_share(std::uint64_t bytes, std::uint64_t limit,
                                 std::uint64_t concurrent) {
    if (limit == 0) {
        return true;
    }
    const std::uint64_t workers = concurrent > 0 ? concurrent : 1;
    return bytes <= limit / workers;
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
