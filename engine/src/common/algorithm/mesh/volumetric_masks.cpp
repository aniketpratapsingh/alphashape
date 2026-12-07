#include "common/algorithm/mesh/volumetric_masks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

#include "base/utils/error.hpp"
#include "common/algorithm/mask/depth_mask.hpp"

namespace alphashape::meshing {
namespace {

/// Free-space field value written into a carved voxel, in voxels.
constexpr double kFreeFieldVoxels = 3.0;
/// Camera-frame depth below which a Frame-sensor point is behind the camera.
constexpr double kZEpsilon = 1e-9;
/// Progress is reported once per this many z-slabs.
constexpr int kSlabsPerReport = 4;

/// Grow the set flags of a width x height raster by `radius` pixels (square
/// element, two separable passes).
void dilate_flags(std::vector<std::uint8_t>& flags, int width, int height, int radius) {
    if (radius <= 0) {
        return;
    }
    const std::size_t w = static_cast<std::size_t>(width);
    std::vector<std::uint8_t> horizontal(flags.size(), 0U);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (flags[static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x)] == 0U) {
                continue;
            }
            const int lo = std::max(0, x - radius);
            const int hi = std::min(width - 1, x + radius);
            for (int xx = lo; xx <= hi; ++xx) {
                horizontal[static_cast<std::size_t>(y) * w + static_cast<std::size_t>(xx)] = 1U;
            }
        }
    }
    std::vector<std::uint8_t> out(flags.size(), 0U);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (horizontal[static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x)] == 0U) {
                continue;
            }
            const int lo = std::max(0, y - radius);
            const int hi = std::min(height - 1, y + radius);
            for (int yy = lo; yy <= hi; ++yy) {
                out[static_cast<std::size_t>(yy) * w + static_cast<std::size_t>(x)] = 1U;
            }
        }
    }
    flags.swap(out);
}

struct PreparedView {
    const MaskedView* view = nullptr;
    std::vector<std::uint8_t> flags;  ///< empty when the view has no mask
};

}  // namespace

VolumetricMaskResult carve_masked_volume(VolumeResult& volume,
                                         const std::vector<MaskedView>& views,
                                         const VolumetricMaskOptions& options,
                                         const std::function<void(double)>& progress) {
    if (options.min_votes < 1) {
        throw ValueError("carve_masked_volume: min_votes must be at least 1");
    }
    if (options.dilation < 0) {
        throw ValueError("carve_masked_volume: dilation must not be negative");
    }
    VolumetricMaskResult result;
    const GridSpec spec = volume.field.spec;

    // Per-view exclusion flags at depth-map resolution. Every view with a depth
    // map takes part (unmasked views supply the support test).
    std::vector<PreparedView> prepared;
    bool any_masked = false;
    for (const MaskedView& view : views) {
        if (view.map == nullptr || view.map->width <= 0 || view.map->height <= 0) {
            continue;
        }
        PreparedView p;
        p.view = &view;
        if (view.mask != nullptr && view.mask->is_valid()) {
            p.flags = mask::exclusion_flags(*view.mask, view.map->width, view.map->height);
            dilate_flags(p.flags, view.map->width, view.map->height, options.dilation);
            if (mask::any_excluded(p.flags)) {
                any_masked = true;
            } else {
                p.flags.clear();
            }
        }
        prepared.push_back(std::move(p));
    }
    if (!any_masked || spec.size() == 0) {
        if (progress) {
            progress(1.0);
        }
        return result;
    }

    const float free_value = static_cast<float>(kFreeFieldVoxels * spec.voxel);
    const double support_tolerance = options.support_voxels * spec.voxel;
    const int min_votes = options.min_votes;
    std::size_t carved = 0;
    std::size_t kept = 0;

    for (int z0 = 0; z0 < spec.nz; z0 += kSlabsPerReport) {
        const int z1 = std::min(spec.nz, z0 + kSlabsPerReport);
        std::size_t slab_carved = 0;
        std::size_t slab_kept = 0;
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for collapse(2) schedule(static) reduction(+ : slab_carved, slab_kept)
#endif
        for (int z = z0; z < z1; ++z) {
            for (int y = 0; y < spec.ny; ++y) {
                for (int x = 0; x < spec.nx; ++x) {
                    const Eigen::Vector3d world = spec.centre(x, y, z);
                    int votes = 0;
                    bool supported = false;
                    for (const PreparedView& p : prepared) {
                        const MaskedView& v = *p.view;
                        const Eigen::Vector3d cam = v.R * world + v.t;
                        if (v.calibration.type == CameraType::Frame && !(cam.z() > kZEpsilon)) {
                            continue;
                        }
                        Eigen::Vector2d pixel;
                        try {
                            pixel = v.calibration.project(cam);
                        } catch (const ValueError&) {
                            continue;
                        }
                        if (!std::isfinite(pixel.x()) || !std::isfinite(pixel.y()) ||
                            pixel.x() < 0.0 || pixel.y() < 0.0 ||
                            pixel.x() >= static_cast<double>(v.map->width) ||
                            pixel.y() >= static_cast<double>(v.map->height)) {
                            continue;
                        }
                        const std::size_t pi = static_cast<std::size_t>(pixel.y()) *
                                                   static_cast<std::size_t>(v.map->width) +
                                               static_cast<std::size_t>(pixel.x());
                        if (!p.flags.empty() && p.flags[pi] != 0U) {
                            ++votes;
                            continue;
                        }
                        if (pi < v.map->depths.size()) {
                            const double depth = static_cast<double>(v.map->depths[pi]);
                            // At or behind a measured surface: not free space.
                            if (depth > 0.0 && cam.norm() >= depth - support_tolerance) {
                                supported = true;
                            }
                        }
                    }
                    if (votes < min_votes) {
                        continue;
                    }
                    if (supported) {
                        ++slab_kept;
                        continue;
                    }
                    const std::size_t index = spec.index(x, y, z);
                    volume.field.data[index] = std::max(volume.field.data[index], free_value);
                    if (index < volume.observed.size()) {
                        volume.observed[index] = 1U;
                    }
                    ++slab_carved;
                }
            }
        }
        carved += slab_carved;
        kept += slab_kept;
        if (progress) {
            progress(static_cast<double>(z1) / static_cast<double>(spec.nz));
        }
    }
    result.carved = carved;
    result.kept_by_support = kept;
    return result;
}

}  // namespace alphashape::meshing
