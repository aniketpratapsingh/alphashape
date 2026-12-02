#include "common/algorithm/mask/depth_mask.hpp"

#include <algorithm>
#include <cmath>

#include "base/utils/error.hpp"

namespace alphashape::mask {

std::vector<std::uint8_t> exclusion_flags(const Mask& mask, int width, int height) {
    if (width <= 0 || height <= 0) {
        throw ValueError("mask::exclusion_flags: working size must be positive");
    }
    std::vector<std::uint8_t> flags(static_cast<std::size_t>(width) *
                                        static_cast<std::size_t>(height),
                                    0);
    if (!mask.is_valid()) {
        return flags;
    }
    const auto excluded = [&](int mx, int my) {
        return !mask.uses_pixel(mx, my);
    };
    if (mask.width == width && mask.height == height) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                flags[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                      static_cast<std::size_t>(x)] = excluded(x, y) ? 1 : 0;
            }
        }
        return flags;
    }
    // Mask pixels [floor(x * mw / w), ceil((x + 1) * mw / w)) under working
    // pixel x, in exact integer arithmetic.
    const auto lo = [](long long index, long long from, long long to) {
        return static_cast<int>(index * from / to);
    };
    const auto hi = [](long long index, long long from, long long to) {
        return static_cast<int>(((index + 1) * from + to - 1) / to);
    };
    for (int y = 0; y < height; ++y) {
        const int y0 = lo(y, mask.height, height);
        const int y1 = std::max(y0 + 1, hi(y, mask.height, height));
        for (int x = 0; x < width; ++x) {
            const int x0 = lo(x, mask.width, width);
            const int x1 = std::max(x0 + 1, hi(x, mask.width, width));
            long long total = 0;
            long long out = 0;
            for (int my = y0; my < std::min(y1, mask.height); ++my) {
                for (int mx = x0; mx < std::min(x1, mask.width); ++mx) {
                    ++total;
                    out += excluded(mx, my) ? 1 : 0;
                }
            }
            flags[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                  static_cast<std::size_t>(x)] = (total > 0 && 2 * out >= total) ? 1 : 0;
        }
    }
    return flags;
}

bool any_excluded(const std::vector<std::uint8_t>& flags) {
    return std::any_of(flags.begin(), flags.end(), [](std::uint8_t f) { return f != 0; });
}

std::uint64_t content_hash(const Mask& mask) {
    if (mask.data.empty()) {
        return 0;
    }
    std::uint64_t h = 1469598103934665603ULL;
    const auto mix = [&h](std::uint64_t value) {
        h ^= value;
        h *= 1099511628211ULL;
    };
    mix(static_cast<std::uint64_t>(mask.width));
    mix(static_cast<std::uint64_t>(mask.height));
    mix(mask.invert ? 1U : 0U);
    for (const std::uint8_t byte : mask.data) {
        mix(byte);
    }
    return h == 0 ? 1 : h;
}

std::size_t depth_mask_removal(const GridSpec& spec, const Calibration& calibration,
                               const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                               const Mask& mask, std::vector<float>& samples) {
    if (samples.size() != spec.size()) {
        throw ValueError("mask::depth_mask_removal: samples must hold one value per voxel");
    }
    if (!mask.is_valid() || calibration.width <= 0 || calibration.height <= 0) {
        return 0;
    }
    const double scale_x = static_cast<double>(mask.width) / static_cast<double>(calibration.width);
    const double scale_y =
        static_cast<double>(mask.height) / static_cast<double>(calibration.height);
    std::size_t removed = 0;
    for (int z = 0; z < spec.nz; ++z) {
        for (int y = 0; y < spec.ny; ++y) {
            for (int x = 0; x < spec.nx; ++x) {
                const std::size_t index = spec.index(x, y, z);
                if (samples[index] == 0.0F) {
                    continue;
                }
                const Eigen::Vector3d camera = R * spec.centre(x, y, z) + t;
                if (calibration.type == CameraType::Frame && !(camera.z() > 1e-9)) {
                    continue;  // behind the camera: this camera never sampled it
                }
                Eigen::Vector2d pixel;
                try {
                    pixel = calibration.project(camera);
                } catch (const ValueError&) {
                    continue;  // outside the model's domain
                }
                if (!std::isfinite(pixel.x()) || !std::isfinite(pixel.y())) {
                    continue;
                }
                const double px = pixel.x() * scale_x;
                const double py = pixel.y() * scale_y;
                if (px < 0.0 || py < 0.0 || px >= static_cast<double>(mask.width) ||
                    py >= static_cast<double>(mask.height)) {
                    continue;  // outside the bitmap is never masked
                }
                if (!mask.uses_pixel(static_cast<int>(px), static_cast<int>(py))) {
                    samples[index] = 0.0F;
                    ++removed;
                }
            }
        }
    }
    return removed;
}

}  // namespace alphashape::mask
